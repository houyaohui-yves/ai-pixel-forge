"""Local PyTorch starter trainer for the shared SAEHD df graph (GPL-3.0).

This deliberately small trainer is not the complete DeepFaceLab training suite:
it learns two reconstruction decoders and face masks, with affine augmentation
and warped inputs. Its checkpoints use the workbench's existing inference path.
No pretrained identity or remote service is used.
"""
from collections import OrderedDict
import json
from pathlib import Path
import pickle
import re

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .model import SAEHDGraph, describe_model
from .weights import read_numpy_pickle

PREFIX = "Facework_SAEHD"
FORMAT_VERSION = 1
# Small enough for a first local Mac run. These are part of the checkpoint format.
DIMENSIONS = {"e_dims": 24, "ae_dims": 96, "d_dims": 24, "d_mask_dims": 8}


def normalized_config(config):
    if not isinstance(config, dict):
        raise ValueError("训练配置必须是对象")
    result = {"resolution": config.get("resolution", 128),
              "batch_size": config.get("batch_size", 2),
              "learning_rate": config.get("learning_rate", 0.0001),
              "seed": config.get("seed", 42)}
    for key in ("resolution", "batch_size", "seed"):
        if isinstance(result[key], bool) or not isinstance(result[key], int):
            raise ValueError(f"训练参数 {key} 必须是整数")
    if result["resolution"] not in (64, 128, 256):
        raise ValueError("训练分辨率仅支持 64、128 或 256")
    if not 1 <= result["batch_size"] <= 4:
        raise ValueError("训练批量需为 1～4")
    if not 0 <= result["seed"] < 2**32:
        raise ValueError("训练随机种子超出范围")
    lr = result["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not 1e-6 <= lr <= 1e-3:
        raise ValueError("学习率需为 0.000001～0.001")
    result["learning_rate"] = float(lr)
    return result


class FaceDataset:
    """Validated aligned faces from an immutable job snapshot; small CPU LRU."""
    def __init__(self, directory, resolution):
        self.directory, self.resolution = Path(directory).resolve(), resolution
        self.records, self.cache = [], OrderedDict()
        for path in sorted(self.directory.glob("item-*.json")):
            item = json.loads(path.read_text(encoding="utf-8"))
            item_id = item.get("id")
            if not isinstance(item_id, str) or not re.fullmatch(r"[a-f0-9]{32}", item_id):
                raise ValueError("训练素材编号无效")
            if path.name != f"item-{item_id}.json":
                raise ValueError("训练素材记录与文件名不一致")
            metadata = item.get("metadata", {})
            landmarks = np.asarray(metadata.get("landmarks", []), dtype=np.float32)
            if (metadata.get("face_type") != "full_face" or landmarks.shape != (68, 2)
                    or not np.isfinite(landmarks).all()):
                raise ValueError("训练素材需要完整的 full_face 对齐信息及 68 个人脸关键点")
            image_path = self.directory / f"{item_id}.jpg"
            if not image_path.resolve().is_relative_to(self.directory) or not image_path.is_file():
                raise ValueError("训练素材图片不存在或路径无效")
            self.records.append((image_path, landmarks))
            # Fail before starting optimization if any snapshot image is unusable.
            self._read(len(self.records) - 1)
        if not self.records:
            raise ValueError("训练素材库为空，请先添加照片")

    def __len__(self):
        return len(self.records)

    def _read(self, index):
        path, landmarks = self.records[index]
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (256, 256, 3):
            raise ValueError("训练素材需要工作台导出的 256×256 对齐人脸")
        if (landmarks < -128).any() or (landmarks > 384).any():
            raise ValueError("训练素材关键点超出正常范围")
        points = landmarks.copy()
        # Include the forehead above the brows while keeping a face-shaped mask.
        brow = points[17:27].copy()
        brow[:, 1] -= max(4.0, float(points[8, 1] - points[27, 1]) * 0.20)
        hull = cv2.convexHull(np.concatenate((points, brow)).astype(np.float32)).round().astype(np.int32)
        mask = np.zeros((256, 256), np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        if np.count_nonzero(mask) < 256:
            raise ValueError("训练素材的人脸遮罩无效，请重新导入该照片")
        size = (self.resolution, self.resolution)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
        return image, mask

    def sample(self, index):
        if index not in self.cache:
            self.cache[index] = self._read(index)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        image, mask = self.cache[index]
        return image.copy(), mask.copy()

    def batch(self, count, rng, device):
        inputs, targets, masks = [], [], []
        size = self.resolution
        grid_y, grid_x = np.mgrid[:size, :size].astype(np.float32)
        for index in rng.integers(0, len(self), size=count):
            image, mask = self.sample(int(index))
            affine = cv2.getRotationMatrix2D((size / 2, size / 2), float(rng.uniform(-7, 7)), float(rng.uniform(.94, 1.06)))
            affine[:, 2] += rng.uniform(-.025, .025, 2) * size
            target = cv2.warpAffine(image, affine, (size, size), borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, affine, (size, size), borderMode=cv2.BORDER_CONSTANT)
            if rng.random() < .5:
                target, mask = target[:, ::-1].copy(), mask[:, ::-1].copy()
            # Smooth low-amplitude random displacement only on the input. The
            # unwarped target teaches the shared encoder to disregard local warp.
            displacement = rng.normal(0, size * .012, (5, 5, 2)).astype(np.float32)
            displacement[[0, -1], :, :] = 0
            displacement[:, [0, -1], :] = 0
            displacement = cv2.resize(displacement, (size, size), interpolation=cv2.INTER_CUBIC)
            warped = cv2.remap(target, grid_x + displacement[:, :, 0], grid_y + displacement[:, :, 1],
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            inputs.append(warped.transpose(2, 0, 1))
            targets.append(target.transpose(2, 0, 1))
            masks.append(mask[None])
        return tuple(torch.from_numpy(np.stack(values).astype(np.float32) / 255).to(device)
                     for values in (inputs, targets, masks))


class TrainableWeights(nn.Module):
    """Native OIHW convolution parameters; DFL HWIO only at import/export."""
    def __init__(self):
        super().__init__()
        self.values = nn.ParameterDict()
        self.convolution_keys = set()

    def add_conv(self, prefix, in_channels, out_channels, kernel, rng, output=False):
        key = prefix + "/weight:0"
        scale = np.sqrt((1.0 if output else 2.0 / 1.01) / (in_channels * kernel**2))
        array = rng.normal(0, scale, (out_channels, in_channels, kernel, kernel)).astype(np.float32)
        self.values[key] = nn.Parameter(torch.from_numpy(array))
        self.values[prefix + "/bias:0"] = nn.Parameter(torch.zeros(out_channels))
        self.convolution_keys.add(key)

    def add_dense(self, prefix, in_features, out_features, rng):
        array = rng.normal(0, 1 / np.sqrt(in_features), (in_features, out_features)).astype(np.float32)
        self.values[prefix + "/weight:0"] = nn.Parameter(torch.from_numpy(array))
        self.values[prefix + "/bias:0"] = nn.Parameter(torch.zeros(out_features))

    def conv(self, x, prefix, stride=1, padding=None, use_bias=None):
        weight = self.values[prefix + "/weight:0"]
        bias = self.values[prefix + "/bias:0"]
        return F.conv2d(x, weight, bias, stride=stride, padding=weight.shape[2] // 2 if padding is None else padding)

    def dense(self, x, prefix):
        return x @ self.values[prefix + "/weight:0"] + self.values[prefix + "/bias:0"]

    def export_arrays(self):
        result = {}
        for key, parameter in self.values.items():
            value = parameter.detach().cpu().numpy()
            result[key] = np.ascontiguousarray(value.transpose(2, 3, 1, 0) if key in self.convolution_keys else value)
        return result

    def load_arrays(self, arrays):
        if not isinstance(arrays, dict) or set(arrays) != set(self.values):
            raise ValueError("训练检查点权重名称不匹配")
        with torch.no_grad():
            for key, parameter in self.values.items():
                value = arrays[key]
                if not isinstance(value, np.ndarray) or value.dtype.kind != "f" or not np.isfinite(value).all():
                    raise ValueError("训练检查点包含无效权重")
                if key in self.convolution_keys:
                    if value.ndim != 4:
                        raise ValueError("训练检查点卷积维度无效")
                    value = value.transpose(3, 2, 0, 1)
                if value.shape != tuple(parameter.shape):
                    raise ValueError("训练检查点权重尺寸不匹配")
                parameter.copy_(torch.from_numpy(np.ascontiguousarray(value)).to(parameter.device))


class TrainableSAEHD(nn.Module, SAEHDGraph):
    def __init__(self, resolution, rng):
        nn.Module.__init__(self)
        self.resolution, self.double = resolution, False
        e, ae, d, mask = (DIMENSIONS[key] for key in ("e_dims", "ae_dims", "d_dims", "d_mask_dims"))
        self.parts = nn.ModuleDict({name: TrainableWeights() for name in ("encoder", "inter", "decoder_src", "decoder_dst")})
        incoming = 3
        for i in range(4):
            outgoing = e * min(2**i, 8)
            self.parts["encoder"].add_conv(f"down1/downs_{i}/conv1", incoming, outgoing, 5, rng)
            incoming = outgoing
        low = resolution // 16
        inter = self.parts["inter"]
        inter.add_dense("dense1", low * low * incoming, ae, rng)
        inter.add_dense("dense2", ae, low * low * ae, rng)
        inter.add_conv("upscale1/conv1", ae, ae * 4, 3, rng)
        for name in ("decoder_src", "decoder_dst"):
            part = self.parts[name]
            incoming = ae
            for i, outgoing in enumerate((d * 8, d * 4, d * 2)):
                part.add_conv(f"upscale{i}/conv1", incoming, outgoing * 4, 3, rng)
                part.add_conv(f"res{i}/conv1", outgoing, outgoing, 3, rng)
                part.add_conv(f"res{i}/conv2", outgoing, outgoing, 3, rng)
                incoming = outgoing
            part.add_conv("out_conv", incoming, 3, 1, rng, output=True)
            incoming = ae
            for i, outgoing in enumerate((mask * 8, mask * 4, mask * 2)):
                part.add_conv(f"upscalem{i}/conv1", incoming, outgoing * 4, 3, rng)
                incoming = outgoing
            part.add_conv("out_convm", incoming, 1, 1, rng, output=True)


def reconstruction_loss(prediction, target, mask):
    """Face-weighted pixel loss plus local structural similarity, all in [0,1]."""
    weights = 1 + mask * 4
    pixel = ((prediction - target).square() * weights).mean() / weights.mean()
    mean_x, mean_y = (F.avg_pool2d(value, 7, stride=1) for value in (prediction, target))
    variance_x = F.avg_pool2d(prediction.square(), 7, stride=1) - mean_x.square()
    variance_y = F.avg_pool2d(target.square(), 7, stride=1) - mean_y.square()
    covariance = F.avg_pool2d(prediction * target, 7, stride=1) - mean_x * mean_y
    ssim = ((2 * mean_x * mean_y + .01**2) * (2 * covariance + .03**2)
            / ((mean_x.square() + mean_y.square() + .01**2) * (variance_x + variance_y + .03**2)))
    return 10 * pixel + (1 - ssim.mean()).clamp(min=0)


class TrainingEngine:
    def __init__(self, source_dir, target_dir, config, device, resume_path=None):
        self.config = normalized_config(config)
        self.device, self.iteration = str(device), 0
        self.source = FaceDataset(source_dir, self.config["resolution"])
        self.target = FaceDataset(target_dir, self.config["resolution"])
        self.rng = np.random.default_rng(self.config["seed"])
        self.model = TrainableSAEHD(self.config["resolution"], self.rng).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config["learning_rate"], foreach=False)
        if resume_path is not None:
            self._restore(Path(resume_path))

    def _restore(self, directory):
        info = describe_model(directory)
        if (info["prefix"] != PREFIX or info["archi"] != "df" or info["face_type"] != "f"
                or info["resolution"] != self.config["resolution"]):
            raise ValueError("该模型不是本工作台当前训练器创建的检查点")
        checkpoint = directory / "trainer.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_size > 1024**3:
            raise ValueError("训练检查点缺少有效的优化器状态")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format_version") != FORMAT_VERSION
                or state.get("config") != self.config or state.get("dimensions") != DIMENSIONS
                or state.get("iteration") != info["iteration"]):
            raise ValueError("训练检查点版本、配置或迭代数不匹配")
        for name, part in self.model.parts.items():
            part.load_arrays(read_numpy_pickle(directory / f"{PREFIX}_{name}.npy"))
        self.optimizer.load_state_dict(state["optimizer"])
        for parameter, values in self.optimizer.state.items():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    if not torch.isfinite(value).all().item():
                        raise ValueError("训练检查点优化器包含非有限值")
                    if key != "step" and value.shape != parameter.shape:
                        raise ValueError("训练检查点优化器尺寸不匹配")
        self.rng.bit_generator.state = state["rng"]
        self.iteration = int(state["iteration"])

    def step(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        src_input, src_target, src_mask = self.source.batch(self.config["batch_size"], self.rng, self.device)
        dst_input, dst_target, dst_mask = self.target.batch(self.config["batch_size"], self.rng, self.device)
        src_face, src_pred_mask = self.model.decode(self.model.parts["decoder_src"], self.model.encode(src_input))
        dst_face, dst_pred_mask = self.model.decode(self.model.parts["decoder_dst"], self.model.encode(dst_input))
        src_loss = reconstruction_loss(src_face, src_target, src_mask)
        dst_loss = reconstruction_loss(dst_face, dst_target, dst_mask)
        mask_loss = 5 * (F.mse_loss(src_pred_mask, src_mask) + F.mse_loss(dst_pred_mask, dst_mask))
        total = src_loss + dst_loss + mask_loss
        if not torch.isfinite(total).item():
            raise ValueError("训练损失出现非有限值，已停止；可从上次检查点继续")
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0, error_if_nonfinite=True, foreach=False)
        self.optimizer.step()
        self.iteration += 1
        return {key: float(value.detach().cpu()) for key, value in
                (("source_loss", src_loss), ("target_loss", dst_loss), ("mask_loss", mask_loss), ("total_loss", total))}

    @torch.inference_mode()
    def preview(self):
        self.model.eval()
        src, _ = self.source.sample(0)
        dst, _ = self.target.sample(0)
        def tensor(image):
            return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device) / 255
        def pixels(value):
            image = value[0].permute(1, 2, 0).cpu().numpy()
            if not np.isfinite(image).all():
                raise ValueError("训练预览包含非有限值")
            return np.clip(image * 255, 0, 255).round().astype(np.uint8)
        src_face, src_mask = self.model.decode(self.model.parts["decoder_src"], self.model.encode(tensor(src)))
        dst_code = self.model.encode(tensor(dst))
        dst_face, dst_mask = self.model.decode(self.model.parts["decoder_dst"], dst_code)
        swapped, swap_mask = self.model.decode(self.model.parts["decoder_src"], dst_code)
        composite = swapped * swap_mask * dst_mask + tensor(dst) * (1 - swap_mask * dst_mask)
        return np.concatenate((np.concatenate((src, pixels(src_face), pixels(src_mask.repeat(1, 3, 1, 1))), axis=1),
                               np.concatenate((dst, pixels(dst_face), pixels(composite)), axis=1)), axis=0)

    def save(self, directory):
        """Write a new staging directory; caller atomically publishes it as a unit."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, part in self.model.parts.items():
            arrays = part.export_arrays()
            if any(not np.isfinite(value).all() for value in arrays.values()):
                raise ValueError("拒绝保存包含非有限值的模型")
            (directory / f"{PREFIX}_{name}.npy").write_bytes(pickle.dumps(arrays, protocol=4))
        options = {"archi": "df", "face_type": "f", "resolution": self.config["resolution"], **DIMENSIONS,
                   "facework_trainer_version": FORMAT_VERSION}
        (directory / f"{PREFIX}_data.dat").write_bytes(pickle.dumps({"iter": self.iteration, "options": options}, protocol=4))
        torch.save({"format_version": FORMAT_VERSION, "config": self.config, "dimensions": DIMENSIONS,
                    "iteration": self.iteration, "optimizer": self.optimizer.state_dict(),
                    "rng": self.rng.bit_generator.state}, directory / "trainer.pt")
