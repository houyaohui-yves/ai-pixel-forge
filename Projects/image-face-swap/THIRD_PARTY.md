# 来源与许可

本工作区的 DFL 派生代码采用 GNU GPL version 3，许可证全文见 `LICENSE`。

原项目：[iperov/DeepFaceLab](https://github.com/iperov/DeepFaceLab)。本地参考源统一放在仓库根目录 `LocalReferences/DeepFaceLab/`，搬迁前兼容原位置 `DeepFaceLab/`。`LocalReferences/` 的内容由根目录 `.gitignore` 排除，不随本项目提交。

| 本地实现 | 参考来源 | 修改内容 |
| --- | --- | --- |
| `facework/detection.py` | `facelib/S3FDExtractor.py`、`facelib/FANExtractor.py` | 推理迁移到 PyTorch，保留卷积、归一化和坐标约定；输入校验；最多 8 脸 |
| `facework/model.py` | `core/leras/archis/DeepFakeArchi.py`、`models/Model_SAEHD/Model.py`、`core/leras/ops/__init__.py` | 独立 df/df-d 推理、DFL 像素重排、严格模型检查 |
| `facework/training_core.py` | SAEHD 的共享编码器/中间层、源目标双解码器结构及重建训练流程 | 轻量 PyTorch df 训练；与推理共享计算图；本地采样增强、损失、优化器和续训状态，不是原版训练器的完整移植 |
| `facework/geometry.py` | `facelib/LandmarksProcessor.py`、`core/mathlib/umeyama.py` | 33 点模板和对齐，输入校验、启发式质量提示、预乘 alpha 融合 |
| `facework/storage.py` 的 DFLJPG 导出 | `DFLIMG/DFLJPG.py` | 独立 APP15 元数据写入，保留原图和来源变换 |
| `facework/weights.py` | DFL `core/leras/layers/Saveable.py` 的权重格式 | 白名单 NumPy 反序列化，不允许任意 Python 全局对象；缺权重报错 |

DeepFaceLab 的 FAN 文件说明其源自 [1adrianb/face-alignment](https://github.com/1adrianb/face-alignment)。这里保留该来源说明。

PyTorch、NumPy、Pillow、OpenCV 和 ONNX Runtime 通过独立依赖安装，各自使用其上游许可证。该工作区不随 Git 复制或重新分发训练权重；本机 DFL 权重来自已有 DFL 目录与旧整合包。

## 人物身份推理

`facework/identity_engine.py` 的模型输入输出适配参考本机 `LocalReferences/FaceFusion-3.9.2/` 中的 `face_recognizer.py`、`face_helper.py` 与 `processors/modules/face_swapper/core.py`：五点模板、RGB 张量归一化、ArcFace 单位化特征和 HyperSwap 输入协议。身份档案管理、失效检查、HTTP 接口和本地界面由本工作区实现。不依赖完整 FaceFusion 应用，也没有修改其下载或检查流程。

参考项目为 [FaceFusion](https://github.com/facefusion/facefusion)，其源码许可见本机参考目录的 `LICENSE.md`（OpenRAIL-AS）；不能把参考源码或权重统称为 GPLv3。当前适配不打包参考工程。

用户手动下载的预训练权重单独保存于被 Git 忽略的 `LocalReferences/FaceFusion-models/`：

| 文件 | 发布页面 | 参考源码中标注的许可 |
| --- | --- | --- |
| `arcface_w600k_r50.onnx` | [FaceFusion models-3.0.0](https://huggingface.co/facefusion/models-3.0.0/blob/main/arcface_w600k_r50.onnx) | Non-Commercial |
| `hyperswap_1a_256.onnx` | [FaceFusion models-3.3.0](https://huggingface.co/facefusion/models-3.3.0/blob/main/hyperswap_1a_256.onnx) | ResearchRAIL |

这些是权重来源标注，不代表应用的 GPLv3 自动覆盖它们，也不构成对分发兼容性的确认。若以后打包分发软件或权重，应单独核对对应许可原文；本轮只接入用户已下载的本机文件。

本工作区新增的网页、HTTP 适配层、素材管理与测试，作为该 GPLv3 派生应用的一部分提供。
