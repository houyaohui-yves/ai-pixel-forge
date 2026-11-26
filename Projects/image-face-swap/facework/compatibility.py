"""Local image-pair diagnostics, not an identity or swap-success predictor.

All thresholds are engineering heuristics. No networks, file I/O, protected
attribute inference, automatic occlusion detection, or aggregate score.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import _image, _landmarks, align_face


OCCLUSION = {"unknown": "尚未人工确认", "clear": "人工确认为无遮挡", "occluded": "人工确认存在遮挡"}
LIMITS = [
    "各项阈值是未经效果数据集校准的工程启发式，不是成功率、身份相似度或美观评分。",
    "二维关键点受透视、表情及检测误差影响；未人工确认遮挡时，不能自动认定无遮挡。",
    "清晰度只是在统一尺度下的纹理统计；锐化、噪声也可能提高数值，不能据此确认真实细节或压缩程度。",
    "颜色取自近似面颊区域，受光照、白平衡、修图和妆容影响，不代表固有肤色或任何身份类别。",
    "当前通用模型生成的人脸区域为 256×256；放大输出不能恢复未生成的真实细节。",
    "源 A 换到目标 B 与反向替换不同；单张图片诊断也不能代表整段视频的效果，仍需实际试换和人工检查。",
]


def _round(value, digits=3):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("人脸测量产生无效数值，请重新检测并选择完整人脸")
    return round(value, digits)


def _inputs(image, face):
    image = _image(image)
    if not isinstance(face, dict) or "box" not in face or "landmarks" not in face:
        raise ValueError("请明确选择一张带有人脸框和 68 个关键点的人脸")
    try:
        points = _landmarks(face["landmarks"])
        box = np.asarray(face["box"], dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("人脸框或 68 个关键点无效，请重新检测") from exc
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("人脸框需包含四个有限坐标且宽高大于零")
    limit = max(image.shape[:2]) * 8
    if np.max(np.abs(points)) > limit or np.max(np.abs(box)) > limit:
        raise ValueError("人脸坐标明显超出图片范围，请重新检测")
    left_eye, right_eye = points[36:42].mean(0), points[42:48].mean(0)
    eye_distance = float(np.linalg.norm(right_eye - left_eye))
    if eye_distance < 1:
        raise ValueError("双眼关键点退化，无法可靠比较素材")
    height, width = image.shape[:2]
    visible = np.maximum(0, np.minimum(box[2:], [width, height]) - np.maximum(box[:2], 0))
    if not np.all(visible > 0):
        raise ValueError("所选人脸位于图片之外，请重新选择")
    return image, points, box, left_eye, right_eye, eye_distance


def _aligned(image, points):
    try:
        aligned, affine = align_face(image, points, 256, "f")
    except (cv2.error, ValueError, OverflowError) as exc:
        raise ValueError("人脸对齐失败，请选择清晰且关键点完整的人脸") from exc
    transformed = cv2.transform(points[None], affine)[0]
    hull = np.clip(transformed, -4096, 4096).round().astype(np.int32)
    face_mask = np.zeros((256, 256), np.uint8)
    cv2.fillConvexPoly(face_mask, cv2.convexHull(hull), 255)
    height, width = image.shape[:2]
    corners = np.array([[(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]], np.float64)
    valid_mask = np.zeros_like(face_mask)
    cv2.fillConvexPoly(valid_mask, np.clip(cv2.transform(corners, affine)[0], -4096, 4096).round().astype(np.int32), 255)
    mask = cv2.bitwise_and(face_mask, valid_mask)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    if np.count_nonzero(mask) < 32:
        raise ValueError("图片内可见人脸区域不足，无法诊断")
    return aligned, affine, transformed, mask


def render_face(image, face):
    """Return an aligned 256px BGR crop and an independent landmark overlay."""
    image, points, *_ = _inputs(image, face)
    aligned, _, transformed, _ = _aligned(image, points)
    overlay = aligned.copy()
    for x, y in transformed:
        if 0 <= x < 256 and 0 <= y < 256:
            cv2.circle(overlay, (round(float(x)), round(float(y))), 1, (30, 240, 80), -1, cv2.LINE_AA)
    return aligned, overlay


def inspect_face(image, face, occlusion="unknown"):
    """Finite JSON measurements for one selected face; never store input arrays."""
    if not isinstance(occlusion, str) or occlusion not in OCCLUSION:
        raise ValueError("遮挡确认需为 unknown、clear 或 occluded")
    image, points, box, eye_left, eye_right, eye_distance = _inputs(image, face)
    aligned, affine, transformed, mask = _aligned(image, points)
    height, width = image.shape[:2]
    size = box[2:] - box[:2]
    visible = np.maximum(0, np.minimum(box[2:], [width, height]) - np.maximum(box[:2], 0))
    visible_fraction = float(np.prod(visible) / np.prod(size))
    inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
    cropped = visible_fraction < .98 or not inside.all()
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    valid = gray[mask > 0]
    small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
    small_mask = cv2.erode(small_mask, np.ones((3, 3), np.uint8))
    sharp_pixels = cv2.Laplacian(small, cv2.CV_32F)[small_mask > 0]
    sharpness = float(sharp_pixels.var()) if sharp_pixels.size >= 16 else 0.
    mean = float(valid.mean())
    dark, light = float(np.mean(valid < 12)), float(np.mean(valid > 244))
    quality = {"width_px": _round(size[0], 1), "height_px": _round(size[1], 1),
               "min_side_px": _round(size.min(), 1), "sharpness_128": _round(sharpness),
               "brightness": _round(mean, 1), "dark_fraction": _round(dark), "light_fraction": _round(light),
               "visible_fraction": _round(visible_fraction), "landmarks_visible_fraction": _round(inside.mean()),
               "cropped": bool(cropped), "blur_risk": bool(sharpness < 25),
               "exposure_risk": bool(mean < 25 or mean > 235 or dark > .4 or light > .4)}
    # Eye-centred orthonormal coordinates remove translation, scale and roll.
    horizontal = (eye_right - eye_left) / eye_distance
    vertical = np.array([-horizontal[1], horizontal[0]])
    normalized = (points - (eye_left + eye_right) / 2) @ np.column_stack([horizontal, vertical]) / eye_distance
    mouth_width = float(np.linalg.norm(normalized[54] - normalized[48]))
    opening = np.mean([np.linalg.norm(normalized[a] - normalized[b]) for a, b in ((61, 67), (62, 66), (63, 65))])
    mouth_open = float(opening / mouth_width) if mouth_width > .05 else None
    yaw = float(2 * normalized[30, 0])
    pose = {"yaw_hint": _round(yaw), "roll_degrees": _round(math.degrees(math.atan2(horizontal[1], horizontal[0])), 1),
            "mouth_open_ratio": _round(mouth_open) if mouth_open is not None else None}
    face_width = float(np.linalg.norm(normalized[16] - normalized[0]))
    face_height = float(normalized[8, 1] - normalized[[19, 24], 1].mean())
    reliable_shape = face_width > .5 and face_height > .5 and mouth_width > .05
    ratios = None
    if reliable_shape:
        ratios = {"width_height": _round(face_width / face_height, 4), "eye_width_ratio": _round(1 / face_width, 4),
                  "nose_vertical": _round(normalized[30, 1], 4),
                  "mouth_vertical": _round(normalized[[48, 54], 1].mean(), 4),
                  "mouth_width": _round(mouth_width, 4),
                  "jaw_width_ratio": _round(np.linalg.norm(normalized[12] - normalized[4]) / face_width, 4)}
    reasons = []
    if occlusion != "clear": reasons.append("遮挡尚未确认" if occlusion == "unknown" else "存在人工确认的遮挡")
    if abs(yaw) > .45: reasons.append("侧脸明显，二维透视影响比例")
    if size.min() < 96: reasons.append("原始人脸像素不足")
    if cropped: reasons.append("人脸或关键点在图片边缘存在缺口")
    if quality["blur_risk"]: reasons.append("清晰度不足，关键点比例需复核")
    if quality["exposure_risk"]: reasons.append("曝光丢失较多细节")
    if not reliable_shape or mouth_open is None: reasons.append("关键点无法构成可靠的五官比例")
    if mouth_open is not None and mouth_open > .25: reasons.append("张口较大，表情影响轮廓比例")
    geometry = {"comparable": not reasons, "reasons": reasons, "ratios": ratios if not reasons else None}
    color = {"available": False, "reason": "需清晰、完整、接近正面且人工确认为无遮挡的面部，才能观察近似面颊区域"}
    if not reasons and abs(yaw) <= .35:
        lab = cv2.cvtColor(aligned.astype(np.float32) / 255., cv2.COLOR_BGR2LAB)
        radius = max(2, round(eye_distance * float(np.linalg.norm(affine[0, :2])) * .16))
        regions = []
        for indices in ((2, 31, 48), (14, 35, 54)):
            center = transformed[list(indices)].mean(0)
            roi = np.zeros((256, 256), np.uint8)
            cv2.circle(roi, tuple(np.rint(center).astype(int)), radius, 255, -1)
            region = lab[(roi > 0) & (mask > 0)]
            if len(region) < 16: break
            regions.append(region)
        if len(regions) == 2:
            values = np.concatenate(regions)
            color = {"available": True, "reason": "近似面颊区域；未使用皮肤或遮挡分割",
                     "lightness": _round(values[:, 0].mean(), 2), "a": _round(values[:, 1].mean(), 2),
                     "b": _round(values[:, 2].mean(), 2), "contrast": _round(values[:, 0].std(), 2),
                     "side_light_difference": _round(abs(regions[0][:, 0].mean() - regions[1][:, 0].mean()), 2)}
    return {"quality": quality, "pose": pose, "geometry": geometry, "color": color, "occlusion": occlusion}


def _observation(label, source, target, unit=""):
    return {"label": label, "source": source, "target": target, "unit": unit}


def _section(key, title, status, summary, observations, recommendations):
    return {"key": key, "title": title, "status": status, "summary": summary,
            "observations": observations, "recommendations": recommendations}


def analyze_pair(source_image, source_face, target_image, target_face, *, source_occlusion="unknown", target_occlusion="unknown"):
    """Explain A→B material risks without identity embeddings or a global score."""
    source = inspect_face(source_image, source_face, source_occlusion)
    target = inspect_face(target_image, target_face, target_occlusion)
    sq, tq = source["quality"], target["quality"]
    quality_messages, quality_tips = [], []
    quality_status, replace = "ok", False
    for role, metrics in (("源 A", sq), ("目标 B", tq)):
        if metrics["min_side_px"] < 96:
            quality_messages.append(f"{role}人脸原始像素偏少")
            quality_tips.append(f"更换{role}中人脸占比更大、原始细节更清楚的照片；放大现有小脸不能补回细节。")
            quality_status = "risk" if metrics["min_side_px"] < 64 else "caution" if quality_status == "ok" else quality_status
            replace |= metrics["min_side_px"] < 48
        if metrics["blur_risk"]:
            quality_messages.append(f"{role}统一尺度下纹理细节偏少，可能模糊")
            quality_tips.append(f"检查{role}眼睛和鼻口是否真正清晰，优先换清晰原片；不要只靠锐化抬高数值。")
            quality_status = "risk"
            replace |= metrics["sharpness_128"] < 12
        if metrics["exposure_risk"]:
            quality_messages.append(f"{role}过暗、过亮或大量像素接近曝光极限")
            quality_tips.append(f"为{role}选择曝光正常的原片，已经丢失的高光或暗部细节无法由调色恢复。")
            quality_status = "risk"; replace = True
        elif metrics["brightness"] < 45 or metrics["brightness"] > 215:
            quality_messages.append(f"{role}整体曝光偏暗或偏亮")
            if quality_status == "ok": quality_status = "caution"
        if metrics["cropped"]:
            quality_messages.append(f"{role}人脸或关键点贴边缺失")
            quality_tips.append(f"换一张{role}轮廓和五官完整保留的照片，裁掉的部分不用于脸型比较。")
            quality_status = "risk"
            replace |= metrics["visible_fraction"] < .75 or metrics["landmarks_visible_fraction"] < .90
    if tq["min_side_px"] > 512:
        quality_messages.append("目标 B 的人脸像素明显大于当前 256×256 生成区域")
        quality_tips.append("先按成片观看尺寸检查目标 B 的细节；高清目标上的生成脸可能显软，单纯提高导出尺寸不能增加模型细节。")
        if quality_status == "ok": quality_status = "caution"
    sections = [_section("quality", "各自素材质量", quality_status, "；".join(quality_messages) or "两张素材未触发当前尺寸、模糊、曝光及裁切风险检查。",
                        [_observation("原始人脸宽 × 高", f"{sq['width_px']:g} × {sq['height_px']:g}", f"{tq['width_px']:g} × {tq['height_px']:g}", "px"),
                         _observation("统一 128 尺度清晰度", sq["sharpness_128"], tq["sharpness_128"], "拉普拉斯方差"),
                         _observation("面部平均亮度", sq["brightness"], tq["brightness"], "0–255"),
                         _observation("人脸框可见比例", sq["visible_fraction"], tq["visible_fraction"], "0–1")], quality_tips)]
    sp, tp = source["pose"], target["pose"]
    yaw_gap = abs(sp["yaw_hint"] - tp["yaw_hint"])
    mouth_gap = None if sp["mouth_open_ratio"] is None or tp["mouth_open_ratio"] is None else abs(sp["mouth_open_ratio"] - tp["mouth_open_ratio"])
    side_face = max(abs(sp["yaw_hint"]), abs(tp["yaw_hint"]))
    pose_status = "risk" if side_face > .80 else "caution" if side_face > .45 or yaw_gap > .20 or mouth_gap is not None and mouth_gap > .08 or max(abs(sp["roll_degrees"]), abs(tp["roll_degrees"])) > 30 else "ok"
    if mouth_gap is None: pose_status = "unknown"
    sections.append(_section("pose", "姿态与张口", pose_status,
        "姿态或张口状态差异需人工复核；不能把投影差异当成真实脸型差异。" if pose_status != "ok" else "当前鼻眼偏移与张口检查未发现明显差异；不代表两张照片的姿态完全相同。",
        [_observation("鼻眼左右偏移", sp["yaw_hint"], tp["yaw_hint"], "启发式，非角度"),
         _observation("画面内倾斜", sp["roll_degrees"], tp["roll_degrees"], "°"),
         _observation("张口相对比例", sp["mouth_open_ratio"], tp["mouth_open_ratio"], "口宽归一化")],
        ["源 A 优先使用清晰、能真实代表本人的正面素材；目标 B 先选较正面的帧试换，再检查侧脸和张嘴场景。"] if pose_status != "ok" else []))
    reasons = [f"源 A：{reason}" for reason in source["geometry"]["reasons"]] + [f"目标 B：{reason}" for reason in target["geometry"]["reasons"]]
    if yaw_gap > .20: reasons.append("两张图片的左右偏转差异较大")
    if mouth_gap is None or mouth_gap > .08: reasons.append("张口状态不同或关键点不足")
    geometry_observations = []
    if reasons:
        geometry_status, geometry_summary = "unknown", "暂不比较几何比例：" + "；".join(reasons)
        geometry_tips = ["使用清晰、完整、接近正面、嘴部状态接近且人工确认无遮挡的照片再比较；当前不对脸型作判断。"]
    else:
        sr, tr = source["geometry"]["ratios"], target["geometry"]["ratios"]
        labels = {"width_height": "轮廓宽高比", "eye_width_ratio": "眼距 / 脸宽", "nose_vertical": "鼻部纵向位置",
                  "mouth_vertical": "嘴部纵向位置", "mouth_width": "嘴宽", "jaw_width_ratio": "下颌宽 / 脸宽"}
        geometry_observations = [_observation(label, sr[key], tr[key], "归一化比值") for key, label in labels.items()]
        difference = max(abs(sr[key] - tr[key]) / max(abs(sr[key]), abs(tr[key]), .1) for key in labels)
        geometry_status = "caution" if difference > .18 else "ok"
        geometry_summary = "部分二维比例差异较明显，试换时关注轮廓残留；这不意味着不同人物不能互换。" if geometry_status == "caution" else "当前可靠条件下，所测二维比例未发现明显差异；不据此保证换脸效果。"
        geometry_tips = ["试换后重点看下颌、鼻口和两侧接缝；必要时调整遮罩范围，避免漏出目标原脸轮廓。"] if geometry_status == "caution" else []
    sections.append(_section("geometry", "可比较的几何比例", geometry_status, geometry_summary, geometry_observations, geometry_tips))
    sc, tc = source["color"], target["color"]
    color_observations = []
    if not sc["available"] or not tc["available"]:
        color_status, color_summary = "unknown", "当前条件不足以可靠比较近似面颊颜色；请先检查正面角度、清晰度、完整性和人工遮挡确认。"
        color_tips = ["使用光线较均匀且未过度修色的原片；颜色指标不等于真实肤色或换脸成功率。"]
    else:
        light_gap = abs(sc["lightness"] - tc["lightness"])
        chroma_gap = math.hypot(sc["a"] - tc["a"], sc["b"] - tc["b"])
        color_status = "caution" if light_gap > 12 or chroma_gap > 12 or abs(sc["side_light_difference"] - tc["side_light_difference"]) > 10 else "ok"
        color_summary = f"近似面颊亮度差 {light_gap:.1f}、Lab 色偏差 {chroma_gap:.1f}；这些可能来自拍摄或修图，色差本身不是不能换脸的理由。"
        color_observations = [_observation("近似面颊亮度", sc["lightness"], tc["lightness"], "Lab L*"),
                              _observation("近似面颊色偏", f"a={sc['a']}, b={sc['b']}", f"a={tc['a']}, b={tc['b']}", "Lab"),
                              _observation("局部亮度对比", sc["contrast"], tc["contrast"], "L* 标准差"),
                              _observation("左右面颊亮度差", sc["side_light_difference"], tc["side_light_difference"], "L*")]
        color_tips = ["试换后检查额头与下颌色差，对比关闭、较低及默认颜色匹配强度；过强校正可能让肤色显灰或失去原有光照。"] if color_status == "caution" else []
    sections.append(_section("color", "可见颜色与光照", color_status, color_summary, color_observations, color_tips))
    occlusion_status = "risk" if "occluded" in (source_occlusion, target_occlusion) else "unknown" if "unknown" in (source_occlusion, target_occlusion) else "ok"
    sections.append(_section("occlusion", "人工遮挡确认", occlusion_status,
        "当前没有自动遮挡检测；以下仅记录人工确认。" + ("基础遮罩可能覆盖手、头发或眼镜。" if occlusion_status == "risk" else ""),
        [_observation("遮挡状态", OCCLUSION[source_occlusion], OCCLUSION[target_occlusion])],
        ["检查手、头发、眼镜和画面边缘；若存在遮挡，优先换一张无遮挡照片，或明确检查试换结果中的遮挡位置。"] if occlusion_status != "ok" else []))
    if replace:
        status, title, summary = "replace", "建议先更换素材", "已发现明显的小脸、细节不足、曝光或缺口问题；先按素材质量建议改善源 A 或目标 B，再做试换。"
    elif any(section["status"] == "risk" for section in sections) or quality_status == "caution" or pose_status == "caution":
        status, title, summary = "risk", "存在需要复核的风险", "当前素材存在可见风险，可以先处理对应问题并做小范围试换；这不是换脸失败概率。"
    elif any(section["status"] == "unknown" for section in sections):
        status, title, summary = "unknown", "暂无法可靠判断", "部分条件尚未确认或不足以比较；请补充人工遮挡确认并检查各项原因。"
    else:
        status, title, summary = "try", "可以进行一次试换", "未触发当前主要素材风险检查；几何与颜色差异仍需结合实际试换结果观察，不保证最终画质。"
    return {"overall": {"status": status, "title": title, "summary": summary}, "sections": sections, "limits": list(LIMITS)}
