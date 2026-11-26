"""Local FFmpeg media adapter with a single, video-relative CFR timeline.

Frames are generators: consumers that stop early must close them. All image
buffers remain bounded; no sequence of PNG files is written. FFmpeg is an
external dependency supplied by the user, never downloaded by this module.
"""
from __future__ import annotations

from contextlib import closing, suppress
from fractions import Fraction
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

import numpy as np


class MediaCancelled(ValueError):
    pass


def _binary(name):
    override = os.environ.get("FACEWORK_" + name.upper())
    executable = shutil.which(override or name)
    if not executable:
        raise ValueError(f"缺少 {name}，请安装 FFmpeg 或配置 FACEWORK_{name.upper()} 的可执行文件路径")
    return executable


def _run(command, timeout=30):
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("媒体工具启动失败或探测超时，请检查 FFmpeg 与输入文件") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace")[-1800:].strip()
        raise ValueError("媒体处理失败：" + (detail or f"退出码 {result.returncode}"))
    return result.stdout


@lru_cache(maxsize=4)
def _encoder_check(executable):
    output = _run([executable, "-hide_banner", "-encoders"]).decode("utf-8", errors="replace")
    return "libx264" in output and any(" aac " in line for line in output.splitlines())


def capabilities():
    issues = []
    for name in ("ffmpeg", "ffprobe"):
        try:
            path = _binary(name)
            if name == "ffmpeg" and not _encoder_check(path):
                issues.append("当前 FFmpeg 缺少 libx264 或 AAC 编码器，请安装包含它们的版本")
        except ValueError as exc:
            issues.append(str(exc))
    return {"ready": not issues, "issues": issues}


def _file(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("本地视频文件不存在")
    return path


def _number(value, default=0.):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (ValueError, TypeError):
        return default


def _inspect(path):
    fields = (
        "stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,start_time,"
        "duration,time_base,nb_frames,pix_fmt,color_transfer,color_primaries,color_space,"
        "sample_rate,channels,sample_aspect_ratio:stream_disposition=attached_pic,default:"
        "stream_side_data=side_data_type,rotation:stream_tags=rotate,language:"
        "format=format_name,start_time,duration"
    )
    raw = _run([_binary("ffprobe"), "-v", "error", "-protocol_whitelist", "file,pipe",
                "-show_entries", fields, "-of", "json", str(_file(path))])
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("无法读取视频媒体信息") from exc


def _rate(value):
    try:
        rate = Fraction(str(value))
        if 1 <= rate <= 120:
            return rate
    except (ValueError, ZeroDivisionError):
        pass
    return None


def probe(path):
    """Inspect supported SDR video; durations are relative to first video PTS."""
    data = _inspect(path)
    container = data.get("format", {})
    if not {"mov", "mp4"}.intersection(container.get("format_name", "").split(",")):
        raise ValueError("首版仅支持 MP4 / MOV 容器，请先转换视频格式")
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"
               and not s.get("disposition", {}).get("attached_pic")]
    if not streams:
        raise ValueError("文件没有可处理的视频画面")
    video = streams[0]
    if video.get("codec_name") not in ("h264", "hevc"):
        raise ValueError("首版仅支持 H.264 / H.265 视频编码")
    side = video.get("side_data_list", [])
    if (video.get("color_transfer") in ("smpte2084", "arib-std-b67")
            or video.get("color_primaries") == "bt2020"
            or any("dovi" in str(s.get("side_data_type", "")).lower() for s in side)):
        raise ValueError("当前版本仅处理普通 SDR 视频，HDR / Dolby Vision / BT.2020 视频需先明确转换为 SDR")
    rotation = _number(next((s["rotation"] for s in side if "rotation" in s),
                            video.get("tags", {}).get("rotate", 0))) % 360
    if min(abs(rotation - angle) for angle in (0, 90, 180, 270, 360)) > .01:
        raise ValueError("暂不支持非直角旋转的视频")
    rotation = int(round(rotation)) % 360
    width, height = int(video.get("width", 0)), int(video.get("height", 0))
    if rotation in (90, 270):
        width, height = height, width
    if min(width, height) < 16 or min(width, height) > 1080 or max(width, height) > 1920:
        raise ValueError("首版支持最高 1920×1080（竖屏 1080×1920）的 SDR 视频，不会自动缩小原片")
    if width % 2 or height % 2:
        raise ValueError("当前 MP4 输出要求视频宽高为偶数，不会自动裁剪原片")
    sar = video.get("sample_aspect_ratio", "1:1")
    if sar not in (None, "N/A", "0:1", "1:1"):
        raise ValueError("暂不支持非方形像素视频，请先转换为方形像素视频")
    # r_frame_rate usually captures the nominal cadence of VFR phone recordings;
    # avg_frame_rate may be an arbitrary fraction determined by the last packet.
    avg = _rate(video.get("avg_frame_rate"))
    nominal = _rate(video.get("r_frame_rate"))
    rate = nominal or avg
    if rate is None:
        raise ValueError("无法确定合理视频帧率，首版支持 1～120 fps")
    rate = rate.limit_denominator(1001000)
    video_start = _number(video.get("start_time"), _number(container.get("start_time")))
    duration = _number(video.get("duration"))
    if duration <= 0:
        duration = _number(container.get("duration")) - max(0, video_start - _number(container.get("start_time")))
    if not 0 < duration < 7 * 86400:
        raise ValueError("视频时长无效或无法确定")
    count = max(1, int(math.ceil(duration * float(rate) - 1e-6)))
    audios = []
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "audio":
            audios.append({"index": int(stream["index"]), "codec": stream.get("codec_name"),
                           "start_time": _number(stream.get("start_time"), video_start),
                           "duration": _number(stream.get("duration")),
                           "sample_rate": int(stream.get("sample_rate") or 0),
                           "channels": int(stream.get("channels") or 0),
                           "default": bool(stream.get("disposition", {}).get("default")),
                           "language": stream.get("tags", {}).get("language", "und")})
    return {"width": width, "height": height, "duration": duration,
            "fps_num": rate.numerator, "fps_den": rate.denominator, "fps": float(rate),
            "frame_count": count, "video_index": int(video["index"]), "video_start": video_start,
            "audio_streams": audios, "rotation": rotation, "codec": video.get("codec_name"),
            "variable_frame_rate": bool(avg and nominal and abs(float(avg - nominal)) > .001),
            "timeline": "video-relative-cfr", "hdr": False}


def _fps(info):
    return Fraction(int(info["fps_num"]), int(info["fps_den"]))


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def _error(log):
    log.seek(0, os.SEEK_END)
    size = log.tell()
    log.seek(max(0, size - 1800))
    return log.read().decode("utf-8", errors="replace").strip()


def _base():
    return [_binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]


def frames(path, info, start_frame, end_frame):
    """Yield [start,end) BGR frames; close generator if iteration ends early.

    Decode from the original timeline before trimming normalized frames. This
    costs decoding work on resume but avoids keyframe-seek drift and VFR errors.
    The fps EOF policy pads the fractional final interval to the next frame.
    """
    if (type(start_frame) is not int or type(end_frame) is not int
            or start_frame < 0 or end_frame <= start_frame or end_frame > int(info["frame_count"])):
        raise ValueError("视频帧范围无效")
    path = _file(path)
    rate = _fps(info)
    width, height = int(info["width"]), int(info["height"])
    filters = (f"setpts=PTS-STARTPTS,fps=fps={rate.numerator}/{rate.denominator}:start_time=0:"
               f"round=near:eof_action=pass,trim=start_frame={start_frame}:end_frame={end_frame},"
               "setpts=PTS-STARTPTS,setsar=1")
    command = _base() + ["-protocol_whitelist", "file,pipe", "-i", str(path), "-map", f"0:{info['video_index']}",
                         "-an", "-sn", "-dn", "-vf", filters, "-threads", "2", "-filter_threads", "1",
                         "-frames:v", str(end_frame - start_frame),
                         "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
        consumed = 0
        try:
            size = width * height * 3
            while consumed < end_frame - start_frame:
                data = process.stdout.read(size)
                if len(data) != size:
                    process.wait(timeout=10)
                    raise ValueError("视频解码帧数不足或帧尺寸不符：" + _error(log))
                consumed += 1
                # A caller may consume the exact count with islice and close the
                # generator immediately. Validate FFmpeg before handing out the
                # last frame, so that path still checks a successful process exit.
                if consumed == end_frame - start_frame:
                    if process.stdout.read(1):
                        raise ValueError("视频解码产生了超出请求范围的帧")
                    if process.wait(timeout=10):
                        raise ValueError("视频解码失败：" + _error(log))
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("视频解码中断或超时") from exc
        finally:
            process.stdout.close()
            _stop(process)


def extract_frame(path, info, time_seconds):
    time_seconds = float(time_seconds)
    if not math.isfinite(time_seconds) or not 0 <= time_seconds < info["duration"]:
        raise ValueError("参考帧时间需位于视频范围内")
    index = min(int(time_seconds * float(_fps(info))), info["frame_count"] - 1)
    with closing(frames(path, info, index, index + 1)) as decoded:
        return next(decoded)


def selected_frames(path, info, indices):
    """Decode a few distinct CFR samples in one pass, yielding only those frames.

    Select after the same timestamp/fps normalization as frames(). This avoids
    seeking to a keyframe separately for every sample or piping the entire
    selected time range through Python.
    """
    if (not isinstance(indices, list) or not 1 <= len(indices) <= 5
            or any(type(index) is not int or not 0 <= index < info["frame_count"] for index in indices)
            or indices != sorted(set(indices))):
        raise ValueError("请选择 1～5 个按时间排列且不重复的视频帧")
    path = _file(path)
    rate = _fps(info)
    width, height = int(info["width"]), int(info["height"])
    selection = "+".join(f"eq(n\\,{index})" for index in indices)
    filters = (f"setpts=PTS-STARTPTS,fps=fps={rate.numerator}/{rate.denominator}:start_time=0:"
               f"round=near:eof_action=pass,select={selection},setsar=1")
    command = _base() + ["-protocol_whitelist", "file,pipe", "-i", str(path), "-map", f"0:{info['video_index']}",
                         "-an", "-sn", "-dn", "-vf", filters, "-threads", "2", "-filter_threads", "1",
                         "-fps_mode", "passthrough", "-frames:v", str(len(indices)),
                         "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
        try:
            size = width * height * 3
            for position, _ in enumerate(indices):
                data = process.stdout.read(size)
                if len(data) != size:
                    process.wait(timeout=10)
                    raise ValueError("所选区间无法读出足够的画面：" + _error(log))
                if position == len(indices) - 1:
                    if process.stdout.read(1) or process.wait(timeout=10):
                        raise ValueError("抽帧输出异常：" + _error(log))
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3).copy()
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("视频抽帧中断或超时，请缩小时间范围后重试") from exc
        finally:
            process.stdout.close()
            _stop(process)


def write_segment(path, frames_iter, info):
    """Encode a complete silent segment, then atomically publish its MP4."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.stem + "-" + uuid.uuid4().hex + ".tmp.mp4")
    width, height = int(info["width"]), int(info["height"])
    rate = _fps(info)
    command = _base() + ["-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
                         "-framerate", str(rate), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
                         "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p", "-g", str(max(1, round(float(rate) * 2))),
                         "-bf", "0", "-sc_threshold", "0", "-video_track_timescale", str(rate.numerator),
                         "-movflags", "+faststart", "-f", "mp4", str(temporary)]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        count = 0
        try:
            for frame in frames_iter:
                frame = np.asarray(frame)
                if frame.dtype != np.uint8 or frame.shape != (height, width, 3):
                    raise ValueError("待编码视频帧的尺寸或格式不一致")
                process.stdin.write(np.ascontiguousarray(frame).tobytes())
                count += 1
            process.stdin.close()
            if count == 0:
                raise ValueError("不能保存空的视频片段")
            if process.wait(timeout=60):
                raise ValueError("视频片段编码失败：" + _error(log))
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise ValueError("视频片段编码没有产生完整文件")
            temporary.replace(path)
            return count
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("视频片段写入失败，请检查磁盘空间与 FFmpeg：" + _error(log)) from exc
        finally:
            if not process.stdin.closed:
                # The encoder may already have exited (for example disk full).
                # Flushing its closed pipe must not bypass process/file cleanup.
                with suppress(OSError):
                    process.stdin.close()
            try:
                _stop(process)
                if hasattr(frames_iter, "close"):
                    frames_iter.close()
            finally:
                temporary.unlink(missing_ok=True)


def _wait(process, log, cancel_event):
    while process.poll() is None:
        if cancel_event is not None and cancel_event.wait(.1):
            _stop(process)
            raise MediaCancelled("视频合成已取消")
        if cancel_event is None:
            time.sleep(.1)
    if process.returncode:
        raise ValueError("视频合成失败：" + _error(log))


def finalize(segment_paths, original, info, start_seconds, frame_count, output,
             audio_index=None, cancel_event=None):
    """Merge complete segments with video-relative audio. None=first; -1=mute.

    Use -copyts to retain original packet PTS, then subtract the original first
    video PTS plus the requested clip start. aresample inserts/removes leading
    samples against that common timeline; apad fills a short/missing audio tail.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise MediaCancelled("视频合成已取消")
    if type(frame_count) is not int or frame_count <= 0:
        raise ValueError("输出视频帧数无效")
    start_seconds = float(start_seconds)
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("输出视频起点无效")
    rate = _fps(info)
    duration = frame_count / float(rate)
    if start_seconds + duration > info["duration"] + 1 / float(rate) + .001:
        raise ValueError("输出片段超出原视频范围")
    segments = [_file(path) for path in segment_paths]
    if not segments:
        raise ValueError("尚无可合并的视频片段")
    original = _file(original)
    output = Path(output).resolve()
    if output == original or output in segments:
        raise ValueError("输出路径不能覆盖原视频或用于恢复的片段")
    output.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    temporary = output.with_name("." + output.stem + "-" + token + ".tmp.mp4")
    listing = output.with_name("." + token + ".ffconcat")
    audio_streams = info.get("audio_streams", [])
    if audio_index is None:
        audio_index = audio_streams[0]["index"] if audio_streams else -1
    if type(audio_index) is not int or (audio_index != -1 and audio_index not in [s["index"] for s in audio_streams]):
        raise ValueError("请选择有效的原声音轨，或选择不保留声音")
    entries = []
    for segment in segments:
        if any(c in str(segment) for c in "\r\n\0"):
            raise ValueError("视频路径包含不支持的换行字符")
        entries.append("file '" + str(segment).replace("'", "'\\''") + "'")
    command = _base() + ["-copyts", "-protocol_whitelist", "file,pipe", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if audio_index != -1:
        command += ["-protocol_whitelist", "file,pipe", "-i", str(original)]
    command += ["-map", "0:v:0", "-c:v", "copy"]
    if audio_index != -1:
        offset = float(info.get("video_start", 0)) + start_seconds
        # Preserve true packet offsets rather than using PTS-STARTPTS, which
        # would incorrectly move a delayed audio track to the start of video.
        audio_filter = (f"asetpts=PTS-({offset:.12f})/TB,aresample=48000:async=1:first_pts=0,"
                        f"apad,atrim=end={duration:.12f}")
        command += ["-map", f"1:{audio_index}", "-af", audio_filter, "-c:a", "aac", "-b:a", "192k"]
    else:
        command += ["-an"]
    command += ["-t", f"{duration:.12f}", "-map_metadata", "-1", "-map_chapters", "-1",
                "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", "-f", "mp4", str(temporary)]
    try:
        listing.write_text("ffconcat version 1.0\n" + "\n".join(entries) + "\n", encoding="utf-8")
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
            try:
                _wait(process, log, cancel_event)
            finally:
                _stop(process)
        result = probe(temporary)
        raw = _inspect(temporary)
        video = next(s for s in raw["streams"] if s.get("codec_type") == "video")
        if (int(video.get("nb_frames", -1)) != frame_count
                or result["codec"] != "h264" or _fps(result) != rate
                or (result["width"], result["height"]) != (info["width"], info["height"])
                or abs(result["duration"] - duration) > max(.04, 1 / float(rate))
                or bool(result["audio_streams"]) != (audio_index != -1)
                or any(s["codec"] != "aac" or abs(s["duration"] - duration) > .04
                       for s in result["audio_streams"])):
            raise ValueError("视频合成后的帧数、尺寸、时长或音轨校验失败，未发布结果")
        if cancel_event is not None and cancel_event.is_set():
            raise MediaCancelled("视频合成已取消")
        temporary.replace(output)
        return {"frame_count": frame_count, "duration": result["duration"],
                "width": result["width"], "height": result["height"], "fps": float(rate),
                "audio_index": audio_index, "bytes": output.stat().st_size}
    finally:
        listing.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
