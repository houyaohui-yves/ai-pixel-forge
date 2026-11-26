"""Real tiny FFmpeg fixtures: timelines, audio offsets and resumable segments."""
from contextlib import closing
from itertools import islice
import shutil
import subprocess
import threading

import numpy as np
import pytest

from facework.video import media


pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")


def ffmpeg(*args):
    result = subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-nostdin", "-y", *map(str, args)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    return result.stdout


def fixture(path, fps="30", duration="2", vf=None, audio=False, offset=None):
    args = ["-f", "lavfi", "-i", f"testsrc2=s=128x96:r={fps}:d={duration}"]
    if audio:
        args += ["-itsoffset", "0.25", "-f", "lavfi", "-i",
                 "aevalsrc=if(between(t\\,0.3\\,0.5)\\,0.8*sin(2*PI*1000*t)\\,0):s=48000:d=2"]
    if vf:
        args += ["-vf", vf, "-fps_mode", "vfr"]
    args += ["-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p"]
    if audio:
        args += ["-c:a", "aac"]
    if offset:
        args += ["-output_ts_offset", str(offset)]
    ffmpeg(*args, path)
    return path


def decoded(path, info, start=0, end=None):
    with closing(media.frames(path, info, start, end or info["frame_count"])) as source:
        return list(source)


def test_capabilities_and_2997_exact_frame_ranges(tmp_path):
    assert media.capabilities()["ready"]
    path = fixture(tmp_path / "rational.mp4", fps="30000/1001", duration="2.002")
    info = media.probe(path)
    assert (info["fps_num"], info["fps_den"]) == (30000, 1001)
    assert info["frame_count"] == 60
    full = decoded(path, info)
    partial = decoded(path, info, 19, 43)
    assert len(full) == 60 and len(partial) == 24
    np.testing.assert_array_equal(partial, full[19:43])
    np.testing.assert_array_equal(media.extract_frame(path, info, 20 / info["fps"]), full[20])


def test_vfr_is_normalized_before_global_frame_trimming(tmp_path):
    path = fixture(tmp_path / "vfr.mp4", vf="select='not(mod(n,3)) + eq(n,31)'")
    info = media.probe(path)
    assert info["variable_frame_rate"]
    all_frames = decoded(path, info)
    assert len(all_frames) == info["frame_count"]
    assert np.array_equal(all_frames[0], all_frames[1])  # repeated on normalized timeline
    np.testing.assert_array_equal(decoded(path, info, 17, 39), all_frames[17:39])


def test_rotation_is_applied_once_and_dimensions_match(tmp_path):
    original = fixture(tmp_path / "original.mp4", duration="0.4")
    rotated = tmp_path / "rotated.mov"
    ffmpeg("-display_rotation", "90", "-i", original, "-c", "copy", rotated)
    info = media.probe(rotated)
    assert (info["width"], info["height"]) == (96, 128)
    assert info["rotation"] in (90, 270)
    frame = media.extract_frame(rotated, info, 0)
    assert frame.shape == (128, 96, 3)
    baseline = media.extract_frame(original, media.probe(original), 0)
    assert any(np.array_equal(frame, np.rot90(baseline, k)) for k in (1, 3))


def test_segments_finalize_preserves_frame_order_and_silent_clip_length(tmp_path):
    path = fixture(tmp_path / "input.mp4", fps="30000/1001", duration="2.002")
    info = media.probe(path)
    first, second = tmp_path / "first's.mp4", tmp_path / "second.mp4"
    with closing(media.frames(path, info, 9, 48)) as source:
        assert media.write_segment(first, islice(source, 17), info) == 17
        assert media.write_segment(second, islice(source, 22), info) == 22
    output = tmp_path / "result.mp4"
    result = media.finalize([first, second], path, info, 9 / info["fps"], 39, output)
    assert result["frame_count"] == 39 and result["audio_index"] == -1
    assert abs(result["duration"] - 39 / info["fps"]) < .001
    actual = decoded(output, media.probe(output))
    expected = decoded(path, info, 9, 48)
    assert len(actual) == len(expected) == 39
    assert np.abs(np.array(actual).astype(float) - expected).mean() < 3
    assert not list(tmp_path.glob("*.ffconcat")) and not list(tmp_path.glob(".*.tmp.mp4"))


def test_audio_offset_and_trim_share_video_timeline(tmp_path):
    original = fixture(tmp_path / "offset.mp4", audio=True, offset=2)
    info = media.probe(original)
    assert info["video_start"] == pytest.approx(2, abs=.04)
    assert info["audio_streams"][0]["start_time"] > info["video_start"]
    segment = tmp_path / "segment.mp4"
    media.write_segment(segment, media.frames(original, info, 12, 42), info)
    output = tmp_path / "with-audio.mp4"
    result = media.finalize([segment], original, info, .4, 30, output)
    assert result["audio_index"] == info["audio_streams"][0]["index"]
    audio = np.frombuffer(ffmpeg("-i", output, "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1"), dtype=np.float32)
    windows = np.sqrt(np.mean(audio[:len(audio)//240*240].reshape(-1, 240)**2, axis=1))
    active = np.flatnonzero(windows > .1) * .005
    # Original tone is at video-relative .55-.75; clipping from .4 puts it at .15-.35.
    assert active[0] == pytest.approx(.15, abs=.025)
    assert active[-1] == pytest.approx(.35, abs=.025)
    assert abs(len(audio) / 48000 - 1) < .04


def test_cancelled_finalization_keeps_existing_result_and_segments(tmp_path):
    original = fixture(tmp_path / "original.mp4", duration="0.2")
    info = media.probe(original)
    segment = tmp_path / "segment.mp4"
    media.write_segment(segment, media.frames(original, info, 0, 6), info)
    output = tmp_path / "output.mp4"
    output.write_bytes(b"previous complete result")
    cancel = threading.Event(); cancel.set()
    with pytest.raises(media.MediaCancelled):
        media.finalize([segment], original, info, 0, 6, output, cancel_event=cancel)
    assert output.read_bytes() == b"previous complete result" and segment.is_file()


def test_partial_segment_failure_does_not_publish(tmp_path):
    original = fixture(tmp_path / "original.mp4", duration="0.2")
    info = media.probe(original)
    output = tmp_path / "segment.mp4"
    def broken():
        yield np.zeros((96, 128, 3), np.uint8)
        raise ValueError("simulated interruption")
    with pytest.raises(ValueError, match="simulated"):
        media.write_segment(output, broken(), info)
    assert not output.exists() and not list(tmp_path.glob(".*.tmp.mp4"))


def test_invalid_or_hdr_inputs_are_rejected(tmp_path):
    broken = tmp_path / "broken.mp4"; broken.write_bytes(b"not video")
    with pytest.raises(ValueError, match="媒体处理失败"):
        media.probe(broken)
    hdr = tmp_path / "hdr.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=s=128x96:d=0.1", "-c:v", "libx264",
           "-x264-params", "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc", hdr)
    with pytest.raises(ValueError, match="HDR"):
        media.probe(hdr)


def test_early_generator_close_terminates_decoder(tmp_path):
    original = fixture(tmp_path / "original.mp4")
    info = media.probe(original)
    source = media.frames(original, info, 0, info["frame_count"])
    next(source)
    source.close()
    with pytest.raises(StopIteration):
        next(source)


def audio_windows(path):
    audio = np.frombuffer(ffmpeg("-i", path, "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1"), dtype=np.float32)
    return np.sqrt(np.mean(audio[:len(audio)//240*240].reshape(-1, 240)**2, axis=1)), len(audio)/48000


def test_audio_before_video_and_audio_tail_are_aligned(tmp_path):
    original = tmp_path / "early-audio.mp4"
    ffmpeg("-itsoffset", "0.5", "-f", "lavfi", "-i", "testsrc2=s=128x96:r=30:d=2",
           "-f", "lavfi", "-i", "aevalsrc=if(between(t\\,0.8\\,1.0)\\,0.8*sin(2*PI*1000*t)\\,0):s=48000:d=1.1",
           "-c:v", "libx264", "-c:a", "aac", original)
    info = media.probe(original)
    assert info["video_start"] == pytest.approx(.5)
    assert info["audio_streams"][0]["start_time"] < info["video_start"]
    segment = tmp_path / "segment.mp4"
    media.write_segment(segment, media.frames(original, info, 6, 36), info)
    output = tmp_path / "result.mp4"
    media.finalize([segment], original, info, .2, 30, output)
    windows, duration = audio_windows(output)
    active = np.flatnonzero(windows > .1) * .005
    assert active[0] == pytest.approx(.1, abs=.025)
    assert active[-1] == pytest.approx(.3, abs=.025)
    assert duration == pytest.approx(1, abs=.04)
    # The selected clip starts after this audio track ended: retain a valid,
    # entirely silent AAC track instead of failing or moving sound to t=0.
    media.write_segment(segment, media.frames(original, info, 42, 60), info)
    media.finalize([segment], original, info, 1.4, 18, output)
    windows, duration = audio_windows(output)
    assert windows.max() < .001 and duration == pytest.approx(.6, abs=.04)


def test_rational_frame_rate_has_no_audio_drift_across_segments(tmp_path):
    original = tmp_path / "markers.mp4"
    expression = "+".join(f"between(t\\,{t}\\,{t+.1})" for t in (.45, 5.45, 10.45))
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=128x96:r=30000/1001:d=12.012",
           "-itsoffset", "0.117", "-f", "lavfi", "-i",
           f"aevalsrc=if({expression}\\,0.8*sin(2*PI*1000*t)\\,0):s=48000:d=12",
           "-c:v", "libx264", "-threads", "1", "-c:a", "aac", "-output_ts_offset", "1.25", original)
    info = media.probe(original)
    start, end = 7, 337
    segments = []
    with closing(media.frames(original, info, start, end)) as source:
        for index in range(start, end, 60):
            path = tmp_path / f"segment-{index}.mp4"
            count = min(60, end-index)
            assert media.write_segment(path, islice(source, count), info) == count
            segments.append(path)
    output = tmp_path / "result.mp4"
    media.finalize(segments, original, info, start/info["fps"], end-start, output)
    windows, duration = audio_windows(output)
    active = np.flatnonzero(windows > .1)
    groups = np.split(active, np.flatnonzero(np.diff(active) > 1)+1)
    assert len(groups) == 3
    for group, marker in zip(groups, (.45, 5.45, 10.45)):
        expected = marker + .117 - start/info["fps"]
        assert group[0]*.005 == pytest.approx(expected, abs=.025)
        assert group[-1]*.005 == pytest.approx(expected+.1, abs=.025)
    assert duration == pytest.approx((end-start)/info["fps"], abs=.04)


def test_finalization_rejects_source_overwrite_and_wrong_frame_count(tmp_path):
    original = fixture(tmp_path / "original.mp4", duration="0.2")
    info = media.probe(original)
    segment = tmp_path / "segment.mp4"
    media.write_segment(segment, media.frames(original, info, 0, 6), info)
    with pytest.raises(ValueError, match="覆盖"):
        media.finalize([segment], original, info, 0, 6, original)
    output = tmp_path / "output.mp4"
    with pytest.raises(ValueError, match="校验失败"):
        media.finalize([segment], original, info, 0, 7, output)
    assert not output.exists() and not list(tmp_path.glob(".*.tmp.mp4"))
