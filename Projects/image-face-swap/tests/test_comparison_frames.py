"""User-selected comparison samples preserve video timing and existing references."""
import io
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from facework.video import media
from test_diagnostics_service import diagnostic_runtime, synthetic_image


@pytest.fixture
def sampled_video(diagnostic_runtime, monkeypatch):
    runtime = diagnostic_runtime
    video = runtime.video
    job = video.create({'filename': 'comparison.mp4', 'size': 20})
    video.upload(job['id'], 0, io.BytesIO(b'x' * 20), 20)
    old_reference = {'id': 'f' * 32, 'time': 0, 'faces': []}
    video.jobs[job['id']].update(state='ready', reference=old_reference.copy(), media={
        'width': 520, 'height': 300, 'fps': 2., 'fps_num': 2, 'fps_den': 1,
        'duration': 6., 'frame_count': 12, 'video_index': 0,
    })
    calls = []
    def samples(path, info, indices):
        calls.append(list(indices))
        for index in indices:
            yield synthetic_image(index + 1)
    monkeypatch.setattr(media, 'selected_frames', samples)
    yield runtime, job['id'], calls, old_reference
    runtime.comparisons.close()


def test_samples_use_distinct_frames_inside_range_and_keep_video_reference(sampled_video):
    runtime, job_id, calls, old_reference = sampled_video
    references = runtime.video.comparison_frames(job_id, {'start': 1, 'end': 5, 'count': 3})
    assert calls == [[2, 6, 9]]
    assert [ref['time'] for ref in references] == [1, 3, 4.5]
    assert all(len(ref['faces']) == 2 for ref in references)
    assert len({ref['id'] for ref in references}) == 3
    assert runtime.video.get(job_id)['reference'] == old_reference
    for ref in references:
        path = runtime.video.file(job_id, 'analysis', ref['id'] + '.png')
        assert json.loads(path.with_suffix('.json').read_text()) == ref
        assert all(runtime.video.file(job_id, 'analysis', Path(face['crop_url']).name).is_file()
                   for face in ref['faces'])
    assert not list((runtime.video._directory(job_id) / 'analysis').glob('.comparison-*'))


def test_samples_single_midpoint_and_short_range_without_duplicate_frames(sampled_video):
    runtime, job_id, calls, _ = sampled_video
    refs = runtime.video.comparison_frames(job_id, {'start': .7, 'end': 2.1, 'count': 1})
    assert calls == [[3]] and refs[0]['time'] == 1.5
    with pytest.raises(ValueError, match='只有 1 个'):
        runtime.video.comparison_frames(job_id, {'start': 1, 'end': 1.5, 'count': 3})


@pytest.mark.parametrize('payload', [
    {'start': 3, 'end': 2, 'count': 3}, {'start': 2, 'end': 2, 'count': 1},
    {'start': -1, 'end': 5, 'count': 3}, {'start': 0, 'end': 7, 'count': 3},
    {'start': '0', 'end': 5, 'count': 3}, {'start': True, 'end': 5, 'count': 3},
    {'start': float('nan'), 'end': 5, 'count': 3}, {'start': 0, 'end': float('inf'), 'count': 3},
    {'start': 0, 'end': 5, 'count': True}, {'start': 0, 'end': 5, 'count': 0},
    {'start': 0, 'end': 5, 'count': 6}, {'start': 0, 'end': 5, 'count': 2.5}, {},
])
def test_bad_sampling_ranges_never_start_decoder(sampled_video, payload):
    runtime, job_id, calls, _ = sampled_video
    with pytest.raises(ValueError):
        runtime.video.comparison_frames(job_id, payload)
    assert calls == []


def test_zero_face_frames_are_returned_for_manual_exclusion(sampled_video, monkeypatch):
    runtime, job_id, _, _ = sampled_video
    monkeypatch.setattr(runtime.pipeline, 'detect', lambda image: [])
    refs = runtime.video.comparison_frames(job_id, {'start': 0, 'end': 6, 'count': 3})
    assert len(refs) == 3 and all(not ref['faces'] for ref in refs)


def test_failed_sample_batch_removes_partial_artifacts(sampled_video, monkeypatch):
    runtime, job_id, _, old_reference = sampled_video
    detect = runtime.pipeline.detect
    counter = 0
    def interrupted(image):
        nonlocal counter
        counter += 1
        if counter == 2:
            raise ValueError('synthetic detection failure')
        return detect(image)
    monkeypatch.setattr(runtime.pipeline, 'detect', interrupted)
    with pytest.raises(ValueError, match='synthetic'):
        runtime.video.comparison_frames(job_id, {'start': 0, 'end': 6, 'count': 3})
    assert not list((runtime.video._directory(job_id) / 'analysis').iterdir())
    assert runtime.video.get(job_id)['reference'] == old_reference


def test_short_decoder_output_is_not_published(sampled_video, monkeypatch):
    runtime, job_id, _, _ = sampled_video
    monkeypatch.setattr(media, 'selected_frames', lambda *args: (image for image in [synthetic_image()]))
    with pytest.raises(ValueError, match='抽帧不完整'):
        runtime.video.comparison_frames(job_id, {'start': 0, 'end': 6, 'count': 3})
    assert not list((runtime.video._directory(job_id) / 'analysis').iterdir())


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='requires local FFmpeg')
@pytest.mark.parametrize('rate', ['12', '30000/1001'])
def test_real_selected_decoder_matches_existing_normalized_timeline(tmp_path, rate):
    path = tmp_path / 'samples.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc2=size=64x48:rate={rate}:duration=1.5',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True, capture_output=True)
    info = media.probe(path)
    all_frames = list(media.frames(path, info, 0, info['frame_count']))
    indices = [1, info['frame_count'] // 2, info['frame_count'] - 1]
    actual = list(media.selected_frames(path, info, indices))
    assert len(actual) == 3
    np.testing.assert_array_equal(actual, [all_frames[index] for index in indices])


@pytest.mark.parametrize('indices', [[], [0, 0], [2, 1], [-1], [12], [True], [1.5], list(range(6))])
def test_selected_decoder_rejects_invalid_indices_without_starting_process(tmp_path, indices):
    with pytest.raises(ValueError):
        list(media.selected_frames(tmp_path / 'missing.mp4', {'frame_count': 12}, indices))
