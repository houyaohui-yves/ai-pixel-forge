"""Checkpoint transactions, snapshot isolation and asynchronous job controls."""
import json
import pickle
import threading

import numpy as np
import pytest

from facework.storage import Store, write_json
from facework.training import TrainingManager


class ControlledEngine:
    """An engine boundary double: tests scheduling/persistence without GPU timing."""
    entered = None
    release = None
    fail_save_at = None

    def __init__(self, source_dir, target_dir, config, device, resume_path=None):
        self.source_dir, self.target_dir = source_dir, target_dir
        self.iteration = 0
        if resume_path:
            self.iteration = pickle.loads((resume_path / 'Facework_SAEHD_data.dat').read_bytes())['iter']

    def step(self):
        if self.entered:
            self.entered.set()
        if self.release and not self.release.wait(5):
            raise RuntimeError('test barrier timed out')
        self.iteration += 1
        return {'source_loss': .1, 'target_loss': .2, 'mask_loss': .3, 'total_loss': .6}

    def preview(self):
        return np.zeros((128, 192, 3), np.uint8)

    def save(self, directory):
        if self.iteration == self.fail_save_at:
            raise OSError('simulated disk failure')
        for part in ('encoder', 'inter', 'decoder_src', 'decoder_dst'):
            (directory / f'Facework_SAEHD_{part}.npy').write_bytes(b'fixture')
        (directory / 'Facework_SAEHD_data.dat').write_bytes(pickle.dumps({
            'iter': self.iteration, 'options': {'archi': 'df', 'resolution': 128, 'face_type': 'f'}}, protocol=4))
        (directory / 'trainer.pt').write_bytes(b'fixture')


@pytest.fixture
def setup(tmp_path):
    store = Store(tmp_path)
    identities = [store.create_identity(name) for name in ('source', 'target')]
    for identity in identities:
        item_id = 'a' * 32
        directory = store.identity_path(identity['id'])
        (directory / (item_id + '.jpg')).write_bytes(b'aligned-face-fixture')
        write_json(directory / ('item-' + item_id + '.json'), {
            'id': item_id, 'quality': {'yaw': 0}, 'metadata': {'landmarks': []}})
    class Engine(ControlledEngine):
        pass
    published = []
    def publish(job, checkpoint):
        assert (checkpoint / 'trainer.pt').exists()
        published.append(checkpoint)
        return job['id']
    manager = TrainingManager(store, 'cpu', publish, engine_factory=Engine)
    payload = {'name': 'test', 'source_id': identities[0]['id'], 'target_id': identities[1]['id'], 'steps': 2}
    yield store, manager, payload, Engine, published
    if Engine.release:
        Engine.release.set()
    manager.close()


def finish(manager):
    manager.worker.join(8)
    assert not manager.worker.is_alive()
    return manager.status()['jobs'][0]


def test_snapshot_isolation_stop_save_and_resume(setup):
    store, manager, payload, engine, published = setup
    engine.entered, engine.release = threading.Event(), threading.Event()
    job = manager.start({**payload, 'steps': 100})
    assert engine.entered.wait(5)
    # Requests remain responsive while the numerical engine is blocked.
    assert manager.status()['active_id'] == job['id']
    with pytest.raises(ValueError, match='已有训练'):
        manager.start(payload)
    store.delete_item(payload['source_id'], 'a' * 32)
    assert (manager.root / job['id'] / 'source' / ('a' * 32 + '.jpg')).read_bytes() == b'aligned-face-fixture'
    assert manager.stop(job['id'])['state'] == 'stopping'
    engine.release.set()
    paused = finish(manager)
    assert paused['state'] == 'paused'
    assert paused['iteration'] == paused['saved_iteration'] == 1
    assert paused['model_id'] == job['id']
    manager.resume(job['id'], {'steps': 2})
    completed = finish(manager)
    assert completed['state'] == 'completed'
    assert completed['iteration'] == completed['saved_iteration'] == 3
    assert completed['target_iteration'] == 3
    assert len(published) == 2


def test_partial_checkpoint_failure_preserves_committed_resume(setup):
    _, manager, payload, engine, _ = setup
    engine.fail_save_at = 2
    first = manager.start(payload)
    failed = finish(manager)
    assert failed['state'] == 'failed'
    assert failed['saved_iteration'] == 1
    checkpoint, iteration = manager._checkpoint(first['id'])
    assert iteration == 1 and checkpoint.is_dir()
    assert not list(checkpoint.parent.glob('.pending-*'))
    engine.fail_save_at = None
    manager.resume(first['id'], {'steps': 1})
    assert finish(manager)['saved_iteration'] == 2


def test_publication_failure_does_not_hide_committed_progress(setup):
    _, manager, payload, _, _ = setup
    original = manager.on_checkpoint
    def fail(*args):
        raise OSError('registry failure')
    manager.on_checkpoint = fail
    job = manager.start(payload)
    failed = finish(manager)
    assert failed['state'] == 'failed' and failed['saved_iteration'] == 1
    manager.on_checkpoint = original
    manager.resume(job['id'], {'steps': 1})
    assert finish(manager)['state'] == 'completed'


def test_restart_recovers_committed_iteration_not_unsaved_progress(setup):
    store, manager, payload, engine, published = setup
    job = manager.start(payload)
    finish(manager)
    manager.close()
    path = manager.root / job['id'] / 'job.json'
    stored = json.loads(path.read_text())
    stored.update(state='running', iteration=99)
    write_json(path, stored)
    restored = TrainingManager(store, 'cpu', manager.on_checkpoint, engine_factory=engine)
    try:
        recovered = restored.status()['jobs'][0]
        assert recovered['state'] == 'paused'
        assert recovered['iteration'] == recovered['saved_iteration'] == 2
        assert recovered['model_id'] == job['id']
        restored.resume(job['id'], {'steps': 1})
        assert finish(restored)['iteration'] == 3
    finally:
        restored.close()


@pytest.mark.parametrize('change', [
    {'source_id': 'invalid'}, {'resolution': True}, {'batch_size': 3}, {'steps': 0}, {'steps': '100'}, {'name': ''}
])
def test_invalid_start_creates_no_job(setup, change):
    _, manager, payload, _, _ = setup
    with pytest.raises(ValueError):
        manager.start({**payload, **change})
    assert manager.status() == {'jobs': [], 'active_id': None}
    assert not list(manager.root.iterdir())


def test_same_identity_and_empty_library_are_rejected(setup):
    store, manager, payload, _, _ = setup
    with pytest.raises(ValueError, match='不同'):
        manager.start({**payload, 'target_id': payload['source_id']})
    store.delete_item(payload['target_id'], 'a' * 32)
    with pytest.raises(ValueError, match='添加照片'):
        manager.start(payload)


def test_late_stop_during_worker_cleanup_keeps_terminal_state(setup, monkeypatch):
    _, manager, payload, _, _ = setup
    entered, release = threading.Event(), threading.Event()
    def cleanup():
        entered.set()
        assert release.wait(5)
    monkeypatch.setattr('facework.training.gc.collect', cleanup)
    job = manager.start({**payload, 'steps': 1})
    try:
        assert entered.wait(5)
        assert manager.status()['active_id'] == job['id']
        assert manager.stop(job['id'])['state'] == 'completed'
    finally:
        release.set()
    assert finish(manager)['state'] == 'completed'


def test_http_training_controls_remain_responsive_and_block_inference(setup):
    from http.client import HTTPConnection
    from facework.server import LocalServer, Runtime, make_handler
    store, manager, payload, engine, _ = setup
    runtime = Runtime(data_dir=store.root, asset_dir=store.root / 'no-assets', device='cpu', discover_legacy=False)
    runtime.training.close()
    runtime.training = manager
    engine.entered, engine.release = threading.Event(), threading.Event()
    server = LocalServer(('127.0.0.1', 0), make_handler(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(method, path, value=None):
        connection = HTTPConnection('127.0.0.1', server.server_address[1], timeout=2)
        try:
            connection.request(method, path, body=json.dumps(value) if value is not None else None,
                               headers={'Content-Type': 'application/json'})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()
    try:
        status, response = request('POST', '/api/training', {**payload, 'steps': 100})
        assert status == 200
        job_id = response['job']['id']
        assert engine.entered.wait(5)
        status, response = request('GET', '/api/training')
        assert status == 200 and response['active_id'] == job_id
        status, response = request('POST', '/api/swap', {})
        assert status == 400 and '请先暂停训练' in response['error']
        assert request('POST', '/api/training', payload)[0] == 400
        assert request('POST', f'/api/training/{job_id}/stop', {})[0] == 200
        engine.release.set()
        assert finish(manager)['state'] == 'paused'
        status, response = request('POST', f'/api/training/{job_id}/resume', {'steps': 1})
        assert status == 200 and response['job']['target_iteration'] == 2
        assert finish(manager)['state'] == 'completed'
        status, response = request('GET', '/api/status')
        assert status == 200 and response['training_active'] is False
    finally:
        engine.release.set()
        manager.close()
        server.shutdown()
        server.server_close()
        thread.join(3)
