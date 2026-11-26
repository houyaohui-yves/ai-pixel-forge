"""Persistent uploads and interrupted segment transactions without model weights."""
import io
import json
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from facework.storage import Store, save_png, write_json
from facework.video import jobs

@pytest.fixture
def setup(tmp_path, monkeypatch):
    store=Store(tmp_path); source=store.create_identity('Source A')
    vector=np.zeros(512,np.float32);vector[0]=1
    target=np.zeros(512,np.float32);target[1]=1
    pipeline=SimpleNamespace(invalidate_model=lambda:None)
    engine=SimpleNamespace(fingerprint='engine-v1',embed=lambda *args:target.copy())
    profiles=SimpleNamespace(get=lambda _id:(vector.copy(),{'fingerprint':'profile-v1','item_ids':['a'*32]}))
    state=SimpleNamespace(calls=[],closed=0,sources=[],counts=[],options=[],stabilities=[],gate=None,entered=threading.Event(),final_fail=False)
    info=dict(width=32,height=32,duration=6.,fps=2.,fps_num=2,fps_den=1,frame_count=12,video_index=0,audio_streams=[],video_start=0)
    setup_state=state
    class Processor:
        def __init__(self,pipeline,engine,source,targets,options,state=None,stability=.5):
            self.count=state['count'] if state else 0
            setup_state.sources.append(source.copy())
            setup_state.options.append(options.__dict__.copy())
            setup_state.stabilities.append(stability)
        def snapshot(self):return {'count':self.count}
        def process(self,frame):
            self.count+=1;setup_state.counts.append(self.count)
            if setup_state.gate and self.count==6:
                setup_state.entered.set();assert setup_state.gate.wait(5)
            return frame,{'swapped':int(frame[0,0,0])%2==0,'reason':'identity_mismatch'}
    def frames(path,metadata,first,end):
        state.calls.append((first,end))
        try:
            for index in range(first,end):yield np.full((32,32,3),index,np.uint8)
        finally:state.closed+=1
    def encode(path,iterable,info):
        with path.open('wb') as out:
            count=0
            try:
                for frame in iterable:out.write(bytes([int(frame[0,0,0])])) ;count+=1
            finally:iterable.close()
        return count
    def finalize(paths,original,info,start,count,output,**kwargs):
        if state.final_fail:raise ValueError('merge failed')
        output.write_bytes(b''.join(p.read_bytes() for p in paths))
    monkeypatch.setattr(jobs.media,'probe',lambda path:info.copy())
    monkeypatch.setattr(jobs.media,'capabilities',lambda:{'ready':True,'issues':[]})
    monkeypatch.setattr(jobs.media,'frames',frames)
    monkeypatch.setattr(jobs.media,'write_segment',encode)
    monkeypatch.setattr(jobs.media,'finalize',finalize)
    manager=jobs.VideoManager(store,pipeline,engine,profiles,Processor)
    def make_ready():
        jid=manager.create({'filename':'clip.mp4','size':10})['id']
        manager.upload(jid,0,io.BytesIO(b'0123456789'),10);manager.import_video(jid);wait(manager)
        rid='b'*32;directory=manager._directory(jid)
        save_png(directory/'analysis'/f'{rid}.png',np.zeros((32,32,3),np.uint8))
        write_json(directory/'analysis'/f'{rid}.json',{'id':rid,'time':0,'faces':[{'landmarks':[]}],'url':'reference.png'})
        return jid,{'source_identity_id':source['id'],'reference_id':rid,'face_index':0,'start':0,'end':6}
    yield SimpleNamespace(manager=manager,state=state,make_ready=make_ready,vector=vector,
                          recreate=lambda:jobs.VideoManager(store,pipeline,engine,profiles,Processor))
    if state.gate:state.gate.set()
    manager.close()

def wait(manager):
    manager.worker.join(5)
    assert not manager.worker.is_alive() and not manager.is_active()

def test_upload_offsets_and_failed_chunk_rollback(setup):
    m=setup.manager;jid=m.create({'filename':'C:\\Users\\file.mov','size':10})['id']
    m.upload(jid,0,io.BytesIO(b'abc'),3)
    with pytest.raises(ValueError):m.upload(jid,0,io.BytesIO(b'x'),1)
    with pytest.raises(ValueError):m.upload(jid,3,io.BytesIO(b'x'),3)
    assert m.get(jid)['received']==3
    assert m.file(jid,'input','original.mov').read_bytes()==b'abc'
    with pytest.raises(ValueError):m.import_video(jid)
    with pytest.raises(ValueError):m.file(jid,'input','../job.json')
    m.delete(jid);assert not m.status()['jobs']

def test_single_decoder_complete_and_private_snapshot(setup):
    jid,payload=setup.make_ready();m=setup.manager;m.run(jid,payload);wait(m)
    result=m.get(jid)
    assert result['state']=='completed' and result['progress']['completed_frames']==12
    assert result['swapped_frames']==6 and len(result['review_intervals'])==6
    assert m.file(jid,'output','result.mp4').read_bytes()==bytes(range(12))
    assert setup.state.calls==[(0,12)] and setup.state.closed==1
    assert not list((m._directory(jid)/'segments').iterdir())
    assert not list((m._directory(jid)/'checkpoints').iterdir())
    assert 'input_sha256' not in result and 'embedding' not in json.dumps(result)
    with pytest.raises(ValueError):m.file(jid,'identity','identity.json')
    assert (m._directory(jid)/'identity.json').exists()

def test_pause_rollback_resume_exact_and_frozen(setup):
    jid,payload=setup.make_ready();m=setup.manager;setup.state.gate=threading.Event();m.run(jid,payload)
    assert setup.state.entered.wait(5)
    assert m.status()['busy'] and m.get(jid)['progress']['completed_frames']>=4
    with pytest.raises(ValueError):m.delete(jid)
    with pytest.raises(ValueError):m.cleanup(jid)
    with pytest.raises(ValueError):m.run(jid,payload)
    m.pause(jid);setup.state.gate.set();wait(m)
    assert m.get(jid)['state']=='paused' and m.get(jid)['progress']['completed_frames']==4
    assert m.get(jid)['swapped_frames']==2
    setup.vector[:]=0;setup.vector[5]=1;restored=setup.recreate()
    try:
        restored.resume(jid);wait(restored)
        assert restored.get(jid)['state']=='completed'
        assert restored.file(jid,'output','result.mp4').read_bytes()==bytes(range(12))
        assert setup.state.calls==[(0,12),(4,12)]
        np.testing.assert_array_equal(setup.state.sources[0],setup.state.sources[1])
        assert setup.state.counts==list(range(1,7))+list(range(5,13))
    finally:restored.close()

def test_merge_failure_resume_without_reprocessing(setup):
    jid,payload=setup.make_ready();m=setup.manager;setup.state.final_fail=True;m.run(jid,payload);wait(m)
    assert m.get(jid)['state']=='failed' and m.get(jid)['progress']['completed_frames']==12
    setup.state.final_fail=False;m.resume(jid);wait(m)
    assert m.get(jid)['state']=='completed' and setup.state.calls==[(0,12)]
    assert m.file(jid,'output','result.mp4').read_bytes()==bytes(range(12))

def test_corrupt_checkpoint_releases_busy_and_cleanup_recovers(setup):
    jid,payload=setup.make_ready();m=setup.manager;setup.state.final_fail=True;m.run(jid,payload);wait(m)
    (m._directory(jid)/'checkpoints'/'latest.json').write_text('{broken')
    m.resume(jid);wait(m)
    assert m.get(jid)['state']=='failed' and m.get(jid)['error']
    m.cleanup(jid)
    assert m.get(jid)['state']=='ready' and m.get(jid)['config'] is None
    assert m.file(jid,'input','original.mp4').stat().st_size==10

def test_changed_input_rejected_and_crash_state_recovered(setup):
    jid,payload=setup.make_ready();m=setup.manager;setup.state.final_fail=True;m.run(jid,payload);wait(m)
    m.jobs[jid]['state']='running';m._save(m.jobs[jid]);restored=setup.recreate()
    try:
        assert restored.get(jid)['state']=='interrupted'
        restored.file(jid,'input','original.mp4').write_bytes(b'changed')
        restored.resume(jid);wait(restored)
        assert restored.get(jid)['state']=='failed' and '已改变' in restored.get(jid)['error']
    finally:restored.close()

def test_cancel_cleanup_and_delete(setup):
    jid,payload=setup.make_ready();m=setup.manager;setup.state.gate=threading.Event();m.run(jid,payload)
    assert setup.state.entered.wait(5)
    m.cancel(jid);setup.state.gate.set();wait(m)
    assert m.get(jid)['state']=='canceled'
    with pytest.raises(ValueError):m.resume(jid)
    m.cleanup(jid);assert m.get(jid)['state']=='ready'
    directory=m._directory(jid);m.delete(jid);assert not directory.exists()


@pytest.mark.parametrize('action', ['pause', 'cancel'])
def test_completion_wins_over_stop_during_housekeeping(setup, monkeypatch, action):
    jid,payload=setup.make_ready();m=setup.manager
    entered,release=threading.Event(),threading.Event()
    remove=jobs.shutil.rmtree
    def delayed_cleanup(path,*args,**kwargs):
        if path.name=='segments' and m.jobs[jid]['state']=='completed':
            entered.set()
            assert release.wait(5)
        return remove(path,*args,**kwargs)
    monkeypatch.setattr(jobs.shutil,'rmtree',delayed_cleanup)
    try:
        m.run(jid,payload)
        assert entered.wait(5)
        assert m.is_active()
        assert getattr(m,action)(jid)['state']=='completed'
    finally:
        release.set()
        if m.worker:wait(m)
    assert m.get(jid)['state']=='completed'
    assert m.file(jid,'output','result.mp4').read_bytes()==bytes(range(12))


@pytest.mark.parametrize('failure', ['save', 'thread_start'])
def test_failed_launch_releases_reservation_and_can_retry(setup, monkeypatch, failure):
    jid,payload=setup.make_ready();m=setup.manager
    def fail(*args,**kwargs):
        if failure=='save':raise OSError('simulated disk full')
        raise RuntimeError('simulated thread start failure')
    with monkeypatch.context() as patch:
        if failure=='save':patch.setattr(m,'_save',fail)
        else:patch.setattr(jobs.threading.Thread,'start',fail)
        with pytest.raises((OSError,RuntimeError)):
            m.run(jid,payload)
    assert not m.is_active()
    assert not m.worker or not m.worker.is_alive()
    assert m.get(jid)['state']=='failed'
    m.resume(jid);wait(m)
    assert m.get(jid)['state']=='completed'


def test_canceled_import_can_be_reanalyzed_without_uploading_again(setup, monkeypatch):
    m=setup.manager
    jid=m.create({'filename':'clip.mp4','size':10})['id']
    m.upload(jid,0,io.BytesIO(b'0123456789'),10)
    entered,release=threading.Event(),threading.Event()
    probe=jobs.media.probe
    def delayed_probe(path):
        entered.set()
        assert release.wait(5)
        return probe(path)
    with monkeypatch.context() as patch:
        patch.setattr(jobs.media,'probe',delayed_probe)
        try:
            m.import_video(jid)
            assert entered.wait(5)
            m.cancel(jid)
        finally:
            release.set()
            if m.worker:wait(m)
    assert m.get(jid)['state']=='failed' and m.get(jid)['received']==10
    m.import_video(jid);wait(m)
    assert m.get(jid)['state']=='ready'


def test_nondefault_blending_and_stability_persist_across_resume(setup):
    jid,payload=setup.make_ready();m=setup.manager
    payload.update(color_strength=.35,mask_top=3,mask_bottom=-4,mask_left=2,mask_right=-1,stability=.8)
    setup.state.gate=threading.Event();m.run(jid,payload)
    assert setup.state.entered.wait(5)
    m.pause(jid);setup.state.gate.set();wait(m)
    config=m.get(jid)['config']
    assert all(config[key]==payload[key] for key in ('color_strength','mask_top','mask_bottom','mask_left','mask_right','stability'))
    restored=setup.recreate()
    try:
        restored.resume(jid);wait(restored)
        assert restored.get(jid)['state']=='completed'
        assert setup.state.stabilities==[.8,.8]
        assert setup.state.options[0]==setup.state.options[1]
        assert setup.state.options[1]['color_strength']==.35
    finally:restored.close()


@pytest.mark.parametrize('invalid', [dict(stability=-.1),dict(stability=float('nan')),dict(stability=True),dict(color_strength=2),dict(mask_left=21),dict(mask_bottom=1.5)])
def test_invalid_enhancement_settings_do_not_start_job(setup,invalid):
    jid,payload=setup.make_ready();m=setup.manager
    with pytest.raises(ValueError):m.run(jid,{**payload,**invalid})
    assert not m.is_active() and m.get(jid)['state']=='ready'


def test_mask_preview_needs_no_source_profile_or_inference_and_preserves_config(setup,monkeypatch):
    jid,payload=setup.make_ready();m=setup.manager;calls=[]
    def preview(frame,*,face,options):
        calls.append(options)
        mask=np.zeros(frame.shape[:2],np.uint8);mask[8:24,8:24]=255
        return mask
    def forbidden(*args,**kwargs):raise AssertionError('Mask preview must not infer source identity')
    monkeypatch.setattr(m.engine,'preview_mask',preview,raising=False)
    monkeypatch.setattr(m.engine,'embed',forbidden)
    monkeypatch.setattr(m.profiles,'get',forbidden)
    before=m.get(jid)
    result=m.mask_preview(jid,{'reference_id':payload['reference_id'],'face_index':0,'mask_top':4,'feather':3})
    after=m.get(jid)
    assert before['config']==after['config'] and before['state']==after['state']=='ready'
    assert calls[0].mask_top==4 and calls[0].feather==3
    import cv2
    overlay=cv2.imread(str(m.file(jid,'analysis',result['url'].split('/')[-1])))
    mask=cv2.imread(str(m.file(jid,'analysis',result['mask_url'].split('/')[-1])),cv2.IMREAD_GRAYSCALE)
    assert np.all(overlay[mask==0]==0) and overlay[16,16,1]>overlay[16,16,0]
    assert result['options']['mask_top']==4 and not m.is_active()
    assert m.mask_preview(jid,{'reference_id':payload['reference_id'],'face_index':0,'mask_top':4,'feather':3})['url']==result['url']
    with pytest.raises(ValueError):m.mask_preview(jid,{'reference_id':payload['reference_id'],'face_index':1})
    with pytest.raises(ValueError):m.mask_preview(jid,{'reference_id':'../bad','face_index':0})
