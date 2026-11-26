"""Actual local HTTP binary transport, ranges and compute admission."""
from http.client import HTTPConnection
import json
import threading
from types import SimpleNamespace
import pytest
from facework import server

@pytest.fixture
def service(tmp_path,monkeypatch):
    monkeypatch.setattr(server,'IdentityEngine',lambda *a,**kw:SimpleNamespace(status=lambda:{'ready':True,'issues':[]},release=lambda:None))
    runtime=server.Runtime(tmp_path,tmp_path/'assets','cpu',discover_legacy=False)
    httpd=server.LocalServer(('127.0.0.1',0),server.make_handler(runtime))
    thread=threading.Thread(target=httpd.serve_forever,daemon=True);thread.start()
    def request(method,path,body=None,headers=None):
        if isinstance(body,dict):
            body=json.dumps(body);headers={'Content-Type':'application/json',**(headers or {})}
        connection=HTTPConnection('127.0.0.1',httpd.server_address[1],timeout=5)
        try:
            connection.request(method,path,body=body,headers=headers or {})
            response=connection.getresponse();content=response.read();info=dict(response.getheaders())
            if info.get('Content-Type','').startswith('application/json'):content=json.loads(content)
            return response.status,content,info
        finally:connection.close()
    yield runtime,request
    runtime.video.active_id=None;runtime.video.close();runtime.training.close()
    httpd.shutdown();httpd.server_close();thread.join(3)

def test_binary_chunks_range_head_and_attachment(service):
    runtime,request=service
    code,body,_=request('POST','/api/video/uploads',{'filename':'test.mp4','size':10})
    assert code==200;jid=body['job']['id'];url=body['job']['input_url']
    code,body,_=request('PUT',f'/api/video/{jid}/upload?offset=0',b'0123456789',{'Content-Type':'application/octet-stream'})
    assert code==200 and body['received']==10
    assert request('GET',url)[1]==b'0123456789'
    for interval,expected,content_range in [('bytes=2-5',b'2345','bytes 2-5/10'),('bytes=-3',b'789','bytes 7-9/10'),('bytes=8-',b'89','bytes 8-9/10')]:
        code,body,headers=request('GET',url,headers={'Range':interval})
        assert code==206 and body==expected and headers['Content-Range']==content_range
    code,body,headers=request('HEAD',url)
    assert code==200 and body==b'' and headers['Content-Length']=='10'
    assert 'attachment' in request('GET',url+'?download=1')[2]['Content-Disposition']
    for invalid in ('bytes=10-','bytes=5-2','bytes=-0','bytes=0-1,4-5'):
        code,body,headers=request('GET',url,headers={'Range':invalid})
        assert code==416 and headers['Content-Range']=='bytes */10'
    assert request('GET',f'/api/video/{jid}/files/input/%2E%2E%2Fjob.json')[0]==400
    assert request('DELETE',f'/api/video/{jid}')[0]==200
    assert request('GET',url)[0]==400

def test_compute_routes_reject_when_video_is_active_but_status_works(service):
    runtime,request=service
    jid=request('POST','/api/video/uploads',{'filename':'test.mp4','size':10})[1]['job']['id']
    runtime.video.active_id=jid
    runtime.video.jobs[jid]["state"]="running"
    for endpoint in ('/api/analyze','/api/swap','/api/models','/api/training',f'/api/identities/{"a"*32}/profile',f'/api/video/{jid}/reference',f'/api/video/{jid}/mask-preview'):
        code,body,_=request('POST',endpoint,{})
        assert code==400 and '视频任务' in body['error']
    assert request('GET','/api/video')[1]['busy']
    assert request('GET','/api/status')[1]['video_active']
    assert request('DELETE',f'/api/video/{jid}')[0]==400
    assert request('POST',f'/api/video/{jid}/pause',{})[0]==200
    assert runtime.video.stop_event.is_set()

def test_upload_validation_and_origin_restriction(service):
    _,request=service
    jid=request('POST','/api/video/uploads',{'filename':'test.mp4','size':10})[1]['job']['id']
    path=f'/api/video/{jid}/upload?offset=0'
    assert request('PUT',path,b'x',{'Content-Type':'text/plain'})[0]==400
    assert request('PUT',path,b'x',{'Content-Type':'application/octet-stream','Origin':'https://example.com'})[0]==403
    assert request('PUT',path.replace('offset=0','offset=4'),b'x',{'Content-Type':'application/octet-stream'})[0]==400
    assert request('GET',f'/api/video/{jid}')[1]['job']['received']==0


def test_mask_preview_http_is_local_and_does_not_require_source_identity(service,monkeypatch):
    import cv2
    import numpy as np
    from facework.storage import save_png,write_json
    runtime,request=service
    jid=request('POST','/api/video/uploads',{'filename':'test.mp4','size':10})[1]['job']['id']
    runtime.video.jobs[jid].update(state='ready',media={'fps':30,'duration':1})
    directory=runtime.video._directory(jid);rid='c'*32
    save_png(directory/'analysis'/(rid+'.png'),np.full((32,32,3),80,np.uint8))
    write_json(directory/'analysis'/(rid+'.json'),{'faces':[{}]})
    monkeypatch.setattr(runtime.identity_engine,'preview_mask',lambda frame,**kw:np.full(frame.shape[:2],120,np.uint8),raising=False)
    code,body,_=request('POST',f'/api/video/{jid}/mask-preview',{'reference_id':rid,'face_index':0,'color_strength':.5,'mask_top':2})
    assert code==200 and body['preview']['options']['mask_top']==2
    for url in ('url','mask_url'):
        code,png,_=request('GET',body['preview'][url])
        assert code==200 and cv2.imdecode(np.frombuffer(png,np.uint8),1).shape==(32,32,3)
    assert runtime.video.get(jid)['state']=='ready'
