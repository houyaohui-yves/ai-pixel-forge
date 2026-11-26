"""Persistent local video jobs with bounded uploads and segment transactions.

HTTP callers hold Runtime.lock when reserving computation. The worker never
holds that lock, so status/pause/cancel remain responsive during inference.
"""
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import shutil
import threading
import time
import uuid

import cv2
import numpy as np

from ..geometry import align_face, quality_report
from ..pipeline import BlendOptions
from ..storage import Store, save_png, write_json
from . import media
from .processor import FrameProcessor

ACTIVE = {'analyzing', 'running', 'pausing', 'merging'}
SEGMENT_SECONDS = 2
CHUNK_BYTES = 4 * 1024**2
RESERVE_BYTES = 128 * 1024**2
MAX_REVIEW_INTERVALS = 2000


def now():
    return datetime.now(timezone.utc).isoformat()


def number(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not minimum <= value <= maximum or not math.isfinite(value):
        raise ValueError(f'{label}需在 {minimum:g}～{maximum:g} 之间')
    return float(value)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Stopped(Exception):
    pass


class VideoManager:
    def __init__(self, store, pipeline, identity_engine, profiles, processor_factory=FrameProcessor):
        self.store, self.pipeline, self.engine, self.profiles = store, pipeline, identity_engine, profiles
        self.processor_factory = processor_factory
        self.root = store.root / 'video' / 'jobs'
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = {}
        self.active_id = None
        self.worker = None
        self.stop_event = threading.Event()
        self.stop_kind = None
        self.closed = False
        for file in sorted(self.root.glob('*/job.json')):
            try:
                job = json.loads(file.read_text(encoding='utf-8'))
                if Store.validate_id(job['id']) != file.parent.name or job.get('input_name') not in ('original.mp4', 'original.mov'):
                    continue
                if job['state'] in ACTIVE:
                    job.update(state='interrupted', error='上次处理已中断，可从最近完整片段继续。')
                    if not job.get('config'):
                        job.update(state='failed', error='导入分析中断，请重新分析视频。')
                self.jobs[job['id']] = job
                self._save(job)
            except (ValueError, KeyError, OSError, TypeError):
                continue

    def _directory(self, job_id):
        path = (self.root / Store.validate_id(job_id)).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError('无效视频任务路径')
        return path

    def _job(self, job_id):
        Store.validate_id(job_id)
        if job_id not in self.jobs:
            raise ValueError('视频任务不存在')
        return self.jobs[job_id]

    def _save(self, job):
        job['updated_at'] = now()
        write_json(self._directory(job['id']) / 'job.json', job)

    @staticmethod
    def _public(job):
        # Embeddings stay in identity.json and reference records, not API results.
        return deepcopy({key: value for key, value in job.items() if key not in ('input_sha256',)})

    def _url(self, job_id, area, name):
        return f'/api/video/{job_id}/files/{area}/{name}'

    def status(self):
        with self.lock:
            return {'jobs': [self._public(j) for j in sorted(self.jobs.values(), key=lambda j:j['updated_at'], reverse=True)],
                    'active_id': self.active_id, 'busy': self.active_id is not None, 'capabilities': media.capabilities()}

    def get(self, job_id):
        with self.lock:
            return self._public(self._job(job_id))

    def is_active(self):
        with self.lock:
            return self.active_id is not None

    def _available(self):
        if self.closed:
            raise ValueError('服务正在退出')
        if self.active_id is not None:
            raise ValueError('已有视频任务正在处理，请先暂停并等待保存')

    def create(self, payload):
        filename = Path(str(payload.get('filename', '')).replace('\\', '/')).name
        suffix = Path(filename).suffix.lower()
        if suffix not in ('.mp4', '.mov'):
            raise ValueError('首版支持 MP4 / MOV 文件')
        size = payload.get('size')
        if type(size) is not int or size <= 0:
            raise ValueError('视频文件大小无效')
        with self.lock:
            reserved = sum(max(0, j['total_bytes']-j['received']) for j in self.jobs.values() if j['state']=='uploading')
            if size + reserved + RESERVE_BYTES > shutil.disk_usage(self.root).free:
                raise ValueError('磁盘空间不足，无法保存视频副本；请清理空间后重试')
            job_id = uuid.uuid4().hex
            directory = self._directory(job_id)
            directory.mkdir()
            for name in ('input','analysis','preview','segments','checkpoints','output'):
                (directory/name).mkdir()
            name = str(payload.get('name') or Path(filename).stem).strip()[:100] or '视频任务'
            job = {'id':job_id,'name':name,'filename':filename[:180],'input_name':'original'+suffix,
                   'state':'uploading','total_bytes':size,'received':0,'disk_bytes':0,'created_at':now(),
                   'media':None,'config':None,'reference':None,'progress':{},'warnings':[],
                   'review_intervals':[],'preview_url':None,'result_url':None,'error':None,'source_name':None,
                   'input_url':self._url(job_id,'input','original'+suffix)}
            (directory/'input'/job['input_name']).touch()
            self.jobs[job_id]=job
            self._save(job)
            return self._public(job)

    def upload(self, job_id, offset, stream, length):
        if type(offset) is not int or offset < 0 or type(length) is not int or not 0 < length <= CHUNK_BYTES:
            raise ValueError('视频分块需为 1～4 MiB，并提供正确偏移')
        with self.lock:
            job=self._job(job_id)
            if job['state']!='uploading' or offset!=job['received'] or offset+length>job['total_bytes']:
                raise ValueError('上传偏移或任务状态不匹配，请重新选择文件或刷新任务')
            if shutil.disk_usage(self.root).free < length+RESERVE_BYTES:
                raise ValueError('磁盘空间不足，上传已停止')
            path=self._directory(job_id)/'input'/job['input_name']
            try:
                with path.open('r+b') as output:
                    output.seek(offset)
                    remaining=length
                    while remaining:
                        block=stream.read(min(1024**2,remaining))
                        if not block:
                            raise ValueError('上传连接中断，可从已接收位置继续')
                        output.write(block)
                        remaining-=len(block)
                    output.flush()
                job['received']+=length
                job['disk_bytes']=job['received']
                self._save(job)
            except Exception:
                with path.open('r+b') as output:
                    output.truncate(offset)
                job['received']=offset
                raise
            return {'job':self._public(job),'received':job['received']}

    def _launch(self, job, target):
        self.stop_event=threading.Event()
        self.stop_kind=None
        try:
            self._save(job)
            self.active_id=job['id']
            self.worker=threading.Thread(target=self._worker, args=(job['id'],target), daemon=True, name='facework-video')
            self.worker.start()
        except Exception as exc:
            self.active_id=None
            job.update(state='failed',error=f'无法启动视频任务：{str(exc)[:400]}')
            try:self._save(job)
            except OSError:pass
            raise

    def import_video(self, job_id):
        with self.lock:
            self._available()
            job=self._job(job_id)
            if job['received']!=job['total_bytes']:
                raise ValueError('请先完成视频上传')
            if job['state'] not in ('uploading','failed') or job.get('config'):
                raise ValueError('当前任务已完成导入')
            job.update(state='analyzing',error=None)
            self._launch(job,self._probe)
            return self._public(job)

    def _probe(self, job):
        path=self._directory(job['id'])/'input'/job['input_name']
        info=media.probe(path)
        value=digest(path)
        if self.stop_event.is_set():
            raise Stopped()
        with self.lock:
            job.update(media=info,input_sha256=value,state='ready',error=None)
            job['warnings']=['视频原片副本与处理结果保存在本机；需要时请删除任务及文件。',
                             '首版采用固定输出帧率；可变帧率输入会按时间戳规范化。']

    def reference(self, job_id, payload):
        # Called under Runtime.lock, before any other heavy computation starts.
        with self.lock:
            self._available()
            job=self._job(job_id)
            if not job.get('media') or job['state'] in ACTIVE or job['state']=='uploading':
                raise ValueError('请先完成视频分析')
            seconds=number(payload.get('time',0),'参考时间',0,max(0,job['media']['duration']-1/job['media']['fps']))
            directory=self._directory(job_id)
            info=job['media']
        frame=media.extract_frame(directory/'input'/job['input_name'],info,seconds)
        faces=self.pipeline.detect(frame)
        reference_id=uuid.uuid4().hex
        save_png(directory/'analysis'/(reference_id+'.png'),frame)
        records=[]
        for index,face in enumerate(faces):
            crop,_=align_face(frame,face['landmarks'],256,'f')
            name=f'{reference_id}-{index}.png'
            save_png(directory/'analysis'/name,crop)
            records.append({'index':index,'box':np.asarray(face['box']).tolist(),
                            'landmarks':np.asarray(face['landmarks']).tolist(),
                            'crop_url':self._url(job_id,'analysis',name),
                            'quality':quality_report(frame,face['box'],face['landmarks'])})
        reference={'id':reference_id,'time':seconds,'url':self._url(job_id,'analysis',reference_id+'.png'),'faces':records}
        write_json(directory/'analysis'/(reference_id+'.json'),reference)
        with self.lock:
            job['reference']=reference
            self._save(job)
        return reference

    def mask_preview(self, job_id, payload):
        """Show the actual reference-frame alpha without generating an identity."""
        # The HTTP caller holds Runtime.lock, just as it does for reference().
        with self.lock:
            self._available()
            job = self._job(job_id)
            if not job.get('media'):
                raise ValueError('请先完成视频分析')
            directory = self._directory(job_id)
            reference_id = Store.validate_id(payload.get('reference_id'))
            reference_path = directory / 'analysis' / (reference_id + '.json')
            if not reference_path.is_file():
                raise ValueError('参考帧不存在，请重新选择目标人物')
            reference = json.loads(reference_path.read_text(encoding='utf-8'))
            index = payload.get('face_index')
            if type(index) is not int or not 0 <= index < len(reference['faces']):
                raise ValueError('请选择参考帧中的目标人脸')
            options = BlendOptions.from_dict(payload, erode=2)
        frame = cv2.imread(str(directory / 'analysis' / (reference_id + '.png')))
        if frame is None:
            raise ValueError('参考帧无法读取，请重新读取画面')
        mask = self.engine.preview_mask(frame, face=reference['faces'][index], options=options)
        if mask.dtype != np.uint8 or mask.shape != frame.shape[:2]:
            raise ValueError('遮罩预览尺寸或格式无效')
        if not np.any(mask):
            raise ValueError('当前替换范围为空，请减小收缩或重置四边范围')
        alpha = mask.astype(np.float32)[:, :, None] / 255 * .55
        green = np.array([95, 220, 120], np.float32)
        overlay = np.rint(frame.astype(np.float32) * (1 - alpha) + green * alpha).astype(np.uint8)
        # Identical requests share files; filenames change when the mask changes,
        # so browser caches can never show another setting under the same URL.
        signature = hashlib.sha256(reference_id.encode() + str(index).encode() + frame.tobytes() + mask.tobytes()).hexdigest()[:24]
        name = f'mask-preview-{signature}'
        for suffix, pixels in (('.png', mask), ('-overlay.png', overlay)):
            output = directory / 'analysis' / (name + suffix)
            if not output.is_file():
                temporary = output.with_name('.' + output.stem + '.tmp.png')
                try:
                    save_png(temporary, pixels)
                    temporary.replace(output)
                finally:
                    temporary.unlink(missing_ok=True)
        preview = {'url': self._url(job_id, 'analysis', name + '-overlay.png'),
                   'mask_url': self._url(job_id, 'analysis', name + '.png'),
                   'reference_id': reference_id, 'face_index': index, 'options': options.__dict__}
        write_json(directory / 'analysis' / (name + '.json'), preview)
        with self.lock:
            job['disk_bytes'] = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
            self._save(job)
        return preview

    def comparison_frames(self, job_id, payload):
        """Sample a user-chosen range without replacing the video job's reference.

        Called under Runtime.lock, so no inference can start while extracting.
        The UI must select the intended face independently in every frame.
        """
        with self.lock:
            self._available()
            job = self._job(job_id)
            if not job.get('media') or job['state'] == 'uploading':
                raise ValueError('请先完成视频导入分析')
            info = deepcopy(job['media'])
            start = number(payload.get('start'), '开始时间', 0, info['duration'])
            end = number(payload.get('end'), '结束时间', 0, info['duration'])
            count = payload.get('count', 3)
            if type(count) is not int or not 1 <= count <= 5:
                raise ValueError('每次抽取 1～5 帧画面')
            if end <= start:
                raise ValueError('结束时间必须晚于开始时间')
            fps = info['fps_num'] / info['fps_den']
            first = max(0, math.ceil(start * fps - 1e-8))
            last = min(info['frame_count'] - 1, math.ceil(end * fps - 1e-8) - 1)
            available = max(0, last - first + 1)
            if count > available:
                raise ValueError(f'所选范围只有 {available} 个可用帧，请扩大范围或减少抽帧数')
            indices = [(first + last) // 2] if count == 1 else [
                first + ((last - first) * i + (count - 1) // 2) // (count - 1) for i in range(count)
            ]
            directory = self._directory(job_id)
            original = self.file(job_id, 'input', job['input_name'])
            area = directory / 'analysis'
            if not area.resolve().is_relative_to(directory):
                raise ValueError('无效视频抽帧目录')
        pending = area / ('.comparison-' + uuid.uuid4().hex)
        pending.mkdir()
        published = []
        references = []
        try:
            with closing(media.selected_frames(original, info, indices)) as frames:
                for frame_index, frame in zip(indices, frames):
                    faces = self.pipeline.detect(frame)
                    reference_id = uuid.uuid4().hex
                    save_png(pending / (reference_id + '.png'), frame)
                    records = []
                    for index, face in enumerate(faces):
                        crop, _ = align_face(frame, face['landmarks'], 256, 'f')
                        name = f'{reference_id}-{index}.png'
                        save_png(pending / name, crop)
                        records.append({'index': index, 'box': np.asarray(face['box']).tolist(),
                                        'landmarks': np.asarray(face['landmarks']).tolist(),
                                        'crop_url': self._url(job_id, 'analysis', name)})
                    reference = {'id': reference_id, 'time': frame_index / fps, 'frame_index': frame_index,
                                 'url': self._url(job_id, 'analysis', reference_id + '.png'), 'faces': records}
                    write_json(pending / (reference_id + '.json'), reference)
                    references.append(reference)
            if len(references) != count:
                raise ValueError('所选区间抽帧不完整，请重新选择时间范围')
            for path in pending.iterdir():
                destination = area / path.name
                path.replace(destination)
                published.append(destination)
            with self.lock:
                job['disk_bytes'] = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
                self._save(job)
            return references
        except BaseException:
            for path in published:
                path.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(pending, ignore_errors=True)

    def run(self, job_id, payload):
        with self.lock:
            self._available()
            job=self._job(job_id)
            if not job.get('media') or job['state'] in ('uploading','analyzing'):
                raise ValueError('请先完成视频导入分析')
            source_id=Store.validate_id(payload.get('source_identity_id'))
            embedding,profile=self.profiles.get(source_id)
            reference_id=Store.validate_id(payload.get('reference_id'))
            directory=self._directory(job_id)
            reference_path=directory/'analysis'/(reference_id+'.json')
            if not reference_path.is_file():
                raise ValueError('参考帧不存在，请重新选择目标人物')
            ref=json.loads(reference_path.read_text(encoding='utf-8'))
            index=payload.get('face_index')
            if type(index) is not int or not 0<=index<len(ref['faces']):
                raise ValueError('请选择参考帧中的目标人脸')
            duration=job['media']['duration']
            start=number(payload.get('start',0),'开始时间',0,duration)
            end=number(payload.get('end',duration),'结束时间',0,duration)
            if end<=start:
                raise ValueError('结束时间需晚于开始时间')
            fps=job['media']['fps']
            preview=payload.get('preview',False)
            if type(preview) is not bool:
                raise ValueError('预览选项无效')
            start_frame=int(math.ceil(start*fps-1e-8))
            end_frame=min(int(math.ceil(end*fps-1e-8)),int(math.ceil(duration*fps-1e-8)))
            if preview:
                end_frame=min(end_frame,start_frame+max(1,int(10*fps)))
            if end_frame<=start_frame:
                raise ValueError('所选片段不足一帧')
            options=BlendOptions.from_dict(payload, erode=2)
            stability=number(payload.get('stability',.5),'视频稳定强度',0,1)
            audio_index=payload.get('audio_index')
            allowed_audio=[stream['index'] for stream in job['media']['audio_streams']]
            if audio_index is not None and (type(audio_index) is not int or audio_index not in [-1,*allowed_audio]):
                raise ValueError('请选择有效音轨')
            # Freeze a target B reference from the ORIGINAL frame, separately from A.
            frame=cv2.imread(str(directory/'analysis'/(reference_id+'.png')))
            if frame is None:
                raise ValueError('参考帧无法读取')
            self.pipeline.invalidate_model()
            target=self.engine.embed(frame,ref['faces'][index]['landmarks'])
            estimated=(end_frame-start_frame)*job['media']['width']*job['media']['height']*.25+RESERVE_BYTES
            if shutil.disk_usage(directory).free < estimated:
                raise ValueError('可用磁盘空间不足以保存临时片段和结果，请先清理空间')
            snapshot={'source':embedding.tolist(),'target':[target.tolist()],'engine':self.engine.fingerprint,
                      'source_identity_id':source_id,'profile_fingerprint':profile['fingerprint'],'source_item_ids':profile['item_ids']}
            write_json(directory/'identity.json',snapshot)
            for area in ('segments','checkpoints'):
                shutil.rmtree(directory/area)
                (directory/area).mkdir()
            job['config']={'source_identity_id':source_id,'reference_id':reference_id,'face_index':index,
                           'start':start,'end':end,'start_frame':start_frame,'end_frame':end_frame,
                           'preview':preview,'audio_index':audio_index,'stability':stability,**options.__dict__}
            job['source_name']=self.store.identity(source_id,include_items=False)['name']
            job['reference']=ref
            job.update(state='running',error=None,review_intervals=[],swapped_frames=0)
            job['progress']={'completed_frames':0,'total_frames':end_frame-start_frame,'seconds_per_frame':None,'eta_seconds':None}
            if preview:job['preview_url']=None
            else:job['result_url']=None
            self._launch(job,self._process)
            return self._public(job)

    def pause(self, job_id):
        return self._stop(job_id,'pause')

    def cancel(self, job_id):
        with self.lock:
            job=self._job(job_id)
            if self.active_id!=job_id:
                job['state']='canceled'
                self._save(job)
                return self._public(job)
        return self._stop(job_id,'cancel')

    def _stop(self, job_id, kind):
        with self.lock:
            job=self._job(job_id)
            if self.active_id!=job_id:
                raise ValueError('该视频任务当前未在运行')
            # A completed output may still be finishing housekeeping. Completion wins.
            if job['state'] not in ACTIVE:
                return self._public(job)
            self.stop_kind=kind
            job['state']='pausing'
            self.stop_event.set()
            self._save(job)
            return self._public(job)

    def resume(self, job_id):
        with self.lock:
            self._available()
            job=self._job(job_id)
            if job['state'] not in ('paused','interrupted','failed') or not job.get('config'):
                raise ValueError('该任务没有可恢复的视频处理配置')
            if not (self._directory(job_id)/'identity.json').is_file():
                raise ValueError('任务身份快照缺失，请重新开始任务')
            job.update(state='running',error=None)
            self._launch(job,self._process)
            return self._public(job)

    def _worker(self, job_id, target):
        job=self.jobs[job_id]
        try:
            target(job)
        except Exception as exc:
            with self.lock:
                if self.stop_event.is_set() or isinstance(exc,Stopped):
                    job['state']='canceled' if self.stop_kind=='cancel' else 'paused'
                    job['error']=None
                    if not job.get('config'):
                        job.update(state='failed',error='导入分析已停止，可重新分析已上传视频。')
                else:
                    job.update(state='failed',error=str(exc)[:600])
        finally:
            with self.lock:
                try:
                    # Corrupt or missing checkpoints must never strand the global busy flag.
                    cp=self._directory(job_id)/'checkpoints'/'latest.json'
                    if job.get('config') and job['state'] in ('paused','interrupted','failed','canceled'):
                        committed=json.loads(cp.read_text()) if cp.exists() else {'next_frame':job['config']['start_frame']}
                        job['progress']['completed_frames']=committed['next_frame']-job['config']['start_frame']
                        job['review_intervals']=committed.get('review_intervals', [])
                        job['swapped_frames']=committed.get('swapped_frames', 0)
                    job['disk_bytes']=sum(p.stat().st_size for p in self._directory(job_id).rglob('*') if p.is_file())
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    job.update(state='failed', error=f'无法读取任务存档：{str(exc)[:400]}')
                finally:
                    try:
                        self._save(job)
                    finally:
                        self.active_id=None

    def _process(self, job):
        directory=self._directory(job['id'])
        original=directory/'input'/job['input_name']
        if digest(original)!=job['input_sha256']:
            raise ValueError('原视频副本已改变，不能继续旧任务')
        snapshot=json.loads((directory/'identity.json').read_text())
        if snapshot['engine']!=self.engine.fingerprint:
            raise ValueError('换脸引擎版本已改变，请重新创建处理任务')
        config=job['config'];info=job['media'];fps=info['fps']
        options=BlendOptions.from_dict(config, erode=2)
        stability=number(config.get('stability',.5),'视频稳定强度',0,1)
        cp_path=directory/'checkpoints'/'latest.json'
        cp=json.loads(cp_path.read_text()) if cp_path.exists() else {
            'next_frame':config['start_frame'],'segments':[],'processor':None,'review_intervals':[],'swapped_frames':0}
        for segment in cp['segments']:
            path=directory/'segments'/segment['name']
            if Path(segment['name']).name!=segment['name'] or not path.is_file() or digest(path)!=segment['sha256']:
                raise ValueError('已保存视频片段缺失或损坏，请清理临时数据后重新开始')
        processor=self.processor_factory(self.pipeline,self.engine,np.asarray(snapshot['source'],np.float32),
                                         [np.asarray(v,np.float32) for v in snapshot['target']],options,state=cp['processor'],stability=stability)
        count=cp['next_frame']-config['start_frame']
        with self.lock:
            job['review_intervals']=deepcopy(cp['review_intervals'])
            job['swapped_frames']=cp['swapped_frames']
            job['progress']['completed_frames']=count
        elapsed_started=time.monotonic();initial_count=count
        segment_length=max(1,round(fps*SEGMENT_SECONDS))
        with closing(media.frames(original,info,cp['next_frame'],config['end_frame'])) as decoded:
            while cp['next_frame']<config['end_frame']:
                if self.stop_event.is_set():raise Stopped()
                if shutil.disk_usage(directory).free<RESERVE_BYTES:
                    raise ValueError('磁盘空间不足，已保留完整片段；清理空间后可继续')
                first=cp['next_frame'];last=min(config['end_frame'],first+segment_length)
                name=f'{first:012d}-{uuid.uuid4().hex}.mp4'
                reviews=deepcopy(cp['review_intervals']);swapped=cp['swapped_frames']
                def processed():
                    nonlocal count,swapped
                    for frame_index,frame in enumerate(islice(decoded,last-first),first):
                        if self.stop_event.is_set():raise Stopped()
                        output,event=processor.process(frame)
                        if event['swapped']:swapped+=1
                        else:
                            reason=event.get('reason','unmatched')
                            t=frame_index/fps;end=(frame_index+1)/fps
                            if reviews and reviews[-1]['reason']==reason and abs(reviews[-1]['end']-t)<1e-5:
                                reviews[-1]['end']=end
                            elif len(reviews)<MAX_REVIEW_INTERVALS:
                                reviews.append({'start':t,'end':end,'reason':reason})
                            else:
                                reviews[-1].update(end=end,reason='review_limit')
                        count+=1
                        with self.lock:
                            speed=(time.monotonic()-elapsed_started)/max(1,count-initial_count)
                            job['progress'].update(completed_frames=count,seconds_per_frame=speed,
                                                   eta_seconds=(config['end_frame']-config['start_frame']-count)*speed)
                        yield output
                written=media.write_segment(directory/'segments'/name,processed(),info)
                if written!=last-first:
                    raise ValueError('解码帧数不完整，未提交该片段')
                cp={'next_frame':last,'segments':cp['segments']+[{'name':name,'sha256':digest(directory/'segments'/name),'frames':written}],
                    'processor':processor.snapshot(),'review_intervals':reviews,'swapped_frames':swapped}
                write_json(cp_path,cp)
                with self.lock:
                    job['review_intervals']=deepcopy(reviews)
                    job['swapped_frames']=swapped
                    self._save(job)
        if self.stop_event.is_set():raise Stopped()
        with self.lock:
            job['state']='merging';self._save(job)
        area='preview' if config['preview'] else 'output'
        name='preview.mp4' if config['preview'] else 'result.mp4'
        media.finalize([directory/'segments'/s['name'] for s in cp['segments']],original,info,
                       config['start_frame']/fps,config['end_frame']-config['start_frame'],directory/area/name,
                       audio_index=config['audio_index'],cancel_event=self.stop_event)
        if self.stop_event.is_set():raise Stopped()
        with self.lock:
            job['preview_url' if config['preview'] else 'result_url']=self._url(job['id'],area,name)
            job['state']='preview_ready' if config['preview'] else 'completed'
            job['progress']['eta_seconds']=0
            job['warnings']=['基础遮罩不能完整处理手、头发和眼镜遮挡，请检查成片。',
                             '人物匹配阈值是保守启发式；待检查时间段保留原画面，不代表其余帧必定正确。']
            self._save(job)
        # Output has been validated and published; completed runs do not need segments.
        for area in ('segments','checkpoints'):
            shutil.rmtree(directory/area);(directory/area).mkdir()

    def cleanup(self, job_id):
        with self.lock:
            job=self._job(job_id)
            if self.active_id==job_id:
                raise ValueError('请先暂停或取消任务并等待结束')
            for area in ('segments','checkpoints'):
                shutil.rmtree(self._directory(job_id)/area,ignore_errors=True)
                (self._directory(job_id)/area).mkdir()
            if job['state'] in ('paused','failed','interrupted','canceled') and job.get('media'):
                job.update(state='ready',config=None,progress={},error=None)
            job['disk_bytes']=sum(p.stat().st_size for p in self._directory(job_id).rglob('*') if p.is_file())
            self._save(job)
            return self._public(job)

    def delete(self, job_id):
        with self.lock:
            self._job(job_id)
            if self.active_id==job_id:raise ValueError('请先暂停或取消任务并等待结束')
            shutil.rmtree(self._directory(job_id))
            del self.jobs[job_id]

    def file(self, job_id, area, name):
        with self.lock:
            self._job(job_id)
            if area not in ('input','analysis','preview','output') or Path(name).name!=name or Path(name).suffix.lower() not in ('.mp4','.mov','.png'):
                raise ValueError('无效视频文件路径')
            base=self._directory(job_id)/area
            path=(base/name).resolve()
            if not path.is_relative_to(base.resolve()) or not path.is_file():raise ValueError('视频文件不存在')
            return path

    def close(self):
        with self.lock:
            self.closed=True
            if self.active_id:
                self.stop_kind='pause';self.stop_event.set()
        if self.worker and self.worker.is_alive():self.worker.join()
