import argparse
import shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import ast
import json
import math
import subprocess
from collections import Counter, deque
import cv2
import numpy as np
import onnxruntime as ort
from video_inference import infer

COLORS = [(247,205,82),(116,230,154),(223,156,251),(121,185,255),(224,210,158),(91,224,224)]
WHITE=(241,245,250); MUTED=(158,174,193); GREEN=(171,238,89)
def txt(im,s,x,y,size=.5,color=WHITE,bold=1):
    cv2.putText(im,str(s),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,size,color,bold,cv2.LINE_AA)
def card(im,x,y,w,h,color=(37,30,24)):
    cv2.rectangle(im,(x+9,y),(x+w-9,y+h),color,-1)
    cv2.rectangle(im,(x,y+9),(x+w,y+h-9),color,-1)
    for xx in [x+9,x+w-9]:
        for yy in [y+9,y+h-9]:cv2.circle(im,(xx,yy),9,color,-1,cv2.LINE_AA)

class Tracker:
    def __init__(self):
        self.tracks={}; self.next=1; self.counts=Counter(); self.directions=Counter(); self.events=[]
    def update(self,detections,t):
        pairs=[]
        for tid,tr in self.tracks.items():
            if t-tr['time']>.9:continue
            dt=t-tr['time']; pred=tr['center']+tr['velocity']*dt
            for i,(cls,score,box) in enumerate(detections):
                box=np.array(box,float); center=(box[:2]+box[2:])/2
                dist=np.linalg.norm(center-pred)
                size=np.maximum(6,box[2:]-box[:2]); old=np.maximum(6,tr['box'][2:]-tr['box'][:2])
                ratio=np.max(np.maximum(size/old,old/size))
                if dist<max(30,np.linalg.norm(old)*.7)+dt*100 and ratio<2.8:
                    cost=dist/max(25,np.linalg.norm(old)) + (.5 if cls!=tr['votes'].most_common(1)[0][0] else 0)
                    pairs.append((cost,tid,i))
        used=set(); assigned=set()
        for cost,tid,i in sorted(pairs):
            if tid in used or i in assigned:continue
            self.record(self.tracks[tid],detections[i],t);used.add(tid);assigned.add(i)
        for i,d in enumerate(detections):
            if i in assigned:continue
            cls,score,box=d; box=np.array(box,float); center=(box[:2]+box[2:])/2
            self.tracks[self.next]={'id':self.next,'box':box,'center':center,'velocity':np.zeros(2),'time':t,'hits':1,'votes':Counter({cls:score}),'trail':deque([center],maxlen=22),'side':-1 if center[1]<480 else 1,'counted':False}
            self.next+=1
        return [tr for tr in self.tracks.values() if t-tr['time']<.18 and tr['hits']>=3]
    def record(self,tr,d,t):
        cls,score,box=d;box=np.array(box,float);center=(box[:2]+box[2:])/2
        tr['velocity']=.5*tr['velocity']+.5*(center-tr['center'])/max(.01,t-tr['time'])
        tr.update(box=box,center=center,time=t,hits=tr['hits']+1)
        tr['votes'][cls]+=score;tr['trail'].append(center)
        # Coordinates are relative to the road crop. Only confirmed tracks crossing
        # the gate within the road corridor contribute once to cumulative totals.
        side=-1 if center[1]<468 else (1 if center[1]>492 else 0)
        if side and side!=tr['side'] and tr['hits']>=3 and not tr['counted'] and 320<center[0]<690:
            klass=tr['votes'].most_common(1)[0][0]; direction='TOWARD CAMERA' if side==1 else 'AWAY FROM CAMERA'
            self.counts[klass]+=1;self.directions[direction]+=1;tr['counted']=True
            self.events.append({'time_s':round(t,3),'track_id':tr['id'],'class_id':klass,'direction':direction})
        if side:tr['side']=side

def main():
    parser = argparse.ArgumentParser(description="Reproduce the licensed Sri Lankan coastal-road counting demo.")
    parser.add_argument("--video", type=Path, required=True, help="Original 1920x1080 Pexels clip 13047294")
    parser.add_argument("--model", type=Path, default=ROOT / "models/yolo26s_uvh26.onnx")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/Sri_Lanka_Traffic_Count_720p.mp4")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="Path to FFmpeg with libx264 support")
    parser.add_argument("--device-id", type=int, default=1)
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Install FFmpeg or pass --ffmpeg with its executable path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    OUT = args.output.with_suffix("")
    SOURCE = args.video
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(str(args.model),sess_options=options,providers=[('DmlExecutionProvider',{'device_id':str(args.device_id)}),'CPUExecutionProvider'])
    assert session.get_providers()[0]=='DmlExecutionProvider'
    names=ast.literal_eval(session.get_modelmeta().custom_metadata_map['names']);inp=session.get_inputs()[0]
    cap=cv2.VideoCapture(str(SOURCE))
    if not cap.isOpened() or (int(cap.get(3)), int(cap.get(4))) != (1920, 1080):
        raise ValueError('This example uses a crop and gate calibrated in pixels for the original 1920x1080 source clip.')
    sfps=cap.get(5);duration=cap.get(7)/sfps
    writer=cv2.VideoWriter(str(OUT)+'.raw.mp4',cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720));assert writer.isOpened()
    tracker=Tracker();active=[];index=0;processed=0
    # The crop enlarges the traffic corridor for the 640px detector while keeping
    # the original road pixels and the full 19-second timeline.
    crop_bounds=(540,180,1500,1080)
    frames=int(min(19,duration)*30)
    detections_log=[]
    for n in range(frames):
        target=round(n*sfps/30)
        while index<=target:
            ok,frame=cap.read();index+=1
            if not ok:break
        if not ok:break
        x0,y0,x2,y2=crop_bounds;crop=frame[y0:y2,x0:x2].copy();t=n/30
        if n%2==0:
            ds=infer(crop,session,inp,names,640,640,.25)
            active=tracker.update(ds,t);processed+=1
            detections_log.append({'time_s':round(t,3),'confirmed_tracks':len(active)})
        # 960 x 900 source crop letterboxed into a 922 x 520 viewing area.
        # Use a wider source view for the film; map road-crop detections back into it.
        view=frame[170:1080,150:1770].copy();scale=922/1620
        def p(v):return (int((v[0]+540-150)*scale),int((v[1]+180-170)*scale))
        film=cv2.resize(view,(922,518),interpolation=cv2.INTER_AREA)
        for tr in active:
            cls=tr['votes'].most_common(1)[0][0];color=COLORS[cls%6];a=p(tr['box'][:2]);b=p(tr['box'][2:]);cx,cy=p(tr['center'])
            pts=np.array([p(v) for v in tr['trail']],np.int32)
            if len(pts)>1:cv2.polylines(film,[pts],False,color,1,cv2.LINE_AA)
            # Minimal corner brackets keep small vehicles visible.
            for xx,dx in [(a[0],1),(b[0],-1)]:
                for yy,dy in [(a[1],1),(b[1],-1)]:
                    cv2.line(film,(xx,yy),(xx+dx*7,yy),color,1,cv2.LINE_AA)
                    cv2.line(film,(xx,yy),(xx,yy+dy*7),color,1,cv2.LINE_AA)
            txt(film,f"#{tr['id']:02}",a[0],max(12,a[1]-4),.32,color)
        ga=p((320,480));gb=p((690,480));cv2.line(film,ga,gb,GREEN,2,cv2.LINE_AA)
        cv2.circle(film,ga,4,GREEN,-1);cv2.circle(film,gb,4,GREEN,-1)
        txt(film,'COUNTING GATE',ga[0]-10,ga[1]+20,.32,GREEN)
        canvas=np.zeros((720,1280,3),np.uint8)
        for y in range(720):canvas[y,:]=(22+int(y/180),18+int(y/240),15+int(y/300))
        cv2.rectangle(canvas,(20,24),(24,64),GREEN,-1)
        txt(canvas,'TRAFFIC / INTELLIGENCE',38,46,.77,WHITE,2)
        txt(canvas,'SRI LANKA   /   COASTAL ROAD',39,68,.34,MUTED)
        card(canvas,1000,23,258,43,(39,36,28));cv2.circle(canvas,(1017,44),4,GREEN,-1)
        txt(canvas,'YOLO26s  |  ONNX + GPU',1030,49,.42,GREEN)
        canvas[97:615,20:942]=film
        # Small title ribbon on the video area.
        card(canvas,34,110,167,28,(28,25,21));txt(canvas,'TRACKING  /  15 Hz',45,129,.33,WHITE)
        card(canvas,960,97,300,150)
        txt(canvas,'CUMULATIVE VEHICLES',980,126,.41,MUTED)
        txt(canvas,f'{sum(tracker.counts.values()):02}',978,211,2.28,GREEN,3)
        txt(canvas,'GATE CROSSINGS',1101,174,.32,WHITE)
        txt(canvas,'Each track counted once',1101,195,.25,MUTED)
        card(canvas,960,260,144,66);card(canvas,1116,260,144,66)
        txt(canvas,'TOWARD',975,280,.3,MUTED);txt(canvas,tracker.directions['TOWARD CAMERA'],975,311,.8,WHITE,2)
        txt(canvas,'AWAY',1131,280,.3,MUTED);txt(canvas,tracker.directions['AWAY FROM CAMERA'],1131,311,.8,WHITE,2)
        txt(canvas,'CUMULATIVE BY CLASS',977,354,.36,MUTED)
        for row,cls in enumerate([0,1,5,2,3,4]):
            yy=369+row*36; color=COLORS[cls%6]
            cv2.circle(canvas,(982,yy+12),3,color,-1)
            txt(canvas,names[cls].replace('_',' ').upper(),996,yy+16,.36,WHITE)
            txt(canvas,f'{tracker.counts[cls]:02}',1213,yy+17,.53,color,1)
            cv2.line(canvas,(978,yy+28),(1241,yy+28),(47,41,34),1)
        card(canvas,20,633,1240,52)
        txt(canvas,'CONFIRMED NOW',37,654,.3,MUTED);txt(canvas,f'{len(active):02}',37,676,.56,WHITE,1)
        txt(canvas,'COUNT METHOD',222,654,.3,MUTED);txt(canvas,'Tracked line crossings / both directions',222,675,.38,WHITE)
        txt(canvas,'CLIP',910,654,.3,MUTED);txt(canvas,f'{t:04.1f}s / {frames/30:.0f}s',910,675,.4,WHITE)
        txt(canvas,'720p  /  30 FPS',1122,675,.35,GREEN)
        txt(canvas,'Footage: Rudi De Ceuster / Pexels  |  Free-use Pexels license',21,706,.29,MUTED)
        txt(canvas,'Automated counts are estimates',984,706,.29,MUTED)
        cv2.rectangle(canvas,(20,622),(942,625),(53,45,35),-1)
        cv2.rectangle(canvas,(20,622),(20+int(922*(n+1)/frames),625),GREEN,-1)
        writer.write(canvas)
        if n in [150,450]:cv2.imwrite(str(OUT)+f'_preview_{n}.png',canvas)
        if n%60==0:print(f'{n}/{frames} frames | crossings={sum(tracker.counts.values())}',flush=True)
    writer.release();cap.release()
    meta={'source_page':'https://www.pexels.com/video/drone-view-of-traffic-on-a-road-by-the-beach-sri-lanka-13047294/','creator':'Rudi De Ceuster','license':'https://www.pexels.com/license/','duration_s':frames/30,'resolution':[1280,720],'fps':30,'inference_hz':15,'provider':session.get_providers()[0],'count_method':'Confirmed motion tracks crossing a horizontal road gate, counted once per track ID; estimated, not manual ground truth. Moving drone footage can affect track consistency.','total_crossings':sum(tracker.counts.values()),'class_counts':{names[k]:v for k,v in tracker.counts.items()},'directions':dict(tracker.directions),'events':tracker.events}
    OUT.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    ffmpeg=args.ffmpeg
    subprocess.run([ffmpeg,'-y','-i',str(OUT)+'.raw.mp4','-an','-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT)+'.mp4'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':main()
