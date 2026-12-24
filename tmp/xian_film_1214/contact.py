import os,sys
sys.path.insert(0,'lib')
import cv2 as cv,numpy as np, math
from pathlib import Path
def sheet(frames,name,cols=5,w=270,h=152):
 if not frames: return
 out=np.zeros(((h+22)*math.ceil(len(frames)/cols),cols*w,3),np.uint8)
 for i,(lab,fr) in enumerate(frames):
  if fr is None: continue
  x,y=(i%cols)*w,(i//cols)*(h+22)
  sc=min(w/fr.shape[1],h/fr.shape[0]);a,b=round(sc*fr.shape[1]),round(sc*fr.shape[0])
  x0,y0=x+(w-a)//2,y+(h-b)//2
  out[y0:y0+b,x0:x0+a]=cv.resize(fr,(a,b),interpolation=cv.INTER_AREA)
  cv.putText(out,lab,(x+5,y+h+17),0,.5,(239,246,251),1,cv.LINE_AA)
 cv.imwrite(name+'.jpg',out)
def movie(path,inter=3,lim=85,s=0):
 c=cv.VideoCapture(path)
 rate=c.get(cv.CAP_PROP_FPS)
 print(path,rate,c.get(cv.CAP_PROP_FRAME_WIDTH),c.get(cv.CAP_PROP_FRAME_HEIGHT),c.get(cv.CAP_PROP_FRAME_COUNT),flush=True)
 if not rate: return []
 if s:c.set(0,s*1000)
 n=0; frames=[]
 while c.grab():
  if n%max(1,round(rate*inter))==0:
   b,f=c.retrieve()
   if b:frames.append(('%s %.2f'%(path.split('.')[0],s+n/rate),cv.resize(f,(320,180),interpolation=cv.INTER_AREA)))
   if len(frames)>=lim:break
  n+=1
 print(n/rate,flush=True);return frames
if __name__=='__main__':
 for f in sys.argv[1:]:
  args=f.split(':')
  sheet(movie(args[0],*[float(a) for a in args[1:]]),Path(args[0]).stem+'-sample')
