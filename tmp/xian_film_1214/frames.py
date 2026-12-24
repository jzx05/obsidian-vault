from contact import *
cv.setNumThreads(4)
Path('f').mkdir(exist_ok=True)
def grab(clip,ranges):
 c=cv.VideoCapture(clip)
 targets={}
 for name,first,n,step in ranges:
  for i in range(n):
   tag='f/'+name+'%03d.jpg'%i
   if not Path(tag).exists():targets[round(first+i*step)]=tag
 if len(targets)==0:return
 for idx in range(1+max(targets)):
  if not c.grab():break
  if idx not in targets:continue
  ok,img=c.retrieve()
  if ok:
   if img.shape[1]>2550:img=cv.resize(img,(2400,1350),interpolation=cv.INTER_AREA)
   cv.imwrite(targets[idx],img,[cv.IMWRITE_JPEG_QUALITY,96])
 c.release()
 print(clip,len(targets),flush=True)
if __name__=='__main__':
 grab('mp1.webm',[('wall',11,64,3)])
 grab('orig14.webm',[('baker',300,30,1),('stove',1850,32,1),('chef',1489,16,1),('soup',944,24,1),('steam',284,16,1),('plant',2680,20,1),('toss',2308,32,1),('lift',2751,32,1),('shop',94,48,1),('bbq',212,32,1),('market',1162,48,1),('cook',180,28,1),('clay',64,22,1)])
 frames=[]
 for name in 'wall baker stove chef soup steam plant toss lift shop bbq market cook clay'.split():
  fs=sorted(Path('f').glob(name+'*jpg'))
  if fs:
   for f in [fs[0],fs[len(fs)//2],fs[-1]]:frames.append((f.stem,cv.resize(cv.imread(str(f)),(340,191),interpolation=cv.INTER_AREA)))
 sheet(frames,'trims',6,265,148)
