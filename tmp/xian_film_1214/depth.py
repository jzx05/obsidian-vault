from contact import *
import onnxruntime as ort
cv.setNumThreads(3)
opt=ort.SessionOptions();opt.intra_op_num_threads=5;opt.inter_op_num_threads=1
sess=ort.InferenceSession('depth.dat',sess_options=opt,providers=['CPUExecutionProvider'])
Path('dep').mkdir(exist_ok=True)
def infer(im):
 h,w=im.shape[:2]
 scale=518/min(h,w)
 a=cv.resize(im,(round(w*scale/14)*14,round(h*scale/14)*14),interpolation=cv.INTER_AREA)
 t=(a[:,:,::-1].astype(np.float32)/255.-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
 out=sess.run(None,{'pixel_values':t.transpose(2,0,1)[None].copy()})[0][0]
 a,b=np.percentile(out,[1,99])
 return np.uint8(np.clip((out-a)/(b-a),0,1)*255)
pics=[]
for p in [*Path('th').glob('*_1920.jpg'),Path('tower4.jpg'),Path('terracotta0.jpg')]:
 name=p.stem.split('_')[0]
 if name in ['tw35']:continue
 tag='dep/'+name+'.png'
 if not Path(tag).exists():
  im=cv.imread(str(p));d=infer(im);cv.imwrite(tag,d);print(name,flush=True)
 else:d=cv.imread(tag,0)
 pics.append((name,cv.cvtColor(d,cv.COLOR_GRAY2BGR)))
sheet(pics,'depths',5,188,105)
