from contact import *
from PIL import Image,ImageFont,ImageDraw,ImageFilter
from functools import lru_cache
from math import sin,cos,pi,exp
import random
W,H=1920,864
cw,ch=480,216
cv.setNumThreads(3)
def clamp(v,a=0,b=1):return min(b,max(a,v))
def ease(p):
 p=clamp(p);return p*p*(3-2*p)
def lerp(a,b,p):return a+(b-a)*p
def ss(x):return .5-.5*np.cos(np.pi*np.clip(x,0,1))
clips=[
 (0,'qm1',1.135,1.025,.536,.451,.505,.402, 38,-22,'ridgeline'),
 (8,'wa19',1.05,1.176,.50,.569,.503,.635,0,-18,'gate'),
 (12,'wall',1.008,1.105,.5,.529,.498,.571,0,0,'sand'),
 (16,'ta39',1.17,1.046,.439,.398,.492,.432,19,4,'clay'),
 (20,'ta34',1.18,1.07,.52,.443,.466,.489,-19,0,'clay'),
 (22.75,'clay',1.06,1.008,.5,.5,.5,.5,0,0,'clayfilm'),
 (24,'tw4',1.28,1.016,.489,.602,.499,.52,0,34,'cave'),
 (28,'stove',1.13,1.09,.53,.576,.525,.589,0,0,'spice'),
 (30,'chef',1.11,1.20,.54,.482,.55,.485,0,0,'spice'),
 (31,'steam',1.04,1.1,.5,.424,.486,.455,0,0,'spice'),
 (31.75,'baker',1.019,1.07,.497,.388,.515,.409,0,0,'spice'),
 (33.50,'soup',1.04,1.125,.492,.49,.499,.45,0,0,'spice'),
 (35,'plant',1.025,1.062,.5,.482,.50,.475,0,0,'spice'),
 (36,'toss',1.076,1.14,.524,.56,.526,.534,0,0,'spice'),
 (38,'lift',1.154,1.04,.501,.563,.503,.449,0,0,'spice'),
 (40,'pa0',1.36,1.08,.5,.537,.504,.377,0,25,'brick'),
 (43,'pa1',1.14,1.029,.548,.29,.512,.298,-16,-6,'bricklight'),
 (48,'sun0',1.28,1.058,.537,.498,.499,.53,17,4,'amber'),
 (52,'gd0',1.23,1.08,.401,.526,.488,.507,11,5,'dusk'),
 (56,'dusk',1.018,1.107,.50,.499,.534,.51,0,0,'blue'),
 (60,'market',1.015,1.088,.504,.51,.512,.534,0,0,'market'),
 (62.5,'bbq',1.148,1.08,.48,.497,.511,.524,0,0,'market'),
 (64,'le1',1.2,1.045,.558,.419,.514,.379,-24,1,'fire'),
 (66,'zh1',1.037,1.159,.508,.496,.512,.472,0,-17,'fire'),
 (68,'tower4',1.15,1.004,.499,.513,.502,.502,6,8,'night'),
 (80,'end')]
stills={'tower4','qm1','wa19','ta39','ta34','tw4','pa1','pa0','sun0','gd0','mp2','le1','zh1'}
# Sat, contrast, exposure, warmth, shadow blue, diffusion.
looks={
'ridgeline':(.62,1.08,-2,11,9,.11),
'gate':(.72,1.12,1,12,9,.06),
'sand':(.80,1.22,-7,10,7,.05),
'clay':(.57,1.31,-12,15,7,.07),
'clayfilm':(.82,1.04,10,6,7,.07),
'cave':(.78,1.27,-20,12,6,.055),
'spice':(.96,1.125,-9,10,8,.065),
'brick':(.76,1.142,-2,14,9,.05),
'bricklight':(.86,1.12,-3,15,9,.105),
'amber':(.975,1.13,-10,13,7,.082),
'dusk':(.87,1.09,-7,10,13,.13),
'blue':(.963,1.108,-3,9,8,.123),
'market':(.935,1.16,-18,9,6,.09),
'fire':(.80,1.10,-10,7,4,.082),
'night':(.853,1.09,-12,8,5,.103)}
def axes(w,h):return np.meshgrid(np.float32((np.arange(w)+.5)/w),np.float32((np.arange(h)+.5)/h))
X,Y=axes(cw,ch)
vx,vy=axes(W,H)
def lut(pts):
 s=np.arange(256)
 return np.stack([np.interp(s,pts[0],a) for a in pts[1:]],axis=1).clip(0,255).astype('uint8').reshape((256,1,3))
@lru_cache(None)
def tone(look):
 sat,ct,e,w,c,glow=looks[look];t=np.arange(256,dtype=np.float32)
 s=(t-116)*ct+116+e
 # Film toe and soft highlight shoulder.
 s=3+np.logaddexp(0,(s-5)/10)*10
 s=249-np.logaddexp(0,(249-s)/15)*15
 v=s/255
 a=np.stack([s+c*(1-v)**1.7-w*1.2*v**1.22,s+(.47*c)*(1-v)**1.7+.16*w*v,s-2*(1-v)+w*.85*np.sin(v*2.15)],axis=1)
 q=np.array([[.0722,.7152,.2126]]*3,dtype=np.float32)
 return np.float32(sat*np.eye(3)+(1-sat)*q),np.uint8(np.clip(a,0,255)).reshape((256,1,3))
def grade(a,key,look):
 if look=='ridgeline':
  mono=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
  # Haze, slate ridges and a pale sky.
  tab=lut([[0,53,80,112,144,160,186,205,237,255],[17,30,45,75,110,136,160,188,201,212],[11,24,38,68,102,127,157,186,215,226],[4,11,20,37,66,100,155,206,241,246]])
  a=cv.LUT(cv.cvtColor(mono,cv.COLOR_GRAY2BGR),tab)
 elif look=='gate':
  h,w=a.shape[:2];y=np.arange(h,dtype=np.float32)[:,None]/h
  gray=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
  mix=ss((gray.astype(np.float32)-104)/65)
  v=np.clip((y-.19)*300,0,157)
  sky=np.stack([169+v*.08,151+v*.404,109+v*.94],-1)
  sky=sky+(gray.astype('float32')[:,:,None]-185)*.65
  a=np.uint8(np.clip(a*(1-mix[:,:,None])+sky*mix[:,:,None],0,255))
 elif look in ('clay','cave'):
  h,w=a.shape[:2]
  if key=='ta39':
   d=cv.resize(cv.imread('dep/ta39.png',0),(w,h),interpolation=cv.INTER_LINEAR).astype('float32')/255
   bg=cv.GaussianBlur(a,(0,0),7)
   m=ss((d-.17)/.43).astype('float32')
   a=cv.convertScaleAbs(a,alpha=.99)
   a=np.clip(a*m[:,:,None]+(1-m[:,:,None])*bg*.44,0,255).astype('uint8')
  if key=='ta34':
   d=cv.resize(cv.imread('dep/ta34.png',0),(w,h),interpolation=cv.INTER_LINEAR).astype('float32')/255
   m=ss((d-.11)/.53)
   a=np.uint8(np.clip(a*(.71+.29*m[:,:,None]),0,255))
 m,tab=tone(look)
 a=cv.LUT(cv.transform(a,m),tab)
 if key in ('gd0','le1','zh1','tower4','mp2','sun0','pa1','shop','market','wa19','ta34','ta39','qm1'):
  glow=looks[look][5]
  h,w=a.shape[:2]
  bright=cv.resize(a,(w//6,h//6),interpolation=cv.INTER_AREA)
  bright=cv.GaussianBlur(cv.subtract(bright,(147,147,147,0)),(0,0),4.8)
  a=cv.addWeighted(a,1,cv.resize(bright,(w,h)),glow*1.78,0)
 return a
@lru_cache(3)
def background(key,look):
 fn='tower4.jpg' if key=='tower4' else 'th/'+key+'_1920.jpg';a=cv.imread(fn)
 d=cv.imread('dep/'+key+'.png',0)
 if key=='pa1':
  a=cv.copyMakeBorder(a,79,0,0,0,cv.BORDER_REPLICATE)
  a[:79]=cv.GaussianBlur(a[:79],(21,1),2)
  d=cv.copyMakeBorder(d,round(d.shape[0]*79/1440),0,0,0,cv.BORDER_REPLICATE)
 return grade(a,key,look),cv.GaussianBlur(d.astype(np.float32)/255,(0,0),2.1)
def project(c,p,f):
 _,key,z0,z1,x0,y0,x1,y1,parx,pary,look=c
 par=.5-p
 p=.22*ease(p)+.78*p
 z=lerp(z0,z1,p)
 if key in stills:im,dep=background(key,look)
 else:im=cv.imread('f/'+key+'%03d.jpg'%f)
 h,w=im.shape[:2]
 dx=min(w,h*(W/H))/z;dy=dx*(H/W)
 x=clamp(lerp(x0,x1,p)*w,dx/2+2,w-dx/2-2)
 y=clamp(lerp(y0,y1,p)*h,dy/2+2,h-dy/2-2)
 if key not in stills:
  m=np.float32([[dx/W,0,x-dx/2],[0,dy/H,y-dy/2]])
  v=cv.warpAffine(im,m,(W,H),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_REPLICATE)
  return grade(v,key,look)
 mx=x+(X-.5)*dx;my=y+(Y-.5)*dy
 ds=cv.remap(dep,mx*(dep.shape[1]/w),my*(dep.shape[0]/h),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)-.4
 # Camera motion relative to a focal plane.
 mx+=par*parx*ds;my+=par*pary*ds
 if key in ('gd0','mp2'):
  river=(my/h-(.606 if key=='gd0' else .684))
  q=np.maximum(river,0)
  mask=ss(q*9)
  if key=='mp2':mask*=ss((.059+.94*q-abs(mx/w-.52))*24)
  my+=mask*(1.95*np.sin(218*river+p*9+X*6.7+np.cos(X*12+p*4))+.97*np.sin(475*q-p*8+X*17))
  mx+=mask*(1.7*np.cos(q*121+p*7+X*12))
 mm=cv.resize(cv.merge([mx,my]),(W,H),interpolation=cv.INTER_LINEAR)
 return cv.remap(im,mm,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
