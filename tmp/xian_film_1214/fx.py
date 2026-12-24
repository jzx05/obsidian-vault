from letter import *
def fogcloud(seed,w,h,base):
 r=np.random.default_rng(seed)
 return np.float32(sum(cv.resize(r.normal(0,1,(round(base*2**i),round(base*3*2**i))),(w,h),interpolation=cv.INTER_CUBIC)*.5**i for i in range(5)))
fog=fogcloud(5,cw*2,ch,4)
vig=np.float32(1-.171*(2*(X-.5))**2-.125*(2*(Y-.47))**2)
vlight=np.stack((vig,)*3,-1)
def lights(im,i,k,b,p):
 v=vlight.copy()
 if k=='qm1':
  col=round(51*p)
  mist=fog[:,col:col+cw]*.046*np.exp(-((Y-.54)/.24)**2)
  v+=mist[:,:,None]
  v*=.835+.165*ease(p)
 if k in ('ta39','ta34','tw4'):
  v*=.84+.42*np.exp(-((X-(p*.32+.22))/.24)**2-((Y-.3)/.7)**2)[:,:,None]
 if k in ('wa19','pa1','sun0'):
  xx,yy,spread={'wa19':(.09,.67,.185),'pa1':(.84,.18,.325),'sun0':(.247,.63,.24)}[k]
  gleam=np.exp(-((X-xx-.034*p)/spread)**2-((Y-yy+.037*p)/(spread*1.48))**2)
  v+=gleam[:,:,None]*np.float32([-.028,.023,.22])*(.6+.38*sin(pi*p))
 if k in ('le1','zh1','tower4'):
  v+=np.float32([.003,.022,.073])*(np.sin(X*6.12-p*5.87+Y*.83)*.5+.5)[:,:,None]
 if 70.95<=b:
  w=ease((b-71.25)/1.78)
  v*=1-.823*w
 for start,end,clock,name,en,x,y,dark in labels:
  if start<=b<end and not dark:
   a=ease((b-start)/.8)*(1-ease((b-end+.6)/.57))
   v*=1-a*(.83 if k=='le1' else .58)*np.exp(-((X-(x+174)/W)/.217)**2-((Y-(y+62)/H)/.195)**2)[:,:,None]
 a=cv.multiply(im,cv.resize(v,(W,H)),dtype=cv.CV_8U)
 if b>71.25:
  c=ease((b-71.25)/1.78)
  a=cv.add(a,(15*c,13*c,8*c,0))
 return a
birds=[(0,0,1.04,0),(-44,-21,.78,.45),(-81,-34,.97,1.9),(-166,-69,.64,3.61),(-103,16,.88,2.3),(-181,48,.59,1.2),(-235,52,.45,2.4)]
def flock(im,b):
 k=(b-8)/4.
 for j,(dx,dy,sc,offset) in enumerate(birds):
  x=round(136+660*k+dx+26*sin(k*2+offset))
  y=round(167-129*k+dy+12*sin(k*6+offset))
  if x<26 or x>1890 or y<20 or y>850:continue
  t=sin(k*(27+j*.7)+offset)
  r=round((9+4*k)*sc);d=int(t*7*sc)
  u=np.array([[x-r,y-d],[x-r//2,y-d//2-2],[x,y],[x+r//2,y-2-d//3],[x+r,y-d],[x+r//2,y-d//2],[x,y+3],[x-r//2,y-d//2]],np.int32)
  cv.fillPoly(im,[u],(44,50,49),lineType=cv.LINE_AA)
def dust(im,k,b,p):
 r=random.Random(189)
 if k in ('ta34','ta39','tw4'):
  for j in range(82):
   v=r.uniform(.52,1.9);x=round((r.random()*W+v*56*p)%W)
   y=round((r.random()*H+v*18*p)%H)
   a=(.27+.67*sin(r.random()*13+p*3.9)**2)*(.62 if j%9!=0 else 1)
   strength=round((41+35*v)*a)
   if x>4 and x<W-5 and y>4 and y<H-5:
    patch=im[y-4:y+5,x-4:x+5]
    g=pk[j%4]*strength
    cv.add(patch,np.uint8(g),dst=patch)
def startrail(im,p):
 # Light traces follow the traffic around the Bell Tower.
 m=np.zeros((432,960,3),np.uint8)
 z=lerp(1.15,1.004,.22*ease(p)+.78*p)
 cx=lerp(.499,.502,.22*ease(p)+.78*p)*800;cy=lerp(.513,.502,.22*ease(p)+.78*p)*471.25
 for j in range(11):
  a=(j*1.763+4.35*p)%(2*pi);r=289+8*(j%3)
  line=[]
  for k in range(36):
   t=a-k*.0078;co=cos(t);si=sin(t)
   x=round(480+1.2*z*(403+r*co-7*si-cx))
   y=round(216+1.2*z*(318+(56+(j%4)*2.7)*si-3*co-cy))
   if -0.12<si and 0<x<960 and 0<y<432:
    line.append([x,y])
  if len(line)>2:
   for portion,scale in [(1,.38),(.68,.65),(.25,1)]:
    c=(41,72,167) if j%3 else (162,151,112)
    v=np.array(line[:int(len(line)*portion)])
    if len(v)>=2:cv.polylines(m,[v],False,tuple(int(q*scale) for q in c),1,cv.LINE_AA)
 m=cv.addWeighted(m,.79,cv.GaussianBlur(m,(0,0),2.2),2.7,0)
 cv.add(im,cv.resize(m,(W,H)),im)
pk=[]
for z in [.48,.72,1.01,1.68]:
 yy,xx=np.mgrid[-4:5,-4:5]
 pk.append(np.exp(-.5*(xx**2+yy**2)/(z*z))[:,:,None]*np.float32([.53,.89,1.]))
grain=np.random.default_rng(4488).normal(0,1.26,(1080,2240)).round().astype('int16')
def imageframe(ix,noletter=False):
 b=ix/16
 i=max(i for i,c in enumerate(clips[:-1]) if c[0]<=b)
 c=clips[i];p=clamp((b-c[0])/(clips[i+1][0]-c[0]));k=c[1]
 im=project(c,p,ix-int(c[0]*16))
 if k=='tower4':startrail(im,p)
 im=lights(im,i,k,b,p)
 if k=='wa19':flock(im,b)
 dust(im,k,b,p)
 if not noletter:words(im,b)
 y=(41*ix)%204;x=(91*ix)%306
 g=grain[y:y+H,x:x+W]
 cv.add(im,cv.merge([g]*3),dst=im,dtype=cv.CV_8U)
 a=(.17+.83*ease((b+.11)/1.62))*(1-ease((b-78)/1.89))
 if a<.999:im=cv.convertScaleAbs(im,alpha=a)
 return im
if __name__=='__main__':
 frames=[]
 for b in [0,2,5.5,10.2,13,18.7,21.4,23,24.75,29.4,33.15,39.5,46,50,54.05,58.5,61,65,67,69,71,72.1,75,78.5]:
  f=imageframe(int(b*16))
  frames.append((str(b),cv.resize(f,(540,243),interpolation=cv.INTER_AREA)))
 sheet(frames,'style',3,508,229)
