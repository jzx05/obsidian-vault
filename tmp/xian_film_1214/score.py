from pathlib import Path
import numpy as np,math,sys,warnings
from scipy import signal as sg,io
from scipy.io import wavfile as wav
from functools import lru_cache
warnings.filterwarnings('ignore')
sr=44100;beat=2/3;length=80*beat; L=round(length*sr)
t=np.arange(L)/sr
mix=np.zeros((L,2));send=mix.copy()
rng=np.random.default_rng(84233)
def ramp(v): return np.clip(v,0.,1.)**2*(3-2*np.clip(v,0.,1.))
def freq(n):return 440*2**((n-69)/12)
def vec(d):return np.arange(round(d*sr))/sr
def filt(a,hz,kind='lowpass',o=2):
 return sg.sosfilt(sg.butter(o,hz,fs=sr,btype=kind,output='sos'),a,axis=0)
def norm(a,method='peak'):return a/((abs(a).max() if method=='peak' else np.sqrt(np.mean(a**2)))+1e-10)
def place(pos,v,gain,pan=0,wet=.2):
 i=round(pos*sr); j=min(L,i+len(v))
 if i<0: v=v[-i:];i=0
 if j<=i:return
 v=v[:j-i]
 if v.ndim==1:v=np.column_stack((v,v))
 v=v*np.array([np.sqrt(1-pan),np.sqrt(1+pan)])*gain
 mix[i:j]+=v;send[i:j]+=v*wet
@lru_cache(None)
def load(name):
 sr0,s=wav.read('samples/'+name+'.wav')
 s=s.astype(float)
 if s.ndim==1:s=np.column_stack((s,s))
 if sr0!=sr:s=sg.resample_poly(s,sr,sr0,axis=0)
 a=norm(s-s.mean(axis=0)); onset=max(np.argmax(np.max(abs(a),axis=1)>.055)-400,0)
 a=a[onset:];a[:160]*=ramp(np.arange(160)/160)[:,None]
 return a
def pitch(v,ratio,lim):
 n=min(int(len(v)/ratio)-2,round(lim*sr))
 idx=np.arange(n)*ratio
 a=idx.astype(int);b=(idx-a)[:,None]
 return v[a]*(1-b)+v[a+1]*b
def drum(b,key,vol,pan=0,rate=1,d=3,wet=.4,reverse=False):
 a=pitch(load(key),rate,d)
 if reverse:a=a[::-1].copy()
 x=vec(len(a)/sr)
 a*= (ramp(x/.004)*ramp((x[-1]-x)/min(.3,d/4)))[:,None]
 place(b*beat,a,vol,pan,wet)
bank={'ce':dict(C1=36,E1=40,B1=47,D2=50,A2=57,C3=60,E3=64),
'vn':dict(G2=55,D3=62,A3=69,C4=72,E4=76,G4=79,D5=86),
'fl':dict(E3=64,A3=69,C4=72,E4=76,A4=81,C5=84),
'hp':dict(D2=38,A2=45,C3=48,E3=52,G3=55,B3=59,D4=62,F4=65,A4=69,C5=72,E5=76,G5=79)}
@lru_cache(128)
def sample(key,n):
 ch=bank[key]; sname=min(ch,key=lambda k:abs(ch[k]-n))
 a=pitch(load(key+sname),2**((n-ch[sname])/12),5.0)
 if key!='hp':a=a/np.max([np.sqrt(np.mean(a[int(.18*sr):int(1*sr)]**2))*4.8,.12])
 return a
def note(b,key,n,d,v,pan=0,wet=.36,att=None,rel=None):
 if not att:att={'ce':.24,'vn':.33,'fl':.068,'hp':.002}[key]
 if not rel:rel={'ce':.46,'vn':.52,'fl':.17,'hp':.25}[key]
 dur=d*beat
 a=sample(key,n)[:round((dur+rel)*sr)]
 x=vec(len(a)/sr)
 env=ramp(x/min(att,dur*.45))*ramp((x[-1]-x)/rel)
 if key in ('ce','vn'):env*=.68+.32*np.sin(x/max(.8,dur)*np.pi*.82)
 if key=='hp':env*=np.exp(-x*.42)
 place(b*beat,a*env[:,None],v,pan,wet)
def bell(b,n,vol):
 x=vec(8); s=np.zeros_like(x); f=freq(n)
 for r,a,decay in [(0.5,.19,3.1),(1,.83,3.45),(1.004,.27,2.65),(1.203,.14,2.3),(1.52,.24,1.75),(2.006,.52,2.2),(2.011,.23,2.2),(2.708,.26,1.8),(3.03,.15,1.25),(3.96,.14,1.1),(4.2,.16,.78),(5.36,.07,.43),(6.74,.1,.28)]:
  s+=a*np.sin(2*np.pi*r*f*x)*np.exp(-x/decay)
 s+=filt(rng.normal(size=len(x)),2300)*np.exp(-x*38)*.42
 place(b*beat,norm(s*ramp(x/.009)*ramp((8-x)/1.5)),vol,0,.85)
def zh(b,n,v,pan=-.17,bend=0):
 x=vec(2.8); f=freq(n)
 ph=2*np.pi*np.cumsum(f/sr*2**((bend*ramp((x-.095)/.16)+.105*np.exp(-x/.03)+.055*np.sin(34*x)*ramp((x-.32)/.27))/12))
 a=0
 for z in range(1,16):
  a+=np.sin(.226*z*np.pi)*z**(-.93)*np.sin(ph*z*(1+.000065*z*z))*np.exp(-x*(1.6+.39*z))
 a+=rng.normal(size=len(x))*.036*np.exp(-x*60)
 a=norm(a*ramp(x/.0025)*ramp((2.8-x)/.38))
 place(b*beat,a,v,pan,.46)
 note(b,'hp',n,2.8,v*.7,pan,.48)
def sweep(b,beats,level,lo,hi,pan=0):
 x=vec(beats*beat);p=x/x[-1]
 a=filt(rng.normal(size=len(x)),(lo,hi),'bandpass')
 place((b-beats*.8)*beat,norm(a)*np.sin(np.pi*p**2)**2*level,pan,.48)
def bass(b,n,d,v):
 x=vec(d*beat+.5);a=np.sin(2*np.pi*x*freq(n))
 a+=np.sin(2*np.pi*x*freq(n)*2.002)*.33
 place(b*beat,a*ramp(x/.2)*ramp((x[-1]-x)/.6),v,0,.14)
def boom(b,gain):
 x=vec(1.8)
 a=np.sin(2*np.pi*(48*x+3.2*(1-np.exp(-22*x))))*np.exp(-x*3.9)
 place(b*beat,a*ramp(x/.007)*ramp((1.8-x)/.3),gain,0,.15)
def hit(b,vol,pit=1.):
 drum(b,'bdf_1' if rng.uniform()<.5 else 'bdf_2',vol*.82,.018,pit,1.8)
 boom(b,vol*.6)
 x=vec(.42)
 a=filt(rng.normal(size=len(x)),(155,1550),'bandpass')*np.exp(-x*28)
 place(b*beat,norm(a)*ramp(x/.003),vol*.35,-.12,.3)
