from get import *
from contact import *
tail=Path('v15tail').read_bytes()
head=Path('v15head').read_bytes()[:917]
cues=tail[tail.find(bytes.fromhex('1c53bb6b')):]
cc=[]
for m in re.finditer(b'\xbb[\x8a-\x9f]\xb3([\x81-\x84])(.{1,4}?)\xb7.\xf7\x81\x01\xf1([\x81-\x86])(.{1,6}?)\xf0',cues,re.S):
 a,b,c,d=m.groups()
 if len(b)!=a[0]-128 or len(d)!=c[0]-128:continue
 cc.append((int.from_bytes(b,'big')/1000,int.from_bytes(d,'big')+48))
def fetch(t,n=850000):
 st,off=min(cc,key=lambda k:abs(t-k[0]))
 fn='eve'+str(t)+'.webm'
 if Path(fn).exists() and Path(fn).stat().st_size>=n:return fn
 resp=requests.get(getref('v15')['url'].split('?')[0],headers={**agent,'Range':f'bytes={off}-{off+n-1}'},timeout=24)
 if resp.status_code==206:
  print(t,st,len(resp.content),flush=True)
  Path(fn).write_bytes(head+resp.content)
  return fn
 else: print(resp.status_code,t,flush=True)
def getframe(t):
 try:
  fname=fetch(t)
  if not fname:return ''
  c=cv.VideoCapture(fname);ok,f=c.read()
  if ok:cv.imwrite(str(t)+'e.jpg',cv.resize(f,(640,360),interpolation=cv.INTER_AREA))
 except Exception as e: print(str(e)[:100],flush=True)
if __name__=='__main__':
 print(len(cc),cc[:3],cc[-3:])
 times=[int(x) for x in sys.argv[1:]]
 for t in times:
  getframe(t);time.sleep(.8)
 sheet([(str(t),cv.imread(str(t)+'e.jpg')) for t in times if Path(str(t)+'e.jpg').exists()],'evening',3,350,195)
