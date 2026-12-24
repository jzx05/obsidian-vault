from get import *
from contact import *
Path('th').mkdir(exist_ok=True)
def thumb(what):
 k,w=what; r=getref(k);u=r['thumburl'].split('?')[0]
 u=re.sub(r'/[0-9]+px-',f'/{w}px-',u)
 fn='th/'+k+'_'+str(w)+'.jpg'
 if not Path(fn).exists():
  time.sleep(.38)
  retrieve(u,fn,n=1)
def show(name,keys):
 frames=[]
 for k in keys:
  paths=sorted(Path('th').glob(k+'_*.jpg'))
  if not paths: continue
  im=cv.imread(str(paths[0]))
  if im is not None:frames.append((k,im))
 if frames:sheet(frames,name,5,242,135)
def parse(s):
 ks=[]
 for a in s.split(','):
  f,i=re.fullmatch(r'([a-z]+)(.*)',a).groups()
  if not i:ks.extend(f+str(n) for n,x in enumerate(read(f)) if x['width']>=1500 and x['width']>x['height']*1.1)
  elif '-' in i:
   b,e=i.split('-');ks.extend(f+str(n) for n in range(int(b),int(e)+1))
  else:ks.append(a)
 return ks
if __name__=='__main__':
 name=sys.argv[1]; keys=parse(sys.argv[2]); width=int(sys.argv[3]) if len(sys.argv)>3 else 250
 if width:
  with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(thumb,[(k,width) for k in keys]))
 show(name,keys)
