from search import *
import os,hashlib
def read(k):
 if k=='orig':
  ps=json.load(open('wm2.html',encoding='utf8'))['query']['pages']
  return [dict(p['imageinfo'][0],title=p['title'][5:]) for p in sorted(ps.values(),key=lambda p:p['index'])]
 return json.loads(Path(k+'.json').read_text('utf8'))
def retrieve(url,fn,cap=0,n=2):
 if Path(fn).exists():return True
 for i in range(n):
  try:
   hdr=dict(agent)
   if cap: hdr['Range']='bytes=0-'+str(cap-1)
   with requests.get(url.split('?')[0],headers=hdr,timeout=(6,20),stream=True) as r:
    if r.status_code in (404,400,429,403):
     print(fn,r.status_code,flush=True);return False
    r.raise_for_status()
    with open(fn+'.part','wb') as out:
     for b in r.iter_content(131072):
      out.write(b)
      if cap and out.tell()>=cap:break
    os.replace(fn+'.part',fn)
    print(fn,Path(fn).stat().st_size,flush=True);return True
  except Exception as e:
   if i==n-1:print(fn,str(e)[:78],flush=True)
 return False
def getref(k):
 a,b=re.fullmatch('([a-z]+)([0-9]+)',k).groups();return read(a)[int(b)]
def dl(k):
 cap=0
 if ':' in k:
  k,c=k.split(':');cap=int(c)*1024**2
 r=getref(k)
 return retrieve(r['url'],k+'.'+r['url'].split('?')[0].split('.')[-1].lower(),cap=cap)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(dl,sys.argv[1:]))
