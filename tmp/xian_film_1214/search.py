import sys,requests,json,re,html,concurrent.futures,time,urllib.parse
from pathlib import Path
from random import random
agent={'User-Agent':'ShaanxiTravelFilm/1.0 (original montage, public media selection; Python requests)'}
API='https://commons.wikimedia.org/w/api.php'
def api(**opts):
 for n in range(5):
  try:
   r=requests.get(API,params=dict(format='json',action='query',**opts),headers=agent,timeout=18)
   data=r.json()
   if 'query' in data: return data['query']
  except Exception as e: pass
  time.sleep(1.3+n*1.3)
 return {}
def find(name,q,number=32):
 path=Path(name+'.json')
 if path.exists(): return json.loads(path.read_text('utf8'))
 x=api(generator='search',gsrsearch=q,gsrnamespace=6,gsrlimit=number,prop='imageinfo',iiprop='url|size|extmetadata|mime',iiurlwidth=500,iiextmetadatafilter='LicenseShortName|LicenseUrl|Artist|Attribution|Credit|ImageDescription')
 if 'pages' not in x:
  print(name,'failed',flush=True)
  return []
 ans=[]
 for p in sorted(x['pages'].values(),key=lambda p:p.get('index',0)):
  if 'imageinfo' not in p: continue
  d=p['imageinfo'][0]; m=d.pop('extmetadata',{})
  for k,item in m.items(): d[k]=html.unescape(re.sub(r'<.*?>','',item['value'],flags=re.S)).strip()
  d['title']=p['title'][5:];ans.append(d)
 path.write_text(json.dumps(ans,ensure_ascii=False,indent=1),'utf8')
 print(name,len(ans),flush=True)
 return ans
if __name__=='__main__':
 qs=sys.argv[1:]
 with concurrent.futures.ThreadPoolExecutor(3) as ex: list(ex.map(lambda x:find(*x.split('=',1),44),qs))
