from get import *
d=json.loads(Path('deriv.txt').read_text('utf8'))['pages']
def trans(k):
 a,b=k.split(':'); p=getref(a)
 r=next(x for x in d.values() if x['title']=='File:'+p['title'])['videoinfo'][0]['derivatives']
 u=next(x for x in r if x['width']==int(b))['src']
 retrieve(u,a+'_'+b+'.webm')
if __name__=='__main__':
 for name in sys.argv[1:]:
  trans(name)
  time.sleep(.7)
