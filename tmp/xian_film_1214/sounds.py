from get import *
tree=json.loads(Path('vsc.dat').read_text('utf8'))['tree']
Path('samples').mkdir(exist_ok=True)
def group(key,prefix,notes,noteformat):
 for n in notes.split(' '):
  p=prefix+'/'+noteformat.format(n)
  yield key+n,p
samples=dict([*group('vn','Strings/Violin Section/susVib','A3 C4 D5 E4 G4 D3 G2','VlnEns_susVib_{}_v1.wav'),
 *group('ce','Strings/Cello Section/susvib','D2 C1 E1 A2 C3 E3 B1','susvib_{}_v1_1.wav'),
 *group('fl','Woodwinds/Flute/susvib','E3 A3 C4 E4 A4 C5','LDFlute_susvib_{}_v1_1.wav'),
 *group('hp','Strings/Harp','D2 A2 C3 E3 G3 B3 D4 F4 A4 C5 E5 G5','KSHarp_{}_mf.wav'),
 *group('bd','VSCO 1 Percussion/drums','f_1 f_2 ff_1 fff_1','bdrum_{}.wav'),
 *group('pr','VSCO 1 Percussion/varWood','shake1 shake2 claves_mp claves_pp1','{}.wav'),
 *group('cy','VSCO 1 Percussion/varMetal','crash_hit_mp_loose crash_hit_pp_loose','{}.wav')])
files={p['path']:p['size'] for p in tree if p['type']=='blob'}
def fetch(k):
 p=samples[k]
 if p not in files: print('missing',p);return
 fn='samples/'+k+'.wav'
 for base in ['https://cdn.jsdelivr.net/gh/sgossner/VSCO-2-CE@master/','https://raw.githubusercontent.com/sgossner/VSCO-2-CE/master/']:
  if retrieve(base+urllib.parse.quote(p),fn,n=1): break
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(5) as ex: list(ex.map(fetch,samples))
