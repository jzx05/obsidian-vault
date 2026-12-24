from fx import *
from pathlib import Path
import subprocess, imageio_ffmpeg, time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
ff=imageio_ffmpeg.get_ffmpeg_exe()
dest=Path('../../西安城市宣传片').resolve()
movie=dest/'长安一日·西安城市宣传片.mp4'
cover=dest/'长安一日·封面.jpg'
credit='CC BY-SA 4.0 · https://creativecommons.org/licenses/by-sa/4.0/ · 影像署名及链接见随片《长安一日·影像与音乐署名》'
artists='P. K. Koo, Ideophagous, Liuxingy, Gary Lee Todd, Nomad Journal, Alexey Komarov, Alex Kwok, A Chinese ID, Charlie fong, Kivinchoa, Ghrkya, xiquinhosilva'
cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s:v',f'{W}x{H}','-r','24','-i','pipe:0','-i','score.wav','-map','0:v:0','-map','1:a:0','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709','-c:v','libx264','-crf','16','-preset','fast','-g','48','-threads:v','7','-c:a','aac','-af','volume=-2.8dB','-b:a','256k','-ar','48000','-movflags','+faststart','-metadata','title=长安一日 · 西安 | A Day in Chang’an','-metadata','artist='+artists,'-metadata','copyright='+credit,'-metadata','comment=陕西西安。从秦岭晨霭到钟楼灯火。实拍视频与摄影作品经选段、剪辑、调色、动态合成，详情及原作链接见同名署名页。','-metadata','genre=Travel','-metadata','date=2026',str(movie)]
if __name__=='__main__':
 start=time.time()
 cv.setNumThreads(2)
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 with ThreadPoolExecutor(max_workers=3) as pool:
  queue=deque()
  for i in range(1280+7):
   if i<1280:queue.append(pool.submit(imageframe,i))
   if i<7:continue
   idx=i-7
   frame=queue.popleft().result()
   if idx==87:cv.imencode('.jpg',frame,[cv.IMWRITE_JPEG_QUALITY,97])[1].tofile(str(cover))
   proc.stdin.write(frame.data)
   if idx%128==0:print(idx,round(time.time()-start,1),flush=True)
 proc.stdin.close()
 print(proc.wait(),round(time.time()-start,1),movie.stat().st_size,flush=True)
