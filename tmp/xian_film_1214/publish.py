from get import getref
from pathlib import Path
from html import escape as esc
import os
dest=Path('../../西安城市宣传片').resolve()
movie=next(dest.glob('*.mp4'));cover=next(dest.glob('*.jpg'))
keys=[('qm1','秦岭群山与封面'),('wa19','城楼晨色'),('mp1','城墙西北角航拍'),('ta39','秦俑侧影'),('ta34','俑阵'),('v14','俑坑、回坊食肆与夜市'),('tw4','一号坑全景'),('pa0','大雁塔砖檐'),('pa1','大雁塔'),('sun0','钟楼日落'),('gd0','大唐芙蓉园'),('mp2','城墙东北角暮色'),('le1','城墙龙灯'),('zh1','永宁门灯会'),('tower4','钟楼与车流')]
def link(s,t):return '<a href="'+esc(s,quote=True)+'" rel="noopener noreferrer" target="_blank">'+esc(t)+'</a>'
rows=[]
for key,title in keys:
 p=getref(key)
 license=p.get('LicenseShortName','')
 u=p.get('LicenseUrl','')
 credit=link(u.replace('http:','https:'),license) if u else '公有领域'
 rows.append('<li><span>'+title+'</span><div>'+esc(p['Artist'])+'<br><small>'+link(p['descriptionurl'],p['title'])+'</small></div><div>'+credit+'</div></li>')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>长安一日 · 影像与音乐署名</title>
<style>
*{box-sizing:border-box}body{background:#101b1c;color:#f9f1dd;font-family:"Songti SC","STSong",SimSun,serif;margin:0 auto;max-width:1320px;padding:4vw 5vw 7vw}header,li,footer{display:flex;align-items:center;justify-content:space-between}header{margin:0 0 24px}h1{font-weight:400;font-size:clamp(26px,3.2vw,44px);margin:0;letter-spacing:.18em}header span,footer span{letter-spacing:.2em;color:#d9ba89;font-size:12px}video{width:100%;background:#0a0f0e;border:0;display:block;aspect-ratio:20/9}h2{margin:46px 0 19px;font-size:23px;font-weight:normal;letter-spacing:.12em}p{max-width:870px;line-height:1.95;margin:5px 0;font-size:16px;color:#ceccc1}ul{padding:0;margin-top:24px}li{border-bottom:1px solid #354344;padding:17px 0;display:grid;grid-template-columns:24% 56% 20%;gap:0;line-height:1.4}li div{font-size:16px;overflow-wrap:anywhere;padding-right:14px}li div:last-child{text-align:right;font-size:14px;padding:0}a{color:#e3c692;text-underline-offset:4px;text-decoration-thickness:1px;text-decoration-color:#635b4d}small a{color:#a6b7b3;text-decoration:none;font-family:Georgia,serif;font-size:13px}a:hover{color:#fff}footer{margin-top:44px;padding-top:26px;border-top:1px solid #465251}footer a{margin-left:20px}@media(max-width:600px){body{padding:29px 5vw}header span,footer span{font-size:10px;letter-spacing:.06em}li{grid-template-columns:1fr 1fr;gap:10px}li div:nth-child(2){grid-row:2;grid-column:1 / -1;font-size:15px}li div:last-child{grid-row:1;grid-column:2}p{font-size:15px}h2{margin-top:32px}}
</style>
<header><h1>长安一日</h1><span>西安　·　陕西　 /　 00′53″</span></header>
<video controls playsinline preload="metadata" poster="'''+cover.name+'''" src="'''+movie.name+'''"></video>
<h2>影像与音乐署名</h2>
<p>从卯时的城楼到戌时的灯会，六枚时辰印串起西安的一天。片中影像摄于不同日期，经选段、重新构图、调色及分层动画处理。飞鸟、光影与水面波纹为后期合成。封面取自秦岭开场。</p>
<p>音乐为本片原创编曲，含合成钟声、拨弦及环境音。弦乐、长笛、竖琴及打击乐使用 '''+link('https://github.com/sgossner/VSCO-2-CE','Versilian Studios · VSCO 2 Community Edition')+''' 的 CC0 采样。片名字形取自 '''+link('https://fonts.google.com/specimen/Zhi+Mang+Xing','钟齐志莽行书')+'''。</p>
<h2>原始作品</h2><p>各作品名链接至维基共享资源原始页面，含完整作者信息与许可记录。</p>
<ul>'''+''.join(rows)+'''</ul>
<h2>分享本片</h2>
<p>本片及封面的改编部分按 '''+link('https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans','知识共享署名－相同方式共享 4.0 国际许可协议')+'''（CC BY-SA 4.0）分享。原始作品分别适用上表所列许可。转载时请保留本页署名与许可信息，另行剪辑时请注明改动并依相同协议分享。</p>
<footer><span>长安一日　 /　 XI’AN</span><div><a href="'''+movie.name+'''" download>保存影片</a><a href="'''+cover.name+'''" download>保存封面</a></div></footer></html>'''
pagepath=dest/'长安一日·影像与音乐署名.html'
pagepath.write_text(page,'utf8')
print(pagepath, len(rows),len(page))
