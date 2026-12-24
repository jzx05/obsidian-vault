from picture import *
gold=(242,210,155)
milk=(255,247,224)
seal=(168,39,25)
night=(10,23,29)
fontpath='C:/Windows/Fonts/'
@lru_cache(96)
def font(n,size):return ImageFont.truetype({'zh':'zy.ttf','ma':'masz.ttf','cn':fontpath+'STSONG.TTF','song':fontpath+'simsun.ttc','latin':fontpath+'GARA.TTF','stamp':fontpath+'SIMLI.TTF','it':fontpath+'GARAIT.TTF'}[n],size)
def track(d,word,xy,size,gap,face='latin',color=milk,center=True,stroke=0):
 f=font(face,size)
 w=sum([d.textlength(a,font=f) for a in word])+gap*(len(word)-1)
 x=xy[0]-w*.5*center
 for ch0 in word:
  d.text((x,xy[1]),ch0,anchor='lm',fill=color,font=f,stroke_width=stroke,stroke_fill=color)
  x+=d.textlength(ch0,font=f)+gap
def seal_img(txt,width):
 s=4;w=s*width;h=round(w*1.87)
 im=Image.new('RGBA',(w,h));d=ImageDraw.Draw(im)
 rr=random.Random(181)
 d.rounded_rectangle((4,3,w-4,h-5),radius=round(w*.08),fill=(178,46,30,255))
 d.rounded_rectangle((12,11,w-11,h-14),radius=10,outline=(249,218,169,240),width=max(3,w//52))
 for k,ch0 in enumerate(txt):
  f=font('stamp',round(w*.82))
  d.text((w*.5,h*(.27+k*.44)),ch0,font=f,anchor='mm',fill=(255,228,192),stroke_width=max(1,w//140))
 n=np.asarray(im).copy()
 y,x=np.mgrid[:h,:w].astype('float32');rg=np.random.default_rng(42)
 mx=cv.resize(np.float32(rg.normal(0,1.8,(h//5,w//5))),(w,h))
 my=cv.resize(np.float32(rg.normal(0,1.8,(h//5,w//5))),(w,h))
 n=cv.remap(n,x+mx,y+my,1)
 n[rg.random((h,w))<.033,3]=17
 return Image.fromarray(n).resize((width,round(h/s)),Image.Resampling.LANCZOS)
def badge(clock,name,en,dark):
 s=3;w,h=534,107
 a=Image.new('RGBA',(w*s,h*s));d=ImageDraw.Draw(a)
 fg=night if dark else milk; fg2=(55,52,44) if dark else gold
 track(d,name,(68*s,35*s),46*s,7*s,'cn',fg,False,stroke=2)
 track(d,en,(70*s,82*s),19*s,3.3*s,'latin',fg2,False,stroke=1)
 im=a.resize((w,h),Image.Resampling.LANCZOS)
 im.alpha_composite(seal_img(clock,45),(3,11))
 return np.array(im)[:,:,[2,1,0,3]].copy()
@lru_cache(24)
def label(cl,name,en,dark):
 im=badge(cl,name,en,dark)
 a=im[:,:,3].astype('float32')/255.;h,w=a.shape
 shadow=np.zeros((h+80,w+80),np.float32)
 shadow[40:h+40,40:w+40]=a
 shadow=cv.GaussianBlur(shadow,(0,0),5)
 return im,shadow
def paste(im,layer,x,y,alpha):
 if np.max(alpha)<.002:return
 hh,ww=layer.shape[:2]
 m=alpha if isinstance(alpha,np.ndarray) else float(alpha)
 if layer.shape[2]==4:m=m*(layer[:,:,3].astype(np.float32)/255.)
 if isinstance(m,np.ndarray) and m.ndim==2:m=m[:,:,None]
 a=im[y:y+hh,x:x+ww]
 a[:]=np.uint8(np.clip(a+(layer[:,:,:3].astype('float32')-a)*m,0,255))
def drop(im,alpha,x,y,color=(5,9,7)):
 h,w=alpha.shape;a=im[y:y+h,x:x+w];a[:]=np.clip(a+(np.float32(color)-a)*alpha[:,:,None],0,255).astype(np.uint8)
@lru_cache(16)
def glyph(ch0,size,angle,style='zh'):
 s=2;sz=round(size*1.8)
 im=Image.new('L',(sz*s,sz*s))
 d=ImageDraw.Draw(im)
 f=font(style,size*s)
 d.text((sz*s/2,sz*s/2),ch0,anchor='mm',font=f,fill=255,stroke_width=0)
 im=im.rotate(angle,resample=Image.Resampling.BICUBIC)
 im=im.crop(im.getbbox())
 a=np.array(im);h,w=a.shape
 y,x=np.mgrid[:h,:w].astype('float32')
 rg=np.random.default_rng(22+ord(ch0))
 mm=cv.resize(np.float32(rg.normal(0,1.1,(max(1,h//5),max(1,w//5)))),(w,h))
 a=cv.remap(a,x+mm,y+mm*.3,cv.INTER_LINEAR)
 a=cv.resize(a,(w//2,h//2),interpolation=cv.INTER_AREA).astype('float32')/255
 h,w=a.shape
 grain=rg.normal(0,1,(h,w));tex=cv.resize(rg.normal(0,1,(h,1+w//22)),(w,h))
 col=np.uint8(np.clip(np.float32([218,242,255])+grain[:,:,None]*5.8+tex[:,:,None]*4.3,0,255))
 alpha=np.clip(a*(1-.15*np.maximum(tex-1.3,0)),0,1)
 ti=cv.resize(rg.normal(0,.034,(14,12)),(w,h))
 u,v=axes(w,h);route=np.float32((u*.64+v*.36+ti)*.87+.065)
 return col,alpha,route
def ink(im,l,t,x,y,alpha):
 for char,sz,cx,cy,ang,delay in l:
  tile,ma,rr=glyph(char,sz,ang);h,w=ma.shape
  a=clamp((t-delay)*1.8)
  if a==0:continue
  tr=ss((a-rr+.08)/.147) if a<1 else 1
  xx=int(x+cx-w/2);yy=int(y+cy-h/2)
  paste(im,tile,xx,yy,alpha*ma*tr)
@lru_cache(10)
def more(what):
 if what=='head':
  im=Image.new('RGBA',(1120,156));d=ImageDraw.Draw(im)
  track(d,"A  DAY  IN  CHANG’AN",(560,66),29,9,'latin',milk)
  track(d,"陕 西    西 安",(560,122),23,5,'cn',gold)
 elif what=='intro':
  im=Image.new('RGBA',(790,140));d=ImageDraw.Draw(im)
  track(d,"明日，城门见。",(405,29),41,8,'cn',milk)
  track(d,"XI’AN    /    SHAANXI    /    CHINA",(395,102),22,5,'latin',gold)
 elif what=='mark':im=seal_img('西安',53)
 elif what=='shaanxi':im=seal_img('陕西',45)
 return np.asarray(im)[:,:,[2,1,0,3]].copy()
first=[('长',282,-328,3,4,.0),('安',304,-91,-5,-4,.34),('一',268,139,0,0,.74),('日',274,331,0,4,.995)]
last=[('西',326,-125,8,2,0),('安',363,123,-2,-5,.29)]
labels=[(8.08,12,'卯时','西安城墙','XI’AN CITY WALL',115,653,False),(16.12,20,'辰时','兵马俑','TERRACOTTA ARMY',1242,639,False),(28.05,33.35,'午时','回坊','MUSLIM QUARTER',115,654,False),(43.06,47.92,'申时','大雁塔','GIANT WILD GOOSE PAGODA',1226,345,True),(52.05,55.97,'酉时','大唐芙蓉园','TANG PARADISE',115,656,False),(64.04,67.92,'戌时','永宁门灯会','LANTERN FESTIVAL',115,650,False)]
def words(im,b):
 if 0<=b<8:
  a=1-ease((b-6.88)/1.0);t=b*.667-.43
  ink(im,first,t,W//2-12,368,a)
  paste(im,more('mark'),1404,359,a*ease((t-1.3)*3))
  paste(im,more('head'),400,480,a*ease((t-1.1)*1.78))
 if b>=72:
  t=(b-72)*.6667
  a=ease(t/.58)
  ink(im,last,t-.12,W//2-11,338,a)
  paste(im,more('shaanxi'),1237,358,a*ease((t-.92)*3))
  paste(im,more('intro'),565,535,a*ease((t-.81)*1.49))
 for start,end,clock,name,en,x,y,dark in labels:
  if start<=b<end:
   at=ease((b-start)/.76);a=at*(1-ease((b-end+.6)/.57))
   yy=y+int(14*(1-at))
   iml,shadow=label(clock,name,en,dark)
   if not dark:
    drop(im,shadow*.91*a,x-40,yy-37)
   paste(im,iml,x,yy,a)
 return im
