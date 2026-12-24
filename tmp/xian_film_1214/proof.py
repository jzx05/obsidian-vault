from letter import *
def preview(b):
 i=max(i for i,c in enumerate(clips[:-1]) if c[0]<=b)
 x=clips[i]
 f=int(16*(b-x[0]))
 im=project(x,(b-x[0])/(clips[i+1][0]-x[0]),f)
 if b>=72: im=cv.addWeighted(im,.23,np.full_like(im,(17,21,15)),.78,0)
 im=words(im,b)
 return im
if __name__=='__main__':
 s=[]
 for b in [5,10,18,29,32.25,45,54,65.5,70,75]:
  im=preview(b)
  s.append((str(b),im))
  if b in [5,45,75]:cv.imwrite('detail'+str(b)+'.jpg',im)
 sheet(s,'des',2,720,324)
