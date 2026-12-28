"""contact sheet of stick figures: python src/stick.py player t0 t1 n [out]"""
import sys, numpy as np
from draw import *
d = np.load('build/match.npz'); X, Bp = d['x'], d['b']; dt = float(d['dt'])
BON=[(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(0,3),(1,11),(2,12),(11,13),(12,14),(13,15),(14,16),(3,6),(4,7),(5,8),(7,9),(8,10),(10,17),(9,20),(17,18),(18,19),(17,19)]
COL=[(200,200,200)]*7+[(90,160,255),(255,120,90)]*3+[(255,255,255)]+[(90,160,255),(255,120,90)]*2+[(255,120,90),(90,160,255),(255,255,90),(255,255,90),(255,255,90)]
pl=int(sys.argv[1]); t0,t1=float(sys.argv[2]),float(sys.argv[3]); n=int(sys.argv[4]); out=sys.argv[5]; side=sys.argv[6] if len(sys.argv)>6 else 's'
cols=6; rows=(n+cols-1)//cols; W,H=270,270
sheet=np.zeros((rows*H,cols*W,3),np.uint8)
for i in range(n):
    k=int((t0+(t1-t0)*i/max(n-1,1))/dt); k=min(k,len(X)-1)
    x=X[k,pl]; c=x[0]*[1,0,1]+[0,1.1,0]
    sg = -1 if pl==0 else 1
    eye = c+np.array([-4.2*sg*-1,.5,-1.2*sg*-1]) if side=='s' else c+np.array([.8,.6,-4.2*sg*(1 if side=='f' else -1)])
    cam=Cam(eye,c,40,W,H); cv=Canvas(W,H)
    g=np.arange(-3,3.01,.5); o=np.round(c*2)/2*[1,0,1]
    cv.lines(cam,[o+[a,0,-3] for a in g],[o+[a,0,3] for a in g],(40,60,90)); cv.lines(cam,[o+[-3,0,a] for a in g],[o+[3,0,a] for a in g],(40,60,90))
    cv.lines(cam,x[[a for a,b in BON]],x[[b for a,b in BON]],COL,1)
    p,z=cam.proj(x[6:7]); cv.points(p,(255,220,180),7)
    p,z=cam.proj(Bp[k:k+1,:3]); 
    if z[0]>0: cv.points(p,(220,255,60),2)
    r,cc=divmod(i,cols); sheet[r*H:(r+1)*H,cc*W:(cc+1)*W]=cv.out(); sheet[r*H]=90; sheet[:,cc*W]=90
png(out,sheet)
