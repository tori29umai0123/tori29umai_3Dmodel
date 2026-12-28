"""検査ループ: 参照フレームと同じ角度で描き、シルエット・色クラス・線を比べる。
使い方: 20_check.py ラベル
"""
import numpy as np, cv2, sys, json
sys.path.insert(0,'scripts'); from raster import raster
from multiprocessing import Pool
from colors import RGB as _C
RGB=np.array(list(_C.values()),float)
CLS=np.array([0,1,2,3,2,5,5,5])   # 黒・爪・乳首は同じ「黒」扱い
def load():
    z=np.load('work/model.npz'); ps=sorted({k.split('|')[0] for k in z.files}); V=[];F=[];M=[];o=0
    for p in ps:
        v,f,m,n,l=[z[p+'|'+k] for k in 'VFMNL']; V.append(v);F.append(f+o);M.append(m);o+=len(v)
        if l>0: h,g=z[p+'|HV'],z[p+'|HF']; V.append(h);F.append(g+o);M.append(np.full(len(g),6,np.int32));o+=len(h)  # 裏返した外殻=輪郭線
    return np.concatenate(V),np.concatenate(F).astype(np.int32),np.concatenate(M).astype(np.int32)
def render(G,yaw,s=1,du=0):
    V,F,M=G; c,n=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    q=np.c_[(V[:,0]*c-V[:,2]*n+450.0137+du)*s,V[:,1]*s+.0171,V[:,0]*n+V[:,2]*c]
    return raster(q,F,M,900*s,1280*s,True)[1]
def refcls(n):
    r=cv2.imread(f'ref/rgba/{n:03d}.png',-1); c=r[...,2::-1].astype(float)
    k=((c[...,None,:]-RGB[:7])**2).sum(-1).argmin(-1); return r,np.where(r[...,3]>127,CLS[k],-1)
def yaw_of(f): return np.interp(f,YF,YD)
YF,YD=[1,79,145,216,289],[360,270,180,90,0]   # この動画は前回と逆回り
def iou(a,b): return (a&b).sum()/(a|b).sum()
G=None
def init(): 
    global G; G=load()
def fit(f):
    """角度と、動画側の回転中心の横揺れ(px)を同時に推定する"""
    k=refcls(f)[1]; m=k>=0; y0=yaw_of(f); best=(0,)
    for y in y0+np.arange(-10,10.1,2.5):
        c=render(G,y); c=np.where(c>=0,CLS[np.maximum(c,0)],-1)
        for u in range(-12,13,2):
            q=np.roll(c,u,1); g=q>=0; best=max(best,(iou(g,m)-.5*(g&m&(q!=k)&(q!=5)&(k!=5)).sum()/m.sum(),y,u))
    return f,round(float(best[1]),1),best[2]
def one(a):
    f,yaw,du=a; r,k=refcls(f); c=render(G,yaw,1,du); cc=np.where(c>=0,CLS[np.maximum(c,0)],-1); A,B=cc>=0,k>=0
    both=A&B; nb=both&(cc!=5)&(k!=5); col=(cc!=k)[nb].mean()
    ker=np.ones((7,7),np.uint8); la,lb=((cc==5)).astype(np.uint8),((k==5)).astype(np.uint8)
    line=((la&cv2.dilate(lb,ker)).sum()/la.sum()+(lb&cv2.dilate(la,ker)).sum()/lb.sum())/2
    im=np.full((1280,900,3),255,np.uint8); im[A]=RGB[c[A]]; ref=np.full_like(im,255); ref[B]=r[...,2::-1][B]
    df=np.full_like(im,255); df[both]=(205,205,205); df[both&(cc!=k)&(cc!=5)&(k!=5)]=(255,170,0); df[(lb>0)&both]=(90,90,90); df[(la>0)&both&(lb==0)]=(0,170,60)
    df[B&~A]=(230,0,0); df[A&~B]=(0,60,255)
    out=np.hstack([ref,im,df])[:,:,::-1].copy(); cv2.putText(out,f'f{f} yaw{yaw:.0f} du{du} IoU{iou(A,B):.3f} col{col:.3f} line{line:.2f}',(10,30),0,.9,(200,0,200),2)
    return f,yaw,iou(A,B),col,line,out
if __name__=='__main__':
    lab=sys.argv[1]; FR=[1+24*i for i in range(12)]
    with Pool(6,init) as p:
        try: yaws=json.load(open('work/yaw.json')); yaws={int(k):v for k,v in yaws.items()}
        except FileNotFoundError: yaws={}
        if '--fit' in sys.argv or not yaws:
            R=p.map(fit,FR[1:]); print('角度推定',R); yaws={1:[0,0],**{a:[b,c] for a,b,c in R}}; json.dump(yaws,open('work/yaw.json','w'))
        res=p.map(one,[(f,*yaws[f]) for f in FR])
    for r in res: print('f%03d yaw%6.1f IoU %.3f 色不一致 %.3f 線一致 %.2f'%r[:5])
    print('平均 IoU %.4f 色 %.4f 線 %.3f'%tuple(np.mean([r[2:5] for r in res],0)))
    ims=[r[5] for r in res]; import os; os.makedirs('check',exist_ok=True)
    for i in range(3): cv2.imwrite(f'check/{lab}_{i}.jpg',np.vstack([np.hstack([cv2.resize(x,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for x in ims[i*4+j*2:i*4+j*2+2]]) for j in range(2)]))
