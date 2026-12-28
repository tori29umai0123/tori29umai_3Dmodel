"""検査用の平行投影ラスタライザ。zが大きいほど手前。"""
import numpy as np, numba as nb
@nb.njit(cache=True)
def raster(P,F,M,W,H,cull):
    Z=np.full((H,W),-1e9,np.float32); C=np.full((H,W),-1,np.int32)
    for t in range(len(F)):
        a,b,c=P[F[t,0]],P[F[t,1]],P[F[t,2]]
        ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(ar)<1e-9 or (cull and ar>0): continue
        x0=max(int(np.ceil(min(a[0],b[0],c[0]))),0);x1=min(int(max(a[0],b[0],c[0])),W-1)
        y0=max(int(np.ceil(min(a[1],b[1],c[1]))),0);y1=min(int(max(a[1],b[1],c[1])),H-1)
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x))/ar; v=((c[0]-x)*(a[1]-y)-(c[1]-y)*(a[0]-x))/ar; w=1-u-v
                if u<-1e-5 or v<-1e-5 or w<-1e-5: continue
                z=u*a[2]+v*b[2]+w*c[2]
                if z>Z[y,x]: Z[y,x]=z;C[y,x]=M[t]
    return Z,C
