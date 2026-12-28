"""蹴爪(けづめ)の形。元の造形・ゲーム用・軽量版で共通に使う(numpyだけで動く)。
ニワトリの蹴爪は指ではなく、すねの骨から出た突起に角質がかぶったもの。すねの真ん中と下3分の1の境目あたりで、
内側の斜め後ろ(約45度)へ、すねからほぼ直角に突き出す。このモデルでは足環の3段目(金の帯)の高さに当たる。先は少しだけ上へ反らせる。
座標は造形の寸法表と同じ(x, 上からの高さy, 前z)。右足(xが負)の分を返すので、左足は鏡に写す"""
import numpy as np
Y=1095.5; CEN=(-97.5,-27.); RAD=(24.,31.)                      # 付く高さと、そこでの足環の中心・半径(横, 前後)
OUT=(.68,-.73); LEN=50.; LIFT=11.                               # 突き出す向き(内側, 後ろ)、足環の表面からの長さ、先の反り
R0,EDGE=11.5,3.6                                                # 根元の半径と、根元を囲む黒い線の幅
def spur(n,lv):
    """n=一周の点の数 lv=爪の段の数。戻り値: 点, 三角形, 面ごとの色"""
    d=np.array([OUT[0],0,OUT[1]]); d/=np.linalg.norm(d); s=np.array([-d[2],0,d[0]]); up=np.array([0,-1.,0]); a=2*np.pi*np.arange(n)/n; c0=np.array([CEN[0],Y,CEN[1]])
    f=lambda p:(np.abs((p[:,0]-CEN[0])/RAD[0])**2.1+np.abs((p[:,2]-CEN[1])/RAD[1])**2.1)-1
    def onband(r,off):
        """半径rの輪を、足環の表面からoffだけ外に沿わせる"""
        p=c0+np.outer(np.sin(a)*r,s)+np.outer(np.cos(a)*r,up); t=np.zeros(n); lo,hi=np.zeros(n),np.full(n,80.)
        for _ in range(40): t=(lo+hi)/2; k=f(p+t[:,None]*d)<0; lo=np.where(k,t,lo); hi=np.where(k,hi,t)
        return p+(t+off)[:,None]*d,t.max()+off
    q=R0+EDGE; rows=[onband(q,-7)[0],onband(q,-1)[0],onband(q,2.2)[0]]; b,_=onband(R0,2.8); rows.append(b); C=['claw','ink','ink']; m=(b-c0)@d; tip=m.mean()+LEN
    for i in range(1,lv):
        u=i/lv; w=(1-u)*m+u*tip; r=R0*(1-u)**.8*(1-.0*u)+.0; rows.append(c0+np.outer(w,d)+np.outer(np.sin(a)*r,s)+np.outer(np.cos(a)*r+LIFT*u*u,up)); C.append('claw')
    C.append('claw'); V=np.r_[np.concatenate(rows),rows[0].mean(0)[None],(c0+tip*d+LIFT*up)[None]]; m=len(rows); j=np.arange(n); k=(j+1)%n; F=[];M=[]
    for i in range(m-1): F+=[np.c_[i*n+j,i*n+k,(i+1)*n+k],np.c_[i*n+j,(i+1)*n+k,(i+1)*n+j]]; M+=[C[i]]*(2*n)
    F+=[np.c_[k,j,np.full(n,m*n)],np.c_[(m-1)*n+j,(m-1)*n+k,np.full(n,m*n+1)]]; M+=['claw']*(2*n); F=np.concatenate(F)
    if np.einsum('ij,ij->i',V[F[:,0]],np.cross(V[F[:,1]],V[F[:,2]])).sum()<0: F=F[:,::-1]
    return V,F,np.array(M,object)
