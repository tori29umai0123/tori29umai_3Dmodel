"""ゲーム用の軽量△メッシュを作る。
・胴/腕/脚/頭は、軸に沿った輪(ループ)状に張り直す ・細かい形のパーツは△削減
・筋肉の線は細い帯状の面、塗り分けは面の境目で作る(テクスチャなし、色はマテリアルだけ) ・まばたきと口の開閉の変形量も作る
"""
import os; os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')   # 空きメモリが細切れのとき、大きなページの確保待ちで極端に遅くなるのを防ぐ
import sys,importlib,numpy as np,cv2,time,numba as nb
sys.path.insert(0,'scripts'); M=importlib.import_module('10_model')
import fast_simplification as fs, xatlas
from scipy.spatial import cKDTree
import retopo as RT, muscles as MU
MU.install(M)                                                    # 胴・腕・脚を解剖学的な筋肉に差し替える
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import PchipInterpolator as P
T0=time.time(); L=M.LINE; TEX=4096; SW=.03
log=lambda *a:print('%5.1fs'%(time.time()-T0),*a,flush=True)

# ---------- 1. 細かい元モデル(焼き込み元) ----------
eyes=[]; disc0=M.disc
def disc(sf,u,y,a,b,mat,lift):
    if y==174: eyes.append((sf,u,a,b,mat))          # 目は別メッシュにするので焼き込みから除く
    else: disc0(sf,u,y,a,b,mat,lift)
LN=[]; stroke0=M.stroke
def width(n,w,taper):
    u=np.linspace(0,1,n); h=np.full(n,w/2.)
    if len(taper)==3: k=taper[2]; return h*np.maximum(np.minimum(np.where(u<k,u/k,(1-u)/(1-k))*1.15,1)**.85,.05)   # 筆のような線: kの位置が一番太く、両端へ抜ける
    h*=np.clip(u/.4,.12,1)**.7 if taper[0] else 1; h*=np.clip((1-u)/.4,.12,1)**.7 if taper[1] else 1; return h
def stroke(sf,pts,w=8,taper=(1,1),lift=1.6,sym=False,name='skin'):   # 筋肉の線の中心を3Dで控えておく(辺をここに通す)
    from scipy.interpolate import CubicSpline,interp1d
    p=np.array(pts,float); t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; c=(CubicSpline(t,p) if len(p)>2 else interp1d(t,p,axis=0))(np.linspace(0,t[-1],max(8,int(t[-1]))))
    for m in ((0,1) if sym else (0,)): q=sf.at(720-c[:,0] if m else c[:,0],c[:,1],0); ok=np.isfinite(q).all(1); LN.append((q[ok],width(len(q),w,taper)[ok]))
    stroke0(sf,pts,w,taper,lift,sym,name)
M.stroke=stroke; M.disc=disc; M.build(); M.lines(); HI=dict(M.parts); INK=list(M.ink)
# ---------- 2. 帯などの規則的なパーツは、周方向を粗くして作り直す ----------
M.paint=lambda *a:None; M.TH=np.linspace(0,2*np.pi,32,endpoint=False); M.SKROWS=9; M.parts.clear(); M.HULL.clear(); M.build(); GR=dict(M.parts)
log('元モデル',sum(len(p[1]) for p in HI.values()))

low={}   # 名前 -> dict(V,F,O=輪郭線用の頂点)
def put(n,V,F,O,C,OF=None):
    """C=面ごとの色の名前 O,OF=輪郭線用の殻(線の帯を含まない軽い方)"""
    if isinstance(C,str): C=np.full(len(F),C,object)
    if n=='torso':                                                  # 襟に隠れる所の胸の殻は内側へ沈める(襟のふちの下から、黒い突起になってのぞくのを防ぐ)
        x,y,z=np.abs(O[:,0]),O[:,1],O[:,2]; k=(x>98)&(x<142)&(y>325)&(y<374)&(z>-30)
        O=O-M.normals(O,M.orient(O,F if OF is None else OF))*(k*(L+1.))[:,None]
    low[n]=dict(V=V,F=M.orient(V,F),O=O,C=C,OF=M.orient(O,F if OF is None else OF))
def put2(n,V,F,O,C,OF=None):
    s=np.array([-1,1,1]); OF=F if OF is None else OF; put(n+'_R',V,F,O,C,OF); put(n+'_L',V*s,F[:,::-1],O*s,C,OF[:,::-1])
def rays(f,C,D,inset,R=230):
    """中心Cから向きDに進み、最初に表面へ出る位置を求める"""
    r=np.linspace(0,R,231); X=C[...,None,:]+D[...,None,:]*r[:,None]; v=f((X[...,0],X[...,1],X[...,2]))+inset
    o=v>0; k=np.where(o.any(-1),o.argmax(-1),0); bad=(k==0).sum(); a=r[np.maximum(k-1,0)]; b=r[k]
    for _ in range(14):
        m=(a+b)/2; X=C+D*m[...,None]; s=f((X[...,0],X[...,1],X[...,2]))+inset>0; b=np.where(s,m,b); a=np.where(s,a,m)
    return C+D*a[...,None],bad
def rings(f,cen,e1,e2,th,inset=L,cap0=False,cap1=False,dome=False):
    n=len(th); m=len(cen); D=np.cos(th)[None,:,None]*e1[:,None]+np.sin(th)[None,:,None]*e2[:,None]; C=np.repeat(cen[:,None],n,1)
    if dome:                                                        # 端を半球状の輪で閉じる(肩)
        ax=np.cross(e1[0],e2[0]); ax=ax*np.sign(ax@(cen[0]-cen[1])); el=np.radians([80,60,40,20])[:,None,None]
        D=np.r_[D[:1]*np.cos(el)+ax*np.sin(el),D]; C=np.r_[np.repeat(C[:1],4,0),C]; m+=4
    A,b0=rays(f,C,D,inset); B,b1=rays(f,C,D,0.); i,j=np.meshgrid(np.arange(m-1),np.arange(n),indexing='ij'); i=i.ravel();j=j.ravel();k=(j+1)%n
    q=[i*n+j,i*n+k,(i+1)*n+k,(i+1)*n+j]; alt=(i+j)%2==0
    F=[np.c_[q[0],q[1],q[2]][alt],np.c_[q[0],q[2],q[3]][alt],np.c_[q[0],q[1],q[3]][~alt],np.c_[q[1],q[2],q[3]][~alt]]
    V=A.reshape(-1,3);O=B.reshape(-1,3); j=np.arange(n);k=(j+1)%n
    for on,r in ((cap0,0),(cap1,m-1)):
        if on: F.append(np.c_[r*n+j,r*n+k,np.full(n,len(V))]); V=np.r_[V,A[r].mean(0)[None]]; O=np.r_[O,B[r].mean(0)[None]]
    if b0+b1: print('  注意: 中心が外に出た線',b0,b1)
    return V,np.concatenate(F),O
def yring(f,ys,cx,cd,n,front=0,**k):
    ys=np.array(ys,float); t=np.linspace(0,2*np.pi,n,endpoint=False); t=t-front*np.sin(t)     # frontで正面側を細かくする
    c=np.c_[np.broadcast_to(cx,ys.shape),ys,np.broadcast_to(cd,ys.shape)]; o=np.ones(len(ys))[:,None]
    return rings(f,c,o*[0,0,1.],o*[1.,0,0],t,**k)
def weld(V,F,d):
    """近すぎる頂点をまとめて、極細の三角形をなくす"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; e=e[np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1)<d*.6]; _,l=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(V),)*2),directed=False)
    c=np.bincount(l); W=np.stack([np.bincount(l,V[:,i])/c for i in range(3)],1); F=l[F]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,2]!=F[:,0])]
    _,ix,ct=np.unique(np.sort(F,1),axis=0,return_index=True,return_counts=True); return W,F[ix[ct==1]]
def tube(R):
    """輪を並べた形(段,点,3)を筒にして両端を閉じる"""
    m,n=R.shape[:2]; i,j=np.meshgrid(np.arange(m-1),np.arange(n),indexing='ij'); i=i.ravel();j=j.ravel();k=(j+1)%n; F=[np.c_[i*n+j,i*n+k,(i+1)*n+k],np.c_[i*n+j,(i+1)*n+k,(i+1)*n+j]]
    j=np.arange(n);k=(j+1)%n; F+=[np.c_[k,j,np.full(n,m*n)],np.c_[(m-1)*n+j,(m-1)*n+k,np.full(n,m*n+1)]]; return np.r_[R.reshape(-1,3),R[0].mean(0)[None],R[-1].mean(0)[None]],np.concatenate(F)
def deci(name,f,lo,hi,h,n,inset=L):
    V,F=M.mesh(f,np.array(lo)-h*.37,hi,h,inset); V,F=weld(V,F,h*.45); V,F=fs.simplify(V.astype(np.float32),F.astype(np.int32),target_count=n); V=V.astype(float)
    F=M.orient(V,F); return V,F,V+M.normals(V,F)*inset
put2('claws',*deci('claws',M.f_claws,(-240,1160,-170),(14,1256,142),2,400,5),'claw')
from spur import spur; V,F,C=spur(12,6); F=M.orient(V,F); O=V+M.normals(V,F)*L; m_=(len(V)-2)//12; O[:48]=V[:48]-(V[:48]-V[:48].mean(0))*.25; O[m_*12]=V[m_*12]; put2('spur',V,F,O,C)   # 蹴爪。根元の殻は内側へ縮めて、足環の表面に出さない
exec(open('scripts/flow_parts.py').read())   # 筋肉の線に沿って張る部位
AP_T,AP_GAP=7,1.8                                                   # 前垂れの厚みと、腰布とのすき間
SKT=np.array([(630,107,91,-82),(660,120,93,-95),(700,138,95,-106),(750,152,97,-113),(790,160,98,-118)],float)   # 腰布の断面(10_model.pyのSKと同じ)
def skirt_front(x,y):
    """腰布の正面の表面の奥行き。裾より下は、裾の位置からまっすぐ垂れる"""
    g=lambda i,q:P(SKT[:,0],SKT[:,i])(np.clip(q,630,790)); q=y
    for _ in range(4): u=(np.clip(q,630,790)-630)/160; q=y-u*(14-24*(x/g(1,q))**2)
    w,a,b=(g(i,q) for i in (1,2,3)); return (a+b)/2+((a-b)/2-L)*(1-(np.abs(x)/(w-L))**2.3)**(1/2.3)
def apron(g):
    """前垂れ: 腰布の表面に沿ってゆるく曲がり、その手前を通る。縁取りの境目(端から3,20,26)に列と段を合わせ、角は斜めに折る。上端はベルトの内側に差し込む"""
    R=[]; e=np.array([0,3,20,26])
    for y in np.r_[635,649,np.linspace(680,812,5),861-26,861-20,861-3,861+g]:
        k=g*(y>645); u=max(y-640,0)/221; w=43+13*u; hw=np.r_[w+k,w-e[1:]]; x=np.r_[-hw,0,hw[::-1]]                                # ベルトの内側では輪郭線の殻をふくらませない
        if y>861-3.1: x=x*(1-(y-856)*.018)
        yy=y+7*(1-(x/56)**2)*u; f=np.c_[x,yy,skirt_front(x,yy)+AP_GAP+AP_T+k-4*(y<645)]; b=f[::-1].copy(); b[:,2]-=AP_T+2*k; R.append(np.r_[f,b])
    n=18; V,F=tube(np.array(R)); m=len(R); F=F[(F<m*n).all(1)]       # 1段は表9点+裏9点。端は扇ではなく、表の列と裏の列を帯でつなぐ(薄くても折れ返らない)
    c=np.array([t for i in range(8) for t in ((i,i+1,17-i),(i+1,16-i,17-i))]); return V[:m*n],np.r_[F,c[:,::-1],c+(m-1)*n]
(V,F),(O,_)=apron(0),apron(3); n=18; C=np.full(len(F),'gold',object); cj=np.sort(F%n,1); fr=(cj[:,2]<=8)|(cj[:,0]>=9); cj=cj%9   # 裏も表と同じ塗り分け
row=np.sort(F//n,1)[:,0]; col=np.minimum(cj.min(1),8-cj.max(1)); band=np.minimum(np.where(col>=3,3,col),np.where(row>=9,0,np.where(row==8,1,np.where(row==7,2,3)))); C[fr]=np.array(['ink','gold','ink','teal'],object)[band[fr]]
C[np.isin(F%n,(8,9)).all(1)|np.isin(F%n,(17,0)).all(1)|(F>=n*10).all(1)]='ink'         # 側面は薄いので線の色にして、腰布との境目を見せる。下端の面も線の色
put('apron',V,F,O,C)
for k in ('collar','skirt','belt','wristband_R','wristband_L','ankleband_R','ankleband_L'):
    V,F,C,l=GR[k]; C=np.asarray(C,object)
    if k=='collar':                                                 # 襟が肩や胸にもぐる所だけ持ち上げて、体の丸みに沿わせる(もぐるとふちの線が途切れ、肩の輪郭線がのぞく)
        R=V.reshape(-1,32,3).copy(); body=lambda p:np.minimum(M.f_torso(p),M.f_arm((-np.abs(p[0]),p[1],p[2])))
        up=np.zeros(R.shape[:2])                                      # 真上へ持ち上げる量。列が寄らないよう、内側の段と隣の列もなだらかに一緒に動かす
        for _ in range(8):
            Q=R.copy(); Q[...,1]-=up; q=Q[1:-2].reshape(-1,3); n=RT.grad(body,q,2.); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
            up[1:-2]+=(np.maximum(3.5-body(tuple(q.T)),0)/np.maximum(-n[:,1],.5)).reshape(-1,32)*.8
        for r in range(len(R)-4,0,-1): up[r]=np.maximum(up[r],up[r+1]*.9)
        for _ in range(3): up=np.maximum(up,(np.roll(up,1,1)+np.roll(up,-1,1))/2*.9)
        up[-2]=up[-3]*.5; up[0]=up[-1]=0; R[...,1]-=up; print('襟の持ち上げ 最大',up.max().round(1))
        V=R.reshape(-1,3)
    if 'ankle' in k: V=V.copy(); V[:64,1]-=3; V[-64:,1]+=2          # 足環の上端と下端: 黒い縁を他の境目と同じ太さにする(端の2段を外へ)
    if 'band' in k:                                                 # 腕輪・足輪: 上下の縁の間に内側の壁を張って閉じる
        n=32; m=len(V)//n; i,j=np.meshgrid(np.arange(m),np.arange(n),indexing='ij'); i=i.ravel();j=j.ravel();t=(j+1)%n;i2=(i+1)%m
        F=np.stack([np.c_[i*n+j,i*n+t,i2*n+t],np.c_[i*n+j,i2*n+t,i2*n+j]],1).reshape(-1,3); C=np.r_[np.repeat(C[::2*n],2*n),np.full(2*n,'ink',object)]
    if k in ('collar','belt'): _,q,w=np.unique(np.round(V,3),axis=0,return_index=True,return_inverse=True); V,F=V[q],w.ravel()[F]   # 始点と終点の重なった輪を1つにする
    F=M.orient(V,F); O=V+M.normals(V,F[:-64] if 'band' in k or k=='belt' else F)*l   # 帯の内壁(最後の64面)は、輪郭線の殻をふくらませる向きに含めない
    if 'ankle' in k: O[:64,1]=np.maximum(O[:64,1],V[:64,1]+.8)        # 殻が上へはみ出して、すねに細い横線が出るのを防ぐ
    if 'ankle' in k: O[-64:,1]=np.minimum(O[-64:,1],V[-64:,1]-.8)      # 下端も同じ。足の甲の上に殻を出さない
    if 'wrist' in k: g=lambda Q:Q[:,1]+.33*Q[:,2]-.5*(-np.abs(Q[:,0])); d=g(O)-g(V); O[:64,1]+=np.maximum(.6-d[:64],0); O[-64:,1]-=np.maximum(d[-64:]+.6,0)   # 腕輪も同じ(傾きに沿って測る)
    if k=='belt': O[:,1]=V[:,1]-.8*np.clip((O[:,1]-V[:,1])/2,-1,1)    # 殻の上端と下端を帯の内側に収め、胴や腰布に細い線が出るのを防ぐ
    if k=='skirt': q=V[:,1]>770; O[q,1]=np.minimum(O[q,1],V[q,1]-.6)  # 裾も同じ。殻が下へ出ると、ももとの間で線が二重になる
    if k=='collar': O[:,1]=np.minimum(O[:,1],V[:,1]+.5)              # 襟の下のふちも同じ
    if k=='belt': q=np.unique(F[-64:]); d=(O[q]-O.mean(0))*[1,0,1]; O[q]-=d/np.linalg.norm(d,axis=1,keepdims=True)*9     # 殻の内壁は胴の奥へ沈めて、表に出ないようにする
    if k=='skirt':                                                  # 腰布のしわ: 縦の列を線の上へずらす(周りの列もなだらかに追従)
        n=32; A,B=V.reshape(-1,n,3).copy(),O.reshape(-1,n,3).copy(); lx=P([670,705,740],[-65,-84,-114]); q=np.linspace(0,n,n*40,endpoint=False)
        at_=lambda R,t:R[np.floor(t).astype(int)%n]*(1-t%1)[:,None]+R[(np.floor(t).astype(int)+1)%n]*(t%1)[:,None]
        for r in range(len(A)):
            R=A[r].copy(); 
            if np.ptp(R[:,0])<150: continue
            t=np.arange(n).astype(float); D=at_(R,q); fr=D[:,2]>0
            for sg in (1,-1):
                y=np.clip(D[:,1],662,748); e=np.abs(D[:,0]-sg*np.where(y<670,-65+(670-y)*.5,np.where(y>740,-114-(y-740)*.85,lx(np.clip(y,670,740)))))+1e6*~fr; g=q[e.argmin()]
                c=(-4 if sg==1 else 4)%n; d=(g-c+n/2)%n-n/2; w=(np.arange(n)-c+n/2)%n-n/2; t+=d*np.clip(1-np.abs(w)/4,0,1)
            A[r]=at_(R,t%n); B[r]=at_(B[r].copy(),t%n)
        V,O=A.reshape(-1,3),B.reshape(-1,3); pa=[]; OF=F
        for c in (4,n-4):                                           # しわの線も帯にする
            v=np.arange(len(A))*n+c; y=V[v][:,1]; v=v[(y>664)&(y<752)&(V[v][:,2]>0)&(np.ptp(A[...,0],axis=1)>150)]; v=v[np.argsort(V[v][:,1])]; pa.append((v,3.5*np.interp(np.linspace(0,1,len(v)),[0,.4,.6,1],[.2,1,1,.2])))
        def cap(V,F,m):                                             # 上下の端に残る小さな穴を、中心の点に集めてふさぐ
            a=np.arange(n); b=(a+1)%n; have={(x,y) for f in F.tolist() for x,y in zip(f,f[1:]+f[:1])}
            for o in (0,(m-1)*n): t=(o+a,o+b) if (o+1,o) in have else (o+b,o+a); F=np.r_[F,np.c_[t[0],t[1],np.full(n,len(V))]]; V=np.r_[V,V[o:o+n].mean(0)[None]]
            return V,F
        m_=len(A); V,F=cap(V,F,m_); O,OF=cap(O,OF,m_); C=np.r_[C,['cream']*n,['ink']*n].astype(object)
        c0=V.mean(0); fl=((np.cross(V[F[:,0]]-c0,V[F[:,1]]-c0))*(V[F[:,2]]-c0)).sum()<0
        V,F,st=RT.unzip(V,F[:,::-1] if fl else F,pa); F=F[:,::-1] if fl else F; C=np.r_[C,np.full(st.sum(),'ink',object)]; put(k,V,F,O,C,OF); continue
    put(k,V,F,O,C)
log('軽量化',{k:len(v['F']) for k,v in low.items()})

# ---------- 4.5 垂れ布: 襟と胸の表面に沿って垂らし、上端は頭巾の下端に開けた穴のふちと面でつなぐ ----------
ST_X,ST_W,ST_T,ST_GAP,ST_Y,ST_R=-75.,18.,8.,2.,400.,9.              # 中心, 半幅, 厚み, 襟とのすき間, 下端, 角の丸み
def front_depth(n,X,Y):
    """部品nの正面側の表面の奥行き(なければ-999)"""
    T=low[n]['V'][low[n]['F']]; T=T[(T[...,0].min(1)<-40)&(T[...,0].max(1)>-112)]; a=T[:,0]; e1,e2=T[:,1]-a,T[:,2]-a; d=e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0]; k=np.abs(d)>1e-6; a,e1,e2,d=a[k],e1[k],e2[k],d[k]
    x,y=X.reshape(-1,1)-a[:,0],Y.reshape(-1,1)-a[:,1]; u=(x*e2[:,1]-y*e2[:,0])/d; v=(y*e1[:,0]-x*e1[:,1])/d; z=np.where((u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6),a[:,2]+u*e1[:,2]+v*e2[:,2],-999.); return z.max(1).reshape(X.shape)
def strap_front():
    """布の表側の奥行きの表。襟と胸より必ず手前を通り、頭巾の前面からなだらかに出てくる"""
    from scipy.ndimage import gaussian_filter as gf; from scipy.interpolate import RegularGridInterpolator
    xs,ys=np.arange(-104,-45,2.),np.arange(264,413,2.); X,Y=np.meshgrid(xs,ys,indexing='ij'); B=np.maximum(front_depth('collar',X,Y),front_depth('torso',X,Y)+5.); B[:,ys<298]=-999   # 胸は輪郭線の殻のぶんも空ける
    N=np.maximum.accumulate(B,1)+ST_GAP+ST_T; H=front_depth('hood',X,np.full_like(Y,276.)); H=np.where(H<0,H.max(),H)+.6
    E=N.copy()                                                      # 下で必要な高さへ、早めにゆるい傾きで出し始める(襟の下のほうほどまっすぐ垂らす)
    for k in range(len(ys)-2,-1,-1): E[:,k]=np.maximum(E[:,k],E[:,k+1]-2*np.interp(ys[k],[300,325],[1.05,.5]))
    Z=np.maximum(E,H); w=np.clip((ys-274)/16,0,1); Z=H*(1-w)+np.maximum(gf(Z,(1.5,3.),mode='nearest'),Z-1.)*w; Z=np.maximum(Z,N)
    k=np.abs(xs-ST_X)<=ST_W+2; x=xs[k]-ST_X; W=Z[k]; s=gf((x[:,None]*(W-W.mean(0))).sum(0)/(x*x).sum(),3.,mode='nearest'); o=(W-x[:,None]*s).max(0); o=np.maximum(gf(o,2.,mode='nearest'),o-.5); Z=o+(xs-ST_X)[:,None]*s   # 横の断面はまっすぐにする(波打つと殻が表へ出る)
    return RegularGridInterpolator((xs,ys),Z,bounds_error=False,fill_value=None)
STZ=strap_front()
def strap(g):
    """g=0が本体、g=Lが輪郭線の殻。殻は横・下・手前にだけふくらませ、裏側は襟の手前に残す(襟に沈むと輪郭線が消える)"""
    a=np.radians([0,30,58,82]); r=ST_R+g; yf=np.r_[277,284,292,300,310,322,336,350,364,378,ST_Y-ST_R+r*np.sin(a)]; yb=np.r_[299,302,306,311,317,325,yf[6:]]; hw=np.r_[np.full(10,ST_W+g),ST_W+g-r+r*np.cos(a)]; ho=hw.copy(); hi=hw.copy()   # ho=外側 hi=首側の半幅。上端は頭巾の線と首のきわに幅を合わせ、なめらかに細くする
    ho[:3]=(ST_W+4,ST_W+5,ST_W+6) if g else (14.5,16.8,18); hi[:6]=np.array([22.5,21.8,20.6,19.4,18.5,18.1])+g*np.array([.1,.4,.75,1,1,1]); R=[]
    z=lambda x,y:STZ(np.c_[x,y])
    for i in range(len(yf)):
        x=ST_X+np.array([-ho[i],-.55*ho[i],0,.55*hi[i],hi[i]]); f=np.c_[x,np.full(5,yf[i]),z(x,np.full(5,yf[i]))+g]; b=np.c_[x,np.full(5,yb[i]),z(x,np.full(5,yb[i]))-ST_T-(1. if g else 0)]; f[:,2]-=8*(g>0 and i==0); R.append(np.r_[f,b[::-1]])   # 殻の上端は頭巾の内側から出す
    R=np.array(R); m=len(R); V,F=tube(R); F=F[(F<m*10).all(1)]; o=(m-1)*10; q=[]
    for i in range(4): q+=[(o+i,o+i+1,o+9-i),(o+i+1,o+8-i,o+9-i)]
    if g: q+=[t for i in range(4) for t in ((i+1,i,9-i),(8-i,i+1,9-i))]
    return V[:m*10],np.r_[F,q]
def rims(F):
    """面の並びの、開いたふちの輪"""
    d={(a,b) for f in F.tolist() for a,b in zip(f,f[1:]+f[:1])}; n={}; out=[]
    for a,b in d:
        if (b,a) not in d: n.setdefault(a,[]).append(b)
    while n:
        s=next(iter(n)); l=[s]
        while True:
            c=n[l[-1]].pop()
            if not n[l[-1]]: del n[l[-1]]
            if c==s: break
            l.append(c)
        out.append(l)
    return out
def graft(V,F,C,g):
    """頭巾(左右どちらも画面左側に直して渡す)の下端に穴を開け、垂れ布の筒の上端の輪とつなぐ"""
    c=V[F].mean(1); k=(c[:,0]>-91.5-g*.6)&(c[:,0]<-51.5+g)&(c[:,1]>265)&(c[:,2]>7)&~((C=='ink')&(c[:,1]<286)&(c[:,0]<-86)); keep=F[~k]; before=set(map(frozenset,[r for r in rims(F)])); new=[r for r in rims(keep) if frozenset(r) not in before]
    if len(new)!=1: print('  注意: 頭巾の穴のふちが',len(new),'個',[len(r) for r in new])
    A=max(new,key=len); SV,SF=strap(g); B=list(range(10)); P1,P2=V[A],SV[B]
    ar=lambda Q:sum(np.cross(Q[i],Q[(i+1)%len(Q)]) for i in range(len(Q)))
    if ar(P1-P1.mean(0))@ar(P2-P2.mean(0))<0: B=B[::-1]; P2=SV[B]
    best=None
    for s in range(len(A)):                                         # 輪と輪の間を、辺の長さの合計が一番短くなるように三角形で埋める
        a=np.r_[np.roll(P1,-s,0),P1[s][None]]; b=np.r_[P2,P2[:1]]; D=np.linalg.norm(a[:,None]-b[None],axis=2)
        if D[0,0]>D[:,0].min()+6: continue
        n,m=D.shape; T=np.full((n,m),1e9); T[0,0]=0; w=np.zeros((n,m),int)
        for i in range(n):
            for j in range(m):
                if i and T[i-1,j]+D[i,j]<T[i,j]: T[i,j]=T[i-1,j]+D[i,j]; w[i,j]=0
                if j and T[i,j-1]+D[i,j]<T[i,j]: T[i,j]=T[i,j-1]+D[i,j]; w[i,j]=1
        if best is None or T[-1,-1]<best[0]: best=(T[-1,-1],s,w)
    _,s,w=best; ia=np.roll(A,-s).tolist()+[A[s]]; o=len(V); ib=[o+t for t in B]+[o+B[0]]; i,j=len(ia)-1,len(ib)-1; q=[]
    while i or j:
        if w[i,j]==0: q.append((ia[i-1],ia[i],ib[j])); i-=1
        else: q.append((ia[i],ib[j],ib[j-1])); j-=1
    q=np.array(q); e={(a,b) for f in keep.tolist() for a,b in zip(f,f[1:]+f[:1])}
    q=q[:,::-1] if any((a,b) in e for f in q.tolist() for a,b in zip(f,f[1:]+f[:1])) else q
    e={(a,b) for f in q.tolist() for a,b in zip(f,f[1:]+f[:1])}; SF=SF+o
    if any((a,b) in e for f in SF.tolist() for a,b in zip(f,f[1:]+f[:1])): SF=SF[:,::-1]
    print('垂れ布のつなぎ目 穴のふち',len(A),'点 埋めた面',len(q)); return np.r_[V,SV],np.r_[keep,q,SF],np.r_[C[~k],np.full(len(q)+len(SF),'cream',object)]
h=low['hood']; mir=np.array([-1,1,1]); V,F,C=graft(h['V'],h['F'],h['C'],0.); V,F,C=graft(V*mir,F[:,::-1],C,0.); n0=len(h['V']); ns=(len(V)-n0)//2; V=RT.unfold(V,F,step=2.4,lock=[i for i in range(n0,len(V)) if (i-n0)%ns>=10])   # 布は一番上の輪のほか動かさない(沈むと殻が表へ出る)
# 布の付け根の首側の側面と、頭巾の裏へ回るつなぎ面は黒くして、首の線とひと続きに見せる(輪の番号で選ぶので、面のすき間が残らない)
s=F>=n0; r=(F-n0)%ns//10; q=(F-n0)%ns%10; side=np.where(s,((q==4)|(q==5))&(r<=5),(np.abs(V[F][...,0])<57)&(V[F][...,1]>262)).all(1); back=np.where(s,(r==0)&(q>=5),True).all(1)
C[s.any(1)&(side|back)]='ink'
for o in (n0,n0+ns):                                                 # 黒の下端は、対角線で斜めに細らせて輪郭線へなじませる
    p4,p5,q4,q5=o+54,o+55,o+64,o+65; k=np.flatnonzero(np.isin(F,[p4,p5,q4,q5]).all(1)); assert len(k)==2
    f=F[k[0]].tolist(); e={(p4,p5),(p5,q5),(q5,q4),(q4,p4)}; w=any((x,y) in e for g in F[k].tolist() for x,y in zip(g,g[1:]+g[:1])); a,b=[p4,p5,q5],[p4,q5,q4]
    F[k]=[a,b] if w else [a[::-1],b[::-1]]; C[k]=['ink','cream']
O,OF=h['O'],h['OF']; SV,SF=strap(L); SF=M.orient(SV,SF); OF=np.r_[OF,SF+len(O),SF[:,::-1]+len(O)+len(SV)]; O=np.r_[O,SV,SV*mir]      # 輪郭線の殻はつながず、布の殻を頭巾の殻に重ねる
low['hood']=dict(V=V*mir,F=F[:,::-1],O=O,C=C,OF=OF)

EX=dict(M.RGB,mouth=(92,18,20),tongue=(205,92,88)); names=list(EX)                 # 乳首は口の中と同じ色なので1つのマテリアルにまとめる
for d in low.values(): d['C']=np.where(d['C']=='nip','mouth',d['C'])
# ---------- 5. 目・まぶた・口の中 ----------
keys=dict(Blink_L={},Blink_R={},EyeSmile_L={},EyeSmile_R={},MouthOpen={},LookUp={},LookDown={},LookLeft={},LookRight={}); extra={}
def ex(n,V,F,ms): extra[n]=dict(V=np.array(V,float),F=np.array(F,int),C=np.array(ms,object))
def towards(sf,V,F):
    N=-np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); s=N@np.array([sf.s,0,sf.c]); return np.where((s<0)[:,None],F[:,::-1],F)
for e in range(2):
    ds=eyes[e*3:e*3+3]; sf,u,_,_,_=ds[0]; th=np.linspace(0,2*np.pi,20,endpoint=False); rs=[(d[2],d[3]) for d in ds][::-1]   # 内側から 瞳/縁/金
    side='L' if sf.s>0 else 'R'
    V=[sf.at(np.array([u]),np.array([174.]),2.)]+[sf.at(u+a*np.cos(th),174+b*np.sin(th),2.) for a,b in rs]; V=np.concatenate(V); F=[];ms=[]; j=np.arange(20);k=(j+1)%20
    F.append(np.c_[np.zeros(20,int),1+j,1+k]);ms+=['teal']*20
    for r,m in ((0,'ink'),(1,'gold')): a=1+r*20;b=a+20; F+=[np.c_[a+j,a+k,b+k],np.c_[a+j,b+k,b+j]]; ms+=[m]*40
    F=np.concatenate(F); ex('eye_'+side,V,towards(sf,V,F),ms)
    # 視線: 青い瞳と黒い縁を、黄色い輪の中でずらす。動く向きには少し縮めて、斜め(2つ同時に最大)でも黄色からはみ出さないようにする
    p=np.r_[[[0,0]],np.concatenate([np.c_[a*np.cos(th),b*np.sin(th)] for a,b in rs[:2]])]; ka,kb=rs[1]; gx=np.sign(sf.at(np.array([u+1.]),np.array([174.]),2.)[0,0]-V[0,0])   # gx: 絵の横方向が+xを向くか
    LK,SQ=4.1/12.5,2.2/12.5                                         # ずらす量と縮める量(黒い縁の半径に対する割合)
    for n,dx,dy in (('LookLeft',gx,0),('LookRight',-gx,0),('LookUp',0,-1),('LookDown',0,1)):   # 左右はキャラクターから見た向き(LookLeft=+x)
        q=p+np.c_[dx*LK*ka-abs(dx)*SQ*p[:,0],dy*LK*kb-abs(dy)*SQ*p[:,1]]; D_=np.zeros_like(V); D_[:41]=sf.at(u+q[:,0],174+q[:,1],2.)-V[:41]; keys[n]['eye_'+side]=D_
    # まぶた: 開いた状態では目の縁に畳まれて面積0、閉じると目を覆う
    s=np.linspace(-1,1,13); x=u+s*20.5; arc=18.5*np.sqrt(np.maximum(1-s**2,0)); ys=174+9-17*(1-s**2); hw=2.6*np.sqrt(np.maximum(1-s**2*.75,0)); yc=174+4+5*(1-s**2)   # yc=ふつうに閉じた線(下向きの弧) ys=笑って閉じた線(^の形)
    top,bot=174-arc,174+arc; Q=np.concatenate([sf.at(x,b,3.6) for b in (top,)*5+(bot,)*2]); F=[];ms=[]
    def shut(y,h):
        y=np.clip(y,top,bot); up=np.maximum(y-h,top); dn=np.minimum(y+h,bot); return np.concatenate([sf.at(x,a,3.6) for a in (top,top*.5+up*.5,up,up,dn,dn,bot)])
    C=shut(yc,hw); CS=shut(ys,hw*1.15)
    for r,m in ((0,'skin'),(1,'skin'),(3,'ink'),(5,'skin')):
        a=r*13+np.arange(12); F+=[np.c_[a,a+1,a+14],np.c_[a,a+14,a+13]]; ms+=[m]*24
    n='lid_'+side; F=np.concatenate(F); ex(n,Q,towards(sf,C,F),ms); keys['Blink_'+side][n]=C-Q; keys['EyeSmile_'+side][n]=CS-Q
PIV=np.array([0,201.,44.])
def rot(V,deg):
    a=np.radians(deg); q=V-PIV; return np.c_[q[:,0],q[:,1]*np.cos(a)+q[:,2]*np.sin(a),q[:,2]*np.cos(a)-q[:,1]*np.sin(a)]+PIV
UP,DN=-9,27
a=np.linspace(-1,1,13)*np.pi*.5; mx,md=23*np.sin(a),84-24*np.cos(a)    # 口の奥の膜(U字)
hd=np.array([rays(M.f_head,np.array([[v,201.,0]]),np.array([[0,0,1.]]),L)[0][0,2] for v in mx]); md=np.maximum(md-4,hd+1.5)
A=np.c_[mx,np.full(13,201.),md]; V=np.r_[A,A]; i=np.arange(12); F=np.r_[np.c_[i,i+1,i+14],np.c_[i,i+14,i+13]]; F=np.r_[F,F[:,::-1]]; ex('mouth_inner',V,F,['mouth']*len(F)); keys['MouthOpen']['mouth_inner']=np.r_[rot(A,UP),rot(A,DN)]-V
V,F=M.mesh(lambda p:M.ell(p,(0,204,72),(11,4.5,17)),(-14,196,50),(14,212,92),1.5,0); V,F=fs.simplify(V.astype(np.float32),F.astype(np.int32),target_count=80); V=V.astype(float); ex('tongue',V,M.orient(V,F),['tongue']*len(F))
def mouth(n,V):
    if n=='beak_upper': return rot(V,UP)-V
    if n in ('beak_lower','tongue'): return rot(V,DN)-V
    if n=='head':                                                   # あごの肉垂も一緒に下がる
        g=np.exp(-((V[:,1]-264)/26)**2)*np.clip((V[:,2]-30)/30,0,1)*np.exp(-(V[:,0]/34)**2); return np.c_[0*g,g*11,-g*5]
for n in ('beak_upper','beak_lower','head'): keys['MouthOpen'][n]=mouth(n,low[n]['V'])
T=extra['tongue']['V']; T1=T+mouth('tongue',T); T[:]=np.array([0,209,62])+(T-np.array([0,204,72]))*[.6,.3,.5]; keys['MouthOpen']['tongue']=T1-T   # 閉じている間は下くちばしの中に沈める

# ---------- 6. 1つのメッシュにまとめる(本体 + 輪郭線) ----------
V=[];F=[];S=[];PT=[];K={k:[] for k in keys}; o=0; pn=[]; OUT=len(names)
def push(n,v,f,mat,dn):
    global o
    V.append(v);F.append(f+o);S.append(mat);PT.append(np.full(len(v),len(pn)));pn.append(n); o+=len(v)
    for k in K: K[k].append(dn(k))
for n,d in list(low.items())+list(extra.items()): push(n,d['V'],d['F'],np.array([names.index(c) for c in d['C']]),lambda k:keys[k].get(n,np.zeros_like(d['V'])))
for n,d in low.items(): push(n+'_outline',d['O'],d['OF'][:,::-1],np.full(len(d['OF']),OUT),lambda k:mouth(n,d['O']) if k=='MouthOpen' and n in keys[k] else np.zeros_like(d['O']))
V,F,S,PT=map(np.concatenate,(V,F,S,PT)); K={k:np.concatenate(v) for k,v in K.items()}
u,x=np.unique(F,return_inverse=True); V,F,PT,K=V[u],x.reshape(-1,3),PT[u],{k:v[u] for k,v in K.items()}      # 使われない頂点を除く
used=[i for i in range(len(names)) if (S==i).any()]; S=np.searchsorted(used+[OUT],S); cols=np.array([EX[names[i]] for i in used]+[EX['ink']])
np.savez('work/game.npz',V=V,F=F,S=S,PT=PT,parts=np.array(pn),mats=np.array([names[i] for i in used]+['Outline']),cols=cols,**{'K_'+k:v for k,v in K.items()})
log('合計△ 本体',(S<len(used)).sum(),'輪郭線',(S==len(used)).sum(),'NaN',np.isnan(V).sum(),{names[u]:int((S==i).sum()) for i,u in enumerate(used)})
