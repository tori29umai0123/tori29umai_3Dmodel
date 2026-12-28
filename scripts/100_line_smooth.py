"""取り出した線をなめらかにする: python 100_line_smooth.py 取り出し先 コマ数 → 同じ場所に s###.npz
線の1点1点を体の表面に結び付けて前後2コマへ移し、そこにも線があるかを見て太さをならす。急に出る線・消える線は数コマかけて太さが変わる"""
import sys,numpy as np; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor
D,N=(sys.argv[1],int(sys.argv[2])) if __name__=='__main__' else ('',0); KW={-2:1,-1:2,0:3,1:2,2:1}; NEAR=5.
def ld(f): z=np.load(f'{D}/{f:03d}.npz'); return {k:z[k] for k in z.files}
def scr(z,p): q=(p-z['C'])@z['R']; a,b=z.get('H',(960,540)); return np.stack([a+z['K']*q[:,0]/-q[:,2],b-z['K']*q[:,1]/-q[:,2]],1)      # H=画面の半分の幅と高さ
def along(w,n,s):
    o=w.copy(); i=0
    for k in n: o[i:i+k]=nd.gaussian_filter1d(w[i:i+k],s,mode='nearest'); i+=k
    return o
def inside(w,n,s,M):
    """頭巾と襟の布の中の線(M)だけで、線に沿ってならした太さ。となりの輪郭の太さがにじんで、段差のない所に細い線が出るのを防ぐ"""
    a,b=np.where(M,w,0.),M.astype(float); return np.where(M,along(a,n,s)/np.maximum(along(b,n,s),1e-6),1.)
NEARBY=(7.,13.)                                                                           # 並んだ線の間隔(px)。左の値以下なら優先の低い線を消し、右の値以上なら両方残す。間はなめらかに細くする
def merge(z,w):
    """布の線が並んでいる所は、優先の高い線だけを残して1本にまとめる"""
    S,n,K=z['S'],z['n'],z['kk']; T=np.zeros_like(S); i=0
    for k in n:
        if k>1: q=np.gradient(S[i:i+k],axis=0); T[i:i+k]=q/(np.linalg.norm(q,axis=1)[:,None]+1e-9)
        i+=k
    o=w.copy()
    for c in (1,2,3):
        hi=np.flatnonzero((K<c)&(o>.05)); me=np.flatnonzero(K==c)
        if not len(hi) or not len(me): continue
        d,j=cKDTree(S[hi]).query(S[me],k=min(24,len(hi)),distance_upper_bound=NEARBY[1]); ok=np.isfinite(d); h=hi[np.where(ok,j,0)]; v=S[h]-S[me][:,None]; al=np.abs((v*T[me][:,None]).sum(2)); par=np.abs((T[h]*T[me][:,None]).sum(2))
        s=np.clip((NEARBY[1]-d)/(NEARBY[1]-NEARBY[0]),0,1); s=np.where(ok&(al<.6*d+.5),s*s*(3-2*s)*np.clip((par-.75)/.15,0,1)*o[h],0).max(1); o[me]=o[me]*(1-s)      # 同じ線の続き(進む向きに並ぶ点)や、交わる線は数えない
    return o
HAIR=(22.,45.); WEAK=(.3,.7); FOLD=(30.,55.)                                                              # 布の同じ色の面の中の線: 端がどこにもつながらない線は左の長さ(px)以下なら消し、右の長さ以上なら残す。段差が浅くて細い線も消す
def strays(z,w):
    k=kept(z); return np.where(k,w,strays_(z,w))
def kept(z):
    """108番が足した線の点"""
    return np.repeat(z['ke'],z['n'])>0 if 'ke' in z else np.zeros(len(z['w']),bool)
def strays_(z,w):
    """布の中の、短いひげのような線と、ごく細い線を消す"""
    s=lambda x,r:(lambda q:q*q*(3-2*q))(np.clip((x-r[0])/(r[1]-r[0]),0,1)); S,M=z['S'],z['sm']>0; o=np.where(M,w*s(w,WEAK),w); on=o>.12; ix=np.flatnonzero(on); T=cKDTree(S[on]); r=o.copy(); i=0
    for k in z['n']:
        g=np.flatnonzero(np.diff(np.r_[0,(M[i:i+k]&on[i:i+k]).astype(int),0]))
        for a,b in zip(g[::2]+i,g[1::2]+i):
            if not all(((j<a)|(j>=b)).any() for j in (ix[T.query_ball_point(S[e],7.)] for e in (a,b-1))): r[a:b]*=s(np.hypot(*np.diff(S[a:b],axis=0).T).sum(),HAIR)
        i+=k
    ix=np.flatnonzero((z['sm']==2)&(r>.12))                                              # 腰布の細かい折れ目: 近くの点と、同じ線の続きの点をつないだかたまりが小さければ消す
    if len(ix):
        sid=np.repeat(np.arange(len(z['n'])),z['n'])[ix]; j=np.flatnonzero((np.diff(ix)==1)&(np.diff(sid)==0)); p=np.r_[cKDTree(S[ix]).query_pairs(7.,output_type='ndarray').reshape(-1,2),np.stack([j,j+1],1)]
        g=connected_components(coo_matrix((np.ones(len(p)),(p[:,0],p[:,1])),shape=(len(ix),)*2),directed=False)[1]; n=g.max()+1; lo,hi=np.full((n,2),1e9),np.full((n,2),-1e9); np.minimum.at(lo,g,S[ix]); np.maximum.at(hi,g,S[ix]); r[ix]*=s(np.hypot(*(hi-lo).T),FOLD)[g]
    return r
SPUR=(8.,14.)                                                                             # 片方の端だけがほかの線に付いた短い切れ端: 左の長さ(px)以下なら消し、右の長さ以上なら残す
def spurs(z,w):
    """切れ端に掛ける倍率(0〜1)。コマごとに判定が入れ替わらないよう、job で前後のコマと平均して使う"""
    s=lambda x,r:(lambda q:q*q*(3-2*q))(np.clip((x-r[0])/(r[1]-r[0]),0,1)); S=z['S']; on=w>.12; ix=np.flatnonzero(on); r=np.ones(len(w)); i=0
    if not len(ix): return r
    T=cKDTree(S[ix])
    for k in z['n']:
        g=np.flatnonzero(np.diff(np.r_[0,on[i:i+k].astype(int),0]))
        for a,b in zip(g[::2]+i,g[1::2]+i):
            n=np.hypot(*np.diff(S[a:b],axis=0).T).sum()
            if n<SPUR[1] and sum(((j<a)|(j>=b)).any() for j in (ix[T.query_ball_point(S[e],6.)] for e in (a,b-1)))==1: r[a:b]*=s(n,SPUR)
        i+=k
    return r
KINK,STEPMAX=4.,1.8                                                                       # 線に沿って位置をならす幅(px)と、動かしてよい最大(px)
def level(z):
    """ポリゴンの継ぎ目でできる小さな折れをならした、画面の上の位置。線の端は動かさない"""
    S=z['S']; o=S.copy(); i=0
    for k in z['n']:
        if k>3:
            a=S[i:i+k]; d=np.r_[0,np.cumsum(np.hypot(*np.diff(a,axis=0).T))]; g=np.exp(-.5*((d[:,None]-d)/KINK)**2)*(np.gradient(d)+1e-6); q=(g@a)/g.sum(1)[:,None]-a
            q*=np.clip(np.minimum(d,d[-1]-d)/(KINK*2),0,1)[:,None]; o[i:i+k]=a+q*np.minimum(1,STEPMAX/(np.linalg.norm(q,axis=1)+1e-9))[:,None]
        i+=k
    return o
def normal(z,S):
    T=np.zeros_like(S); i=0
    for k in z['n']:
        if k>1: q=np.gradient(S[i:i+k],axis=0); T[i:i+k]=q/(np.linalg.norm(q,axis=1)[:,None]+1e-9)
        i+=k
    return np.stack([-T[:,1],T[:,0]],1)
def calm(f,Z,ok):
    """前後のコマの同じ線との、線に直角な向きのずれを調べ、真ん中へ寄せる。前と後が両方ある時だけ足すので、一定の速さで動く線は遅れない"""
    z=Z[f]; Q=z['Q']; X=z['T'][z['F']]; s=np.zeros(len(Q)); H=np.full(len(Q),3.)
    for k,h in ((1,2.),(2,1.)):
        if not (ok(f-k) and ok(f+k)): continue
        D=[];G=np.ones(len(Q),bool)
        for g in (f-k,f+k):
            y=Z[g]; q=scr(y,(y['V'][X]*z['B'][:,:,None]).sum(1))+(Q-z['S']); d,i=y['tq'].query(q); c=(z['N']*y['N'][i]).sum(1); D.append(((y['Q'][i]-q)*y['N'][i]).sum(1)*np.sign(c)); G&=(d<NEAR)&(abs(c)>.85)&(y['w'][i]>.12)
        e=D[0]+D[1]; G&=abs(e)<4; s+=np.where(G,h*e,0); H+=np.where(G,2*h,0)
    s=along(s/H,z['n'],2.); return Q+z['N']*np.clip(s,-STEPMAX,STEPMAX)[:,None]
def lift(z,S):
    """画面の上の位置 S へ、奥行きを変えずに動かした3Dの位置"""
    q=(z['P']-z['C'])@z['R']; a,b=z.get('H',(960,540)); return np.stack([(S[:,0]-a)*-q[:,2]/z['K'],(b-S[:,1])*-q[:,2]/z['K'],q[:,2]],1)@z['R'].T+z['C']
def job(a):
    s,e=a; Z={f:ld(f) for f in range(max(s-2,1),min(e+2,N)+1)}
    for z in Z.values(): z['m']=z['sm']==1; z['i']=inside(z['w'],z['n'],2.,z['m']); z['w']=along(strays(z,merge(z,along(z['w'],z['n'],2.))),z['n'],2.); z['t']=cKDTree(z['S']); z['Q']=level(z); z['N']=normal(z,z['Q']); z['tq']=cKDTree(z['Q']); z['k']=kept(z); z['sp']=np.where(z['k'],1.,spurs(z,z['w'])); z['c']=scr(z,z['V'][::7])
    cut=lambda a,b:np.median(np.hypot(*(Z[a]['c']-Z[b]['c']).T))>45                          # カメラの切り替わりは、またがない
    for f in range(s,e+1):
        z=Z[f]; A=np.zeros(len(z['w'])); I=A.copy(); G=A.copy(); H=0
        for k,h in KW.items():
            g=f+k
            if g not in Z or any(cut(i,i+1) for i in range(min(f,g),max(f,g))): continue
            y=Z[g]; H+=h
            if k==0: A+=h*z['w']; I+=h*z['i']; G+=h*z['sp']; continue
            q=scr(y,(y['V'][z['T'][z['F']]]*z['B'][:,:,None]).sum(1)); d,i=y['t'].query(q,k=6); G+=h*np.where(d[:,0]<NEAR,y['sp'][i[:,0]],z['sp']); r=np.clip((NEAR*2-d)/NEAR,0,1); A+=h*(r*y['w'][i]).max(1); I+=h*(r*np.where(y['m'][i],y['i'][i],0)).max(1)
        w=np.minimum(A/H,1); w=np.where(z['of'],0,w) if 'of' in z else w; w=along(strays(z,w)*G/H,z['n'],1.5); w=np.where(z['m']&~z['k'],np.minimum(w,I/H),w); np.savez(f'{D}/s{f:03d}.npz',P=lift(z,calm(f,Z,lambda g:g in Z and not any(cut(i,i+1) for i in range(min(f,g),max(f,g))))).astype(np.float32),w=w.astype(np.float32),n=z['n'],L=z['L'])
if __name__=='__main__':
    with ProcessPoolExecutor(12) as ex: list(ex.map(job,[(s,min(s+14,N)) for s in range(1,N+1,15)]))
    print('SMOOTH OK')
