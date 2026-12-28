"""筋肉の線などの「特徴線」に沿った△メッシュを張る。
1) 特徴線の上に等間隔で頂点を置く 2) 特徴線からの等距離線(=筋肉を囲むループ)にも置く
3) 細かいメッシュを、最寄りの頂点ごとの領域に分け、隣り合う領域を結んで△にする"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def grad(f,V,e=.5):
    g=np.stack([f(tuple((V+e*d).T))-f(tuple((V-e*d).T)) for d in np.eye(3)],1)/(2*e); return g
def project(f,V,level,it=6):
    for _ in range(it):
        g=grad(f,V); d=f(tuple(V.T))-level; V=V-np.clip(d/((g**2).sum(1)+1e-6),-4,4)[:,None]*g
    return V
def contour(V,F,g):
    """メッシュ表面での g=0 の線を、つながった折れ線の列にする"""
    g=np.where(np.abs(g)<1e-6,1e-6,g); s=g[F]>0; F=F[s.any(1)&~s.all(1)]
    if not len(F): return []
    E=np.sort(np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1),2); c=(g[E[...,0]]>0)!=(g[E[...,1]]>0); e=E[c].reshape(-1,2,2)
    u,i=np.unique(e.reshape(-1,2),axis=0,return_inverse=True); i=i.reshape(-1,2); w=g[u[:,0]]/(g[u[:,0]]-g[u[:,1]]); P=V[u[:,0]]+(V[u[:,1]]-V[u[:,0]])*w[:,None]
    nb=[[] for _ in u]
    for a,b in i: nb[a].append(b); nb[b].append(a)
    seen=np.zeros(len(u),bool); out=[]
    for st in sorted(range(len(u)),key=lambda k:len(nb[k])):        # 端のある線を先に、次に閉じた輪
        if seen[st]: continue
        l=[st]; seen[st]=True
        while True:
            n=[k for k in nb[l[-1]] if not seen[k]]
            if not n: break
            l.append(n[0]); seen[n[0]]=True
        if len(l)>2 and l[0] in nb[l[-1]]: l.append(l[0])
        if len(l)>1: out.append(P[l])
    return out
def split(P,ok,jump=9):
    """条件を外れた所と、奥行きが飛ぶ所で線を分ける"""
    b=np.r_[True,np.linalg.norm(np.diff(P,axis=0),axis=1)>jump]|~ok; r=[]
    for q in np.split(np.arange(len(P)),np.where(b)[0]):
        q=q[ok[q]]
        if len(q)>1: r.append(P[q])
    return r
def resample(P,s,least=1):
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    if t[-1]<s*.5: return P[:0]
    n=max(least,int(round(t[-1]/s))); closed=np.allclose(P[0],P[-1]); q=np.linspace(0,t[-1],n+1)[:n if closed else n+1]
    return np.stack([np.interp(q,t,P[:,k]) for k in range(3)],1)
def labels(V,F,S):
    """最寄りの頂点で塗り分ける。飛び地は隣の領域に吸収させる"""
    l=cKDTree(S).query(V,workers=8)[1]; e=np.unique(np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1),axis=0); near=cKDTree(V).query(S)[1]; l[near]=np.arange(len(S))
    m=l[e[:,0]]==l[e[:,1]]; _,c=connected_components(coo_matrix((np.ones(m.sum()),(e[m,0],e[m,1])),shape=(len(V),)*2),directed=False); l=np.where(c==c[near][l],l,-1)
    for _ in range(60):
        a=np.r_[e,e[:,::-1]]; k=(l[a[:,0]]<0)&(l[a[:,1]]>=0)
        if not k.any(): break
        l[a[k,0]]=l[a[k,1]]
    return np.where(l<0,cKDTree(S).query(V,workers=8)[1],l)
def biggest(V,F):
    """孤立した小片を捨て、一番大きいつながりだけ残す"""
    e=np.r_[F[:,[0,1]],F[:,[1,2]]]; _,c=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(V),)*2),directed=False)
    F=F[c[F[:,0]]==np.bincount(c[F[:,0]]).argmax()]; u,i=np.unique(F,return_inverse=True); return V[u],i.reshape(-1,3)
def flow(f,V,F,level,feats,s,offs,sym=False,relax=3):
    """V,F=細かい表面 feats=[(折れ線, 間隔, 線の半幅の列 or None)] s=標準の間隔 offs=[(線からの距離,間隔),..]
    戻り値: 頂点, 面, 黒い線になる頂点の並び[(番号の列, 半幅の列)]"""
    S=np.zeros((0,3)); R=np.zeros(0); K=np.zeros(0,int); paths=[]
    def push(P,sp,kind,rej):
        nonlocal S,R,K
        if sym: P=np.where(np.abs(P[:,:1])<sp*.35,P*[0,1,1],P)
        at=[]
        for p in P:                                                 # 既にある頂点に近すぎるものは捨て、その頂点を代わりに使う
            if sym and p[0]>1e-9: at.append(-1); continue
            if len(S):
                d=np.linalg.norm(S-p,axis=1); q=d/np.minimum(sp,R); j=q.argmin()
                if q[j]<rej: at.append(j); continue
            at.append(len(S)); S=np.r_[S,p[None]];R=np.r_[R,sp];K=np.r_[K,kind]
        return np.array(at,int)
    for P,sp,w in sorted(feats,key=lambda f:f[2] is None):           # 黒い線を最優先で置く
        closed=np.allclose(P[0],P[-1]); q=resample(P,sp); at=push(q,sp,0,.62)
        if w is not None and len(q)>1:
            wq=np.interp(np.linspace(0,1,len(q)),np.linspace(0,1,len(P)),w); at=np.r_[at,at[:1]] if closed else at; wq=np.r_[wq,wq[:1]] if closed else wq
            for g in np.split(np.arange(len(at)),np.where(at<0)[0]):
                g=g[at[g]>=0]; g=g[np.r_[True,at[g][1:]!=at[g][:-1]]] if len(g) else g
                if len(g)>1: paths.append((at[g],wq[g]))
    dense=np.concatenate([resample(P,1.,2) for P,_,_ in feats])
    if sym: dense=np.r_[dense,dense*[-1,1,1]]
    D=cKDTree(dense).query(V,workers=8)[0]
    for j,(d,sp) in enumerate(offs):
        for P in sorted(contour(V,F,D-d),key=len,reverse=True): push(resample(P,sp,3),sp,1 if j==0 else 2,.72)
    # 等距離線の間に残った広いすき間を埋める
    for _ in range(4000):
        q=V if not sym else V[V[:,0]<=0]; a,i=cKDTree(S).query(q,workers=8); sp=np.interp(cKDTree(dense).query(q,workers=8)[0] if _==0 else dq,[o[0] for o in offs],[o[1] for o in offs]); dq=dq if _ else cKDTree(dense).query(q,workers=8)[0]
        r=a/sp; k=r.argmax()
        if r[k]<.95: break
        push(q[k][None],sp[k],2,.5)
        if a[k]==0: break
    full=lambda:np.r_[S,(S*[-1,1,1])[S[:,0]<-1e-9]] if sym else S
    S=project(f,S,level)
    for _ in range(relax):                                          # 特徴線とその両隣以外を、領域の中心へ寄せて形を整える
        l=labels(V,F,full()); n=len(S); c=np.bincount(l,minlength=len(full()))[:n]; m=np.stack([np.bincount(l,V[:,k],len(full()))[:n] for k in range(3)],1)/np.maximum(c,1)[:,None]
        mv=(K==2)&(c>0); T=S+(m-S)*.6
        if sym: T[np.abs(S[:,0])<1e-9,0]=0
        S=np.where(mv[:,None],T,S); S[mv]=project(f,S[mv],level,3)
    A=full(); l=labels(V,F,A); G=l[F]; G=G[(G[:,0]!=G[:,1])&(G[:,1]!=G[:,2])&(G[:,2]!=G[:,0])]; _,i=np.unique(np.sort(G,1),axis=0,return_index=True); G=G[i]
    while True:                                                     # 3面以上が共有する辺があれば、余分な面を外す
        E=np.sort(np.stack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]],1),2); _,j,c=np.unique(E.reshape(-1,2),axis=0,return_inverse=True,return_counts=True); c=c[j.reshape(-1)].reshape(-1,3); bad=(c>2).any(1)&(c==1).any(1)
        if not bad.any(): break
        G=G[~bad]
    u,x=np.unique(G,return_inverse=True); x=x.reshape(-1,3); new=np.full(len(A),-1); new[u]=np.arange(len(u)); mir=np.arange(len(S)); mir[S[:,0]<-1e-9]=len(S)+np.arange((S[:,0]<-1e-9).sum())
    out=[]
    for a,w in paths:
        for b in ([a,mir[a]] if sym else [a]):
            k=new[b]>=0
            if k.sum()>1: out.append((new[b][k],w[k]))
    return A[u],x,out

def unzip(V,F,paths,proj=lambda P:P):
    """線(頂点の並び)に沿って面を左右に開き、間を帯状の面で埋める。戻り値: 頂点, 面, 帯かどうか"""
    from scipy.sparse.csgraph import dijkstra
    F=[tuple(map(int,f)) for f in F]; de={}                          # 向き付きの辺 -> 面
    for i,(a,b,c) in enumerate(F): de[a,b]=i;de[b,c]=i;de[c,a]=i
    e=np.array(list(de)); g=coo_matrix((np.linalg.norm(V[e[:,0]]-V[e[:,1]],axis=1),(e[:,0],e[:,1])),shape=(len(V),)*2).tocsr()
    ink=set(); W={}
    for a,w in paths:
        for i in range(len(a)-1):
            u,v=int(a[i]),int(a[i+1]); L=[u,v]
            if (u,v) not in de:                                     # 直接の辺がなければ、辺づたいの最短路でつなぐ
                _,pr=dijkstra(g,indices=u,return_predecessors=True,limit=60); L=[v]
                while L[-1]!=u and pr[L[-1]]>=0: L.append(int(pr[L[-1]]))
                if L[-1]!=u: continue
            for x,y in zip(L,L[1:]): ink.add((min(x,y),max(x,y)))
            for t,x in enumerate(L): W[x]=max(W.get(x,0),(w[i]+w[i+1])/2 if len(L)>2 else w[i+t])
    nb={}
    for a,b in ink: nb.setdefault(a,set()).add(b); nb.setdefault(b,set()).add(a)
    P=list(V); cor={}; poly=[]; N=np.zeros_like(V); f=np.array(F); n=np.cross(V[f[:,1]]-V[f[:,0]],V[f[:,2]]-V[f[:,0]])
    for k in range(3): np.add.at(N,f[:,k],n)
    N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12; nxt={}
    for i,(a,b,c) in enumerate(F):
        for x,y,z in ((a,b,c),(b,c,a),(c,a,b)): nxt[x,y]=(z,i)      # 頂点xのまわりを y->z と回る
    for v,s in nb.items():
        if len(s)<2: continue                                       # 線の端は開かない(先がとがる)
        ring=[next(iter(s))]; fs_=[]; ok=True
        while True:
            if (v,ring[-1]) not in nxt: ok=False; break
            z,i=nxt[v,ring[-1]]; fs_.append(i)
            if z==ring[0]: break
            ring.append(z)
        if not ok: continue
        D=V[ring]-V[v]; t=D-(D@N[v])[:,None]*N[v]; t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-12; m=len(ring)
        ang=np.array([np.arctan2(np.cross(t[i],t[(i+1)%m])@N[v],t[i]@t[(i+1)%m]) for i in range(m)]); ang=np.maximum(ang,.05); ang*=2*np.pi/ang.sum()
        cut=[i for i in range(m) if ring[i] in s]; ids=[]
        for q,i in enumerate(cut):
            j=cut[(q+1)%len(cut)]; idx=[(i+k)%m for k in range(((j-i-1)%m)+1)]; sg=ang[idx].sum(); h=sg/2
            d=t[i]*np.cos(h)+np.cross(N[v],t[i])*np.sin(h); free=[np.linalg.norm(D[(k+1)%m]) for k in idx[:-1]]
            r=min(W[v]/max(np.sin(min(h,np.pi-h)) if h<np.pi/2 else np.sin(h),.55),.62*min(free) if free else .45*min(np.linalg.norm(D[i]),np.linalg.norm(D[j])))
            P.append(V[v]+d*r); ids.append(len(P)-1)
            for k in idx: cor[fs_[k],v]=ids[-1]
        if len(ids)>2: poly.append(ids)
    G=[tuple(cor.get((i,v),v) for v in f) for i,f in enumerate(F)]; n0=len(G)
    for a,b in ink:
        i,j=de[a,b],de[b,a]; uL,vL,uR,vR=(cor.get(q,q[1]) for q in ((i,a),(i,b),(j,a),(j,b)))
        G+=[q for q in ((vL,uL,uR),(vL,uR,vR)) if len(set(q))==3]
    # 交差点の多角形: 帯の口と逆向きになるように張る
    has=set((q[k],q[(k+1)%3]) for q in G for k in range(3))
    for ids in poly:
        q=ids if (ids[1],ids[0]) in has else ids[::-1]
        G+=[(q[0],q[k],q[k+1]) for k in range(1,len(q)-1)]
    P=np.array(P); G=np.array(G); mv=np.arange(len(P))>=len(V); P[mv]=proj(P[mv]); u,x=np.unique(G,return_inverse=True)
    return P[u],x.reshape(-1,3),np.arange(len(G))>=n0

def tidy(F,m,least):
    """面の塗り分けから、小さな飛び地と小さな穴をなくす"""
    e=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1); o=np.lexsort(e.T); e=e[o]; i=np.tile(np.arange(len(F)),3)[o]; k=np.where((e[1:]==e[:-1]).all(1))[0]; a,b=i[k],i[k+1]; m=m.copy()
    for want in (False,True):
        s=(m[a]==m[b]); _,c=connected_components(coo_matrix((np.ones(s.sum()),(a[s],b[s])),shape=(len(F),)*2),directed=False); n=np.bincount(c)[c]; m[(m==want)&(n<least)]=not want
    return m

def joints(V,F,C,seg,d=4.3):
    """線の継ぎ目(線の端が別の線に触れる所)を、小さな球で切り取って黒で丸く埋める"""
    X=[]
    for i,(q,w) in enumerate(seg):
        for e in (0,-1):
            if w[e]<1.5: continue
            l=min((np.linalg.norm(o-q[e],axis=1).min() for j,(o,_) in enumerate(seg) if j!=i),default=99)
            if l<4 and all(np.linalg.norm(q[e]-x)>3 for x in X): X.append(q[e])
    _,first,w=np.unique(np.round(V,3),axis=0,return_index=True,return_inverse=True); V=V[first]; F=w.ravel()[F]; k=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]); F,C=F[k],C[k]   # 同じ位置の点をまとめる
    for x in X:
        g=np.linalg.norm(V-x,axis=1)-d; g[np.abs(g)<1.1]=0; s=np.sign(g); a=(s[F].min(1)<0)&(s[F].max(1)>0); P=list(V); E={}; NF=[]; NC=[]
        def cut(a,b):
            e=(min(a,b),max(a,b))
            if e not in E: t=g[e[0]]/(g[e[0]]-g[e[1]]); P.append(V[e[0]]+(V[e[1]]-V[e[0]])*t); E[e]=len(P)-1
            return E[e]
        for f,c in zip(F[a].tolist(),C[a]):
            sg=[s[i] for i in f]
            if 0 in sg:                                             # 頂点を通る切り方: 2つに分かれる
                i=sg.index(0); f=f[i:]+f[:i]; m=cut(f[1],f[2]); T=[[f[0],f[1],m],[f[0],m,f[2]]]; I=[s[f[1]]<0,s[f[2]]<0]
            else:
                i=next(i for i in range(3) if sg[i]!=sg[i-1] and sg[i]!=sg[(i+1)%3]); f=f[i:]+f[:i]; p,q=cut(f[0],f[1]),cut(f[0],f[2]); n=s[f[0]]<0; T=[[f[0],p,q],[p,f[1],f[2]],[p,f[2],q]]; I=[n,not n,not n]
            NF+=T; NC+=['ink' if j else c for j in I]
        C=C.copy(); C[(s[F].max(1)<=0)&(s[F].min(1)<0)]='ink'
        F=np.r_[F[~a],np.array(NF,int).reshape(-1,3)]; C=np.r_[C[~a],np.array(NC,object)]; V=np.array(P)
    print('  継ぎ目を丸く埋めた数',len(X)); return V,F,C

def unfold(V,F,step=1.6,rounds=4,lock=()):
    """張り替えで直らない折れ返りを、まわりの頂点を少しだけ動かしてほどく。lock=動かさない頂点の番号"""
    lock=set(np.asarray(lock,int).tolist())
    V=np.array(V,float); rng=np.random.default_rng(0); e=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; fi=np.tile(np.arange(len(F)),3)
    _,ii,c=np.unique(np.sort(e,1),axis=0,return_inverse=True,return_counts=True); o=np.argsort(ii.ravel(),kind='stable'); st=np.r_[0,np.cumsum(c)][:-1][c==2]; A,B=fi[o[st]],fi[o[st+1]]
    def cs(V,k):
        n=lambda f:(lambda m:m/(np.linalg.norm(m,axis=1,keepdims=True)+1e-12))(np.cross(V[F[f][:,1]]-V[F[f][:,0]],V[F[f][:,2]]-V[F[f][:,0]])); return (n(A[k])*n(B[k])).sum(1)
    for _ in range(rounds):
        bad=np.flatnonzero(cs(V,slice(None))<-.7)
        for b in bad:
            for v in np.unique(np.r_[F[A[b]],F[B[b]]]):
                if v in lock: continue
                k=np.flatnonzero((F[A]==v).any(1)|(F[B]==v).any(1)); best=cs(V,k).min(); p0=V[v].copy(); keep=p0
                for d in rng.normal(size=(200,3)):
                    V[v]=p0+d/np.linalg.norm(d)*step*rng.random(); q=cs(V,k).min()
                    if q>best+.02: best,keep=q,V[v].copy()
                V[v]=keep
    return V
def mend(V,F,C,ref,low=.145,rounds=12,reach=3.2):
    """折れ返った面と極細の三角形を、辺の張り替えと短い辺の縮約で直す。
    ref=位置から表面の外向き法線を返す関数。線を細らせる縮約と、目に見える大きさの色の変化は行わない"""
    V=np.array(V,float); F=F.copy(); C=C.copy()
    c=V[F].mean(1); sg=np.sign((np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])*ref(c)).sum()); F=F if sg>0 else F[:,::-1]
    faces={i:tuple(map(int,f)) for i,f in enumerate(F)}; col=dict(enumerate(C)); at={}
    for i,f in faces.items():
        for v in f: at.setdefault(v,set()).add(i)
    RN=ref(V); RN/=np.linalg.norm(RN,axis=1,keepdims=True)+1e-12
    memo={}
    def geo(f,P=None):
        if P is None and f in memo: return memo[f]
        p=[(P or {}).get(v,V[v]) for v in f]; n=np.cross(p[1]-p[0],p[2]-p[0]); a=np.linalg.norm(n); r=RN[list(f)].sum(0); r/=np.linalg.norm(r)+1e-12
        t=n/(a+1e-12),a/2,3.4641*a*np.sign(n@r-.1*a)/(sum(((p[k]-p[k-1])**2).sum() for k in range(3))+1e-12)
        if P is None: memo[f]=t
        return t
    def score(fs,P=None): return min((geo(f,P)[2] for f in fs),default=1)
    def folded(i):                                                  # 隣の面と折れ重なっているか
        n=geo(faces[i])[0]
        return any(len(set(faces[j])&set(faces[i]))==2 and geo(faces[j])[0]@n<-.4 for v in faces[i] for j in at[v] if j!=i)
    def border(v): return len({col[i] for i in at[v]})>1
    def edge(a,b): return at[a]&at[b]
    def ops(i):
        f=faces[i]
        for k in range(3):
            a,b,o=f[k],f[(k+1)%3],f[(k+2)%3]; e=edge(a,b)
            if len(e)!=2: continue
            j=next(x for x in e if x!=i); p=next(v for v in faces[j] if v not in (a,b))
            # 辺の張り替え: a-b をやめて o-p でつなぐ
            si,sj=geo(faces[i])[1],geo(faces[j])[1]
            if not edge(o,p) and (col[i]==col[j] or min(si,sj)<1.8):
                n=[(a,p,o),(p,b,o)]; cc=col[i] if si>sj else col[j]; yield score(n)-0,score([faces[i],faces[j]]),('flip',(i,j),n,cc)
            # 縮約: 短い辺を1点にまとめる
            l=np.linalg.norm(V[a]-V[b]); na={v for x in at[a] for v in faces[x]}-{a,b}; nb={v for x in at[b] for v in faces[x]}-{a,b}
            if l>reach or len(na&nb)!=2: continue
            ba,bb=border(a),border(b); rim=len({col[x] for x in e})>1
            if ba and bb and not rim and l>1.5: continue            # 線の両側をくっつけない
            ring=(at[a]|at[b])-e; old=score([faces[x] for x in at[a]|at[b]])
            for q in ([V[a]] if ba and not bb else [V[b]] if bb and not ba else [V[a],V[b],(V[a]+V[b])/2]):
                yield score([faces[x] for x in ring],{a:q,b:q}),old,('join',a,b,q,e,ring)
    done=0
    for _ in range(rounds):
        bad=sorted((i for i in faces if geo(faces[i])[2]<low or folded(i)),key=lambda i:geo(faces[i])[2]); hit=0
        for i in bad:
            if i not in faces or not (geo(faces[i])[2]<low or folded(i)): continue
            best=max((o for o in ops(i) if o[0]>o[1]+.01),key=lambda o:o[0],default=None)
            if best is None: continue
            t=best[2]; hit+=1
            if t[0]=='flip':
                for x,n in zip(t[1],t[2]):
                    for v in faces[x]: at[v].discard(x)
                for x,n in zip(t[1],t[2]):
                    faces[x]=n; col[x]=t[3]
                    for v in n: at[v].add(x)
            else:
                _,a,b,q,e,ring=t
                for x in list(e):
                    for v in faces[x]: at[v].discard(x)
                    del faces[x],col[x]
                for x in list(at[b]): faces[x]=tuple(a if v==b else v for v in faces[x]); at[a].add(x)
                at[b]=set(); V[a]=q; memo.clear()
        done+=hit
        if not hit: break
    left=sum(geo(f)[2]<low or folded(i) for i,f in faces.items()); print('  傷の修正',done,'か所  残り',left)
    k=sorted(faces); F=np.array([faces[i] for i in k]); return V,F if sg>0 else F[:,::-1],np.array([col[i] for i in k],object)
