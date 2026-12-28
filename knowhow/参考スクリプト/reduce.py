"""色の境目と開いたふちを保ったまま、面を間引く。頂点は動かさず、隣の頂点へ寄せてまとめる"""
import numpy as np, heapq
def reduce(V,F,C,tol,longest=60.,keep=()):
    """tol=許すずれ(寸法表の単位) longest=辺の長さの上限 keep=動かさない頂点。戻り値: V,F,C"""
    F=[list(map(int,f)) for f in F]; C=list(C); vf=[set() for _ in V]; keep=set(map(int,keep))
    for i,f in enumerate(F):
        for v in f: vf[v].add(i)
    nrm=lambda a,b,c:np.array(((b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]),(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]),(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])))
    edge={}
    for i,f in enumerate(F):
        for k in range(3): edge.setdefault(frozenset((f[k],f[k-2])),[]).append(i)
    hard={e for e,l in edge.items() if len(l)!=2 or C[l[0]]!=C[l[1]]}
    # 各頂点が覚えておく平面: まわりの面 + 色の境目では境目を横切る向きの面
    Q=np.zeros((len(V),4,4)); W=np.zeros(len(V))
    for i,f in enumerate(F):
        n=nrm(*V[f]); a=np.linalg.norm(n)
        if a<1e-9: continue
        n/=a; p=np.r_[n,-n@V[f[0]]]; K=np.outer(p,p)*a
        for v in f: Q[v]+=K; W[v]+=a
    for e in hard:
        a,b=tuple(e); d=V[b]-V[a]; n=nrm(*V[F[edge[e][0]]]); m=np.cross(d,n); l=np.linalg.norm(m)
        if l<1e-9: continue
        m/=l; p=np.r_[m,-m@V[a]]; w=(d@d)*3
        for v in (a,b): Q[v]+=np.outer(p,p)*w
    hn=[set() for _ in V]
    for e in hard:
        a,b=tuple(e); hn[a].add(b); hn[b].add(a)
    ver=np.zeros(len(V),int); heap=[]
    def cost(a,b):                                                  # aをbへ寄せる
        p=np.r_[V[b],1.]; return max(p@(Q[a])@p,0)/(W[a]+1e-9)
    def push(a):
        if a in keep: return
        s=hn[a]
        if s and len(s)!=2: return
        for b in (s if s else {v for i in vf[a] for v in F[i]}-{a}):
            c=cost(a,b)
            if c<tol*tol: heapq.heappush(heap,(c+1e-4*((V[a]-V[b])**2).sum()*tol*tol,a,b,ver[a],ver[b]))
    for v in range(len(V)):
        if vf[v]: push(v)
    def shape(P):                                                   # 三角形の整い具合(正三角形=1)
        n=np.linalg.norm(nrm(*P)); return 3.4641*n/(sum(((P[i]-P[i-1])**2).sum() for i in range(3))+1e-9)
    while heap:
        _,a,b,x,y=heapq.heappop(heap)
        if ver[a]!=x or ver[b]!=y or not vf[a] or not vf[b]: continue
        sh=vf[a]&vf[b]; na={v for i in vf[a] for v in F[i]}-{a}; nb={v for i in vf[b] for v in F[i]}-{b}
        if len(na&nb)!=len(sh) or len(sh) not in (1,2) or len(na|nb)<6: continue
        if hn[a] and (b not in hn[a] or len(hn[a]&hn[b])): continue
        ok=True; rest=vf[a]-sh
        for i in rest:
            P=V[F[i]]; R=P.copy(); R[F[i].index(a)]=V[b]; n0,n1=nrm(*P),nrm(*R); l0,l1=np.linalg.norm(n0),np.linalg.norm(n1)
            if l1<1e-6 or (l0>1e-6 and n0@n1<.75*l0*l1) or (shape(R)<.22 and shape(R)<shape(P)*.9): ok=False;break
        if not ok or max((((V[b]-V[v])**2).sum() for v in na-{b}),default=0)>longest**2: continue
        for i in sh:
            for v in F[i]: vf[v].discard(i)
            F[i]=None
        for i in rest: F[i][F[i].index(a)]=b; vf[b].add(i)
        vf[a]=set(); Q[b]+=Q[a]; W[b]+=W[a]
        if hn[a]:
            for v in hn[a]:
                hn[v].discard(a)
                if v!=b: hn[v].add(b); hn[b].add(v)
            hn[a]=set()
        for v in {b}|na: ver[v]+=1
        for v in {b}|na: push(v)
    k=[i for i,f in enumerate(F) if f is not None]; F=np.array([F[i] for i in k]); C=np.array([C[i] for i in k],object); u,x=np.unique(F,return_inverse=True); return V[u],x.reshape(-1,3),C
def halves(V,F,C,tol,**k):
    """左右対称の形は、片側だけ間引いて鏡に写す"""
    x=V[F][...,0]; V=np.where(np.abs(V[:,:1])<1e-6,V*[0,1,1],V); x=V[F][...,0]
    if ((x.max(1)>1e-6)&(x.min(1)<-1e-6)).any(): return reduce(V,F,C,tol,**k)
    s=x.max(1)<=1e-6; u,i=np.unique(F[s],return_inverse=True); v,f,c=reduce(V[u],i.reshape(-1,3),C[s],tol,**k); m=np.abs(v[:,0])<1e-9; mp=np.where(m,np.arange(len(v)),0); mp[~m]=len(v)+np.arange((~m).sum())
    return np.r_[v,v[~m]*[-1,1,1]],np.r_[f,mp[f][:,::-1]],np.r_[c,c]
def edges(F):
    d={}
    for i,(a,b,c) in enumerate(np.asarray(F).tolist()):
        for e in ((a,b),(b,c),(c,a)): d.setdefault(e,[]).append(i)
    return d
def patch(V,F):
    """面を張ったときに残る小さな穴をふさぐ。3面以上が集まる辺は、まわりごと外して張り直す"""
    F=[tuple(f) for f in np.asarray(F).tolist()]; V=list(V)
    for _ in range(12):
        d=edges(F); bad={i for e,l in d.items() if len(l)>1 or len(l)+len(d.get(e[::-1],[]))>2 for i in l}
        if bad: F=[f for i,f in enumerate(F) if i not in bad]; d=edges(F)
        nx={}
        for a,b in d:
            if (b,a) not in d: nx.setdefault(b,[]).append(a)        # 穴の側から見た向き
        if not nx: break
        loops=[]
        while nx:
            s=next(iter(nx)); l=[s]
            while True:
                if l[-1] not in nx: break
                c=nx[l[-1]].pop()
                if not nx[l[-1]]: del nx[l[-1]]
                if c in l: k=l.index(c); loops.append(l[k:]); l=l[:k+1]
                else: l.append(c)
                if len(l)==1 and l[0] not in nx: break
        add=[]; has=set(d)
        for l in loops:
            l=l[:]
            while len(l)>=3:                                        # 一番短い対角線から切り取る
                n=len(l); best=None
                for i in range(n):
                    a,b,c=l[i-1],l[i],l[(i+1)%n]
                    if n>3 and ((a,c) in has or (c,a) in has): continue
                    q=((V[a]-V[c])**2).sum()
                    if best is None or q<best[0]: best=(q,i)
                if best is None:                                    # 対角線が使えないときは、中心に点を足して扇形に張る
                    o=len(V); V.append(np.mean([V[k] for k in l],0)); add+=[(l[i-1],l[i],o) for i in range(n)]; break
                i=best[1]; a,b,c=l[i-1],l[i],l[(i+1)%n]; add.append((a,b,c)); has|={(a,b),(b,c),(c,a)}
                if n==3: break
                l.pop(i)
        F+=add
    return np.array(V),np.array(F)

def ankle_wall(V,F,C):
    """足環の内壁を張り直す。上端と下端をまっすぐ結ぶと、くびれで外側へ突き抜けるので、外側の輪を縮めた輪を間に足す。
    V=32点の輪を下から順に並べたもの。戻り値: V,F,C,元の内壁の面(True)"""
    m=len(V)//32; w=F//32; k=(w.min(1)==0)&(w.max(1)==m-1); assert k.sum()==64 and len(V)==m*32
    X=[]
    for i in (4,7,10): q=V[i*32:i*32+32]; e=(q-q.mean(0))*[1,0,1]; X.append(q-e/np.linalg.norm(e,axis=1,keepdims=True)*6)
    ids=[np.arange(32)]+[len(V)+32*i+np.arange(32) for i in range(3)]+[(m-1)*32+np.arange(32)]; G=[]
    for a,b in zip(ids,ids[1:]): a1,b1=np.roll(a,-1),np.roll(b,-1); G+=[np.c_[a,b1,a1],np.c_[a,b,b1]]
    G=np.concatenate(G); G=G if not set(edges(G))&set(edges(F[~k])) else G[:,::-1]   # 外側の面と表裏を揃える
    return np.r_[V,np.concatenate(X)],np.r_[F[~k],G],np.r_[C[~k],np.full(len(G),'ink',object)],k

def symmetrize(V,F,C,snap=1.):
    """中央(x=0)の面で切り、左半分(x<=0)を鏡に写して左右対称にする。Vの4列目以降は表情の動き(3列ずつ)。
    中央のすぐ近く(snap以内)の点は、切り口に細い面ができないよう中央へ寄せる"""
    V=np.array(V,float); F=np.asarray(F); n=V.shape[1]; ix=np.arange(0,n,3); e=np.unique(np.sort(np.r_[F[:,:2],F[:,1:],F[:,[2,0]]],1),axis=0); x=V[:,0]
    cr=e[x[e[:,0]]*x[e[:,1]]<0]; m=np.zeros(len(V),bool); m[cr.ravel()]=True; m=(m&(np.abs(x)<snap))|(np.abs(x)<1e-6); V[np.ix_(m,ix)]=0; s=np.sign(V[:,0]).astype(int)
    P=list(V); new={}; G=[]; D=[]
    def cut(a,b):
        k=(min(a,b),max(a,b))
        if k not in new: t=V[k[0],0]/(V[k[0],0]-V[k[1],0]); q=V[k[0]]+(V[k[1]]-V[k[0]])*t; q[ix]=0; new[k]=len(P); P.append(q)
        return new[k]
    for f,c in zip(F.tolist(),C):
        w=s[f]
        if (w>=0).all(): continue
        if (w<=0).all(): G.append(f); D.append(c); continue
        l=[]
        for a,b in zip(f,f[1:]+f[:1]):
            if s[a]<=0: l.append(a)
            if s[a]*s[b]<0: l.append(cut(a,b))
        for i in range(1,len(l)-1): G.append([l[0],l[i],l[i+1]]); D.append(c)
    P=np.array(P); u,g=np.unique(np.array(G),return_inverse=True); v=P[u]; g=g.reshape(-1,3); mid=v[:,0]==0; mp=np.where(mid,np.arange(len(v)),0); mp[~mid]=len(v)+np.arange((~mid).sum()); fl=np.ones(n); fl[ix]=-1
    return np.r_[v,v[~mid]*fl],np.r_[g,mp[g][:,::-1]],np.r_[np.array(D,object),np.array(D,object)]

def folds(V,F,lim=-.3):
    """鋭く折れ返った辺(両側の面の向きがほぼ逆)の中点"""
    N=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12; e=edges(F)
    return np.array([(V[a]+V[b])/2 for (a,b),q in e.items() if a<b and (b,a) in e and N[q[0]]@N[e[b,a][0]]<lim]).reshape(-1,3)
def better_half(V,F,C):
    """折れ返りの少ない側を残して左右対称にする"""
    x=folds(V,F)[:,0]; return symmetrize(V*[-1,1,1],F[:,::-1],C) if (x>0).sum()<(x<0).sum() else symmetrize(V,F,C)

def untangle(V,F,proj,rounds=12):
    """折れ返った所のまわりの点だけ、隣の点の平均へ寄せて表面に戻す(中央の点は動かさない)"""
    V=V.copy(); nb=[set() for _ in V]
    for f in F.tolist():
        for a in f: nb[a].update(f)
    for i in range(rounds):
        x=folds(V,F,.0)
        if not len(x): break
        k=np.array([v for v in range(len(V)) if V[v,0]!=0 and ((x-V[v])**2).sum(1).min()<(7+i)**2])
        if not len(k): break
        V[k]=proj(np.array([V[list(nb[v]-{v})].mean(0) for v in k])*.6+V[k]*.4)
    print('  折れ返りをならした回数',i); return V
def hollow(V,F,C,width,depth=None,only=None,run=12.,color='cream',line='ink',step=6.):
    """線の色で塗りつぶされた広い面(布の内側)を、縁から width の幅だけ線として残し、奥を color にする。
    距離で分けるので、幅が width の2倍より細い線はそのまま残る。color='near'なら、いちばん大きいひと続きの面だけを対象にして、奥は近い方の縁の外側の色の影色(名前に _shade を付けたもの)で塗り分ける。
    width は、縁の外側の色ごとの幅の辞書でもよい。
    depth(点)=奥の点を動かす量(3成分)。線の奥の run の幅でなめらかに効かせる(くぼませて、首や太ももの輪郭線が埋もれないようにする)
    only(点)=対象にする範囲の式(境目からの距離。正の側だけ奥の色にする)"""
    V=np.asarray(V,float); F=np.asarray(F); C=np.asarray(C,object)
    e={}; near_=color=='near'
    for i in range(len(F)):
        for a,b in zip(F[i],np.roll(F[i],-1)): e.setdefault((min(a,b),max(a,b)),[]).append(i)
    if near_:                                                       # 帯の境目の細い線は別のかたまりなので、いったん別の名前にして外しておく
        left=set(np.where(C==line)[0].tolist()); best=[]
        nb={i:[] for i in left}
        for l in e.values():
            q=[i for i in l if i in left]
            for a in q: nb[a]+=[b for b in q if b!=a]
        while left:
            st=[left.pop()]; g=[]
            while st: a=st.pop(); g.append(a); new=[b for b in nb[a] if b in left]; left-=set(new); st+=new
            best=g if len(g)>len(best) else best
        k=C==line; k[best]=False; C=C.copy(); C[k]='_'+line
    rim=[(k,[C[i] for i in l if C[i]!=line]) for k,l in e.items() if len({C[i]==line for i in l})==2]; out=np.array([m[0] for _,m in rim],object); rim=np.array([k for k,_ in rim]); A=V[rim[:,0]]; D=V[rim[:,1]]-A; L2=(D**2).sum(1)+1e-12
    def dist(P,k=slice(None)):
        w=P[:,None]-A[k]; t=np.clip((w*D[k]).sum(2)/L2[k],0,1); return np.sqrt(((w-t[...,None]*D[k])**2).sum(2).min(1))
    wide=max(width.values()) if isinstance(width,dict) else width
    def edge(P):
        """線の内側の端からの距離(正=奥)"""
        return np.min([dist(P,out==m)-w for m,w in width.items()],0) if isinstance(width,dict) else dist(P)-width
    def cut(V,F,C,d,sel):
        """dの符号が変わる所で、selの色の面を割る。境目のすぐ近くの点は境目の上とみなす(極細の面を作らない)"""
        f=F[np.isin(C,sel)]; k=np.unique(np.sort(np.r_[f[:,:2],f[:,1:],f[:,[2,0]]],1),axis=0); d=d.copy()
        for a,b in k:
            if d[a]*d[b]<0:
                t=d[a]/(d[a]-d[b])
                if t<.2: d[a]=0
                elif t>.8: d[b]=0
        at={(int(a),int(b)):d[a]/(d[a]-d[b]) for a,b in k if d[a]*d[b]<0}; n=len(V); V,F,C=split(V,F,C,at); return V,F,C,np.r_[d,np.zeros(len(V)-n)]
    def split(V,F,C,at):
        """at={(小さい番号,大きい番号):割合}の辺に点を入れ、両側の面を割る"""
        n=len(V); K=list(at); idx={k:n+i for i,k in enumerate(K)}
        if K: k=np.array(K); t=np.array([at[q] for q in K])[:,None]; V=np.r_[V,V[k[:,0]]*(1-t)+V[k[:,1]]*t]
        G=[];H=[]
        for f,c in zip(F.tolist(),C):
            m=[idx.get((min(a,b),max(a,b))) for a,b in zip(f,f[1:]+f[:1])]; s=sum(x is not None for x in m)
            if s==0: g=[f]
            elif s==3: g=[[f[0],m[0],m[2]],[m[0],f[1],m[1]],[m[2],m[1],f[2]],m]
            elif s==1: r=[i for i in range(3) if m[i] is not None][0]; a,b,d=f[r],f[(r+1)%3],f[(r+2)%3]; g=[[a,m[r],d],[m[r],b,d]]
            else:
                r=[i for i in range(3) if m[i] is None][0]; a,b,d=f[r],f[(r+1)%3],f[(r+2)%3]; p,q=m[(r+1)%3],m[(r+2)%3]     # a-bは割らない辺、pはb-d、qはd-aの上
                g=[[q,p,d]]+([[a,b,p],[a,p,q]] if ((V[a]-V[p])**2).sum()<((V[b]-V[q])**2).sum() else [[a,b,q],[b,p,q]])
            G+=g; H+=[c]*len(g)
        return V,np.array(G),np.array(H,object)
    R=set(map(tuple,np.sort(rim,1).tolist()))
    for _ in range(12):                                             # 縁の近くだけ、距離を正しく測れる細かさまで割る
        f=F[C==line]; k=np.unique(np.sort(np.r_[f[:,:2],f[:,1:],f[:,[2,0]]],1),axis=0); l=np.linalg.norm(V[k[:,0]]-V[k[:,1]],axis=1); k=k[l>step]; l=l[l>step]
        if len(k): c=(V[k[:,0]]+V[k[:,1]])/2; near=dist(c)<wide+l/2+2+(run if depth else 0); near=near if only is None else near|(np.abs(only(c))<run+l/2+2); k=k[near]
        at={tuple(q):.5 for q in k.tolist() if tuple(q) not in R}
        if not at: break
        V,F,C=split(V,F,C,at)
    d=edge(V); d=d if only is None else np.minimum(d,only(V))
    if near_:                                                       # 壁の薄い所では、裏側の縁までの直線距離が近くなる。縁とひと続きでない所は線にしない
        f=F[C==line]; k=np.unique(np.sort(np.r_[f[:,:2],f[:,1:],f[:,[2,0]]],1),axis=0); k=k[(d[k]<0).all(1)]; on=np.zeros(len(V),bool); on[rim.ravel()]=True
        while True:
            m=on[k[:,0]]!=on[k[:,1]]
            if not m.any(): break
            on[k[m].ravel()]=True
        u=np.unique(f); u=u[(d[u]<=0)&~on[u]]; d[u]=1.
    V,F,C,d=cut(V,F,C,d,[line])
    q=(C==line)&(d[F].max(1)>1e-9); C[q]='_in'
    if near_:
        ms=sorted(set(out)); assert len(ms)<3,ms
        ms=ms if len(ms)==2 else ms*2; sh=[m+'_shade' for m in ms]
        if ms[0]==ms[1]: C[q]=sh[0]
        else: g=dist(V,out==ms[0])-dist(V,out==ms[1]); V,F,C,g=cut(V,F,C,g,['_in']); q=C=='_in'; C[q]=np.where(g[F[q]].sum(1)<0,sh[0],sh[1])
        C[C=='_'+line]=line
    else: C[q]=color
    if depth:
        u=np.unique(F[q]); x=edge(V[u]); x=np.clip(x if only is None else np.minimum(x,only(V[u])),0,run)/run; V[u]+=np.asarray(depth(V[u]),float)*x[:,None]
    return V,F,C
