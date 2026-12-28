"""カットごとの表に従って、線を引き続ける/引かない: blender -b -P scripts/108_line_keep.py -- 取り出し先 はじめのコマ 終わりのコマ 表.json
99番→100番のあとに実行し(1カットずつ)、終わったら100番をもう一度かける。やり直すときは99番から
・表の keep の辺: 出る前も出た後も、面が見えている間はずっと同じ太さで引く(線ごとの印 ke=1)
・表の never の辺と、ずっと薄いまま出たり消えたりする線(PALE): カットを通して引かない(太さ w を0にする)
・表にない線: 取り出したまま。手足の重なりの輪郭は丸い面の上を滑るので、引き続けると引っかき傷になる"""
import sys,json,numpy as np; from mathutils import Vector; from mathutils.bvhtree import BVHTree
D,a,b,TB=sys.argv[sys.argv.index('--')+1:][:4]; TB=json.load(open(TB))['cuts'].get(a,dict(keep=[],never=[])); KP={tuple(e) for e in TB['keep']}; NV={tuple(e) for e in TB['never']}; FR=range(int(a),int(b)+1); N=len(FR)
ON=.3                                                                                     # この太さ以上を「出ている」とみなす
PALE=.6                                                                                   # いちばん太いときでもこの太さに届かない薄い線は、カットの8割以上で出ていなければ引かない
SIDE=(3.5,13.)                                                                            # 並んだ別の線がこの間隔(px)にある所には、引き続ける線を足さない(二重線を防ぐ)
STEP,EPS=4.,.004
Z=[]
for f in FR:
    z=dict(np.load(f'{D}/{f:03d}.npz')); s=np.load(f'{D}/s{f:03d}.npz')['w']
    z['s']=s; Z.append(z)
T=Z[0]['T']; TL=T.tolist(); fc={}
for i,t in enumerate(TL):
    for u in range(3): fc.setdefault(tuple(sorted((t[u],t[(u+1)%3]))),i)
def scr(z,p): q=(p-z['C'])@z['R']; h=z['H']; return np.stack([h[0]+z['K']*q[:,0]/-q[:,2],h[1]-z['K']*q[:,1]/-q[:,2]],1)
def tang(S,n):
    o=np.zeros_like(S); i=0
    for k in n:
        if k>1: g=np.gradient(S[i:i+k],axis=0); o[i:i+k]=g/(np.linalg.norm(g,axis=1)[:,None]+1e-9)
        i+=k
    return o
on={}; pale={}
for k,z in enumerate(Z):
    z['e']=[None]*len(z['s']); z['r']=np.zeros(len(z['s'])); i=0
    for m in z['n']:
        q=np.flatnonzero(np.diff(np.r_[0,(z['s'][i:i+m]>ON).astype(int),0]))
        for x,y in zip(q[::2]+i,q[1::2]+i): z['r'][x:y]=np.hypot(*np.diff(z['S'][x:y],axis=0).T).sum()
        i+=m
    for i in np.flatnonzero(z['sa']&(z['L'].repeat(z['n'])==0)):
        w=z['B'][i]; j=int(w.argmin())
        if w[j]>.04: continue
        t=TL[z['F'][i]]; e=tuple(sorted((t[(j+1)%3],t[(j+2)%3]))); z['e'][i]=e
        if z['s'][i]>.1: d=pale.setdefault(e,{}); d[k]=max(d.get(k,0),float(z['s'][i]))
        if z['s'][i]>ON: d=on.setdefault(e,{}); d.setdefault(k,[]).append((float(z['s'][i]),int(z['kk'][i]),int(z['sm'][i]),float(z['r'][i]),float(z['w'][i])))
C=[e for e in on if e in KP]; A=np.array(C,int).reshape(-1,2); nC=len(C)
V=np.stack([z['V'].astype(float) for z in Z]); SP=np.stack([scr(Z[k],V[k]) for k in range(N)])      # コマ×頂点の画面の位置
val=[[x for q in on[e].values() for x in q] for e in C]; mode=lambda v:int(np.bincount(v).argmax())
WT=np.array([np.percentile([x[0] for x in v],60) for v in val]); KK=[mode([x[1] for x in v]) for v in val]; SM=[mode([x[2] for x in v]) for v in val]
ln=np.linalg.norm(SP[:,A[:,0]]-SP[:,A[:,1]],axis=2); cnt=np.array([len(on[e]) for e in C])       # 辺の長さ(コマ×辺)
dr=SP[:,A[:,1]]-SP[:,A[:,0]]; dr/=np.linalg.norm(dr,axis=2)[:,:,None]+1e-9; ks=set(C); keep=np.arange(nC)
DS=NV|{e for e,d in pale.items() if e not in ks and np.percentile(list(d.values()),90)<PALE and len(d)<.8*N}      # 引かない辺
vote={}                                                                                   # 引かない線とひと続きの、浅くて細い辺も引かない(ひと続きの一部だけ残るのを防ぐ)
for z in Z:
    i=0
    for m in z['n']:
        q=np.flatnonzero(np.diff(np.r_[0,(z['sa'][i:i+m]&(z['w'][i:i+m]<.75)).astype(int),0]))
        for x,y in zip(q[::2]+i,q[1::2]+i):
            es=[e for e in z['e'][x:y] if e]; bad=len(es)>0 and sum(e in DS for e in es)>=.4*len(es)
            for e in set(es): vote.setdefault(e,[]).append(bad)
        i+=m
DS|={e for e,v in vote.items() if e not in ks and np.mean(v)>.5 and np.percentile(list(pale.get(e,{0:0}).values()),90)<.75}
smp=[]                                                          # 選んだ辺の上に点を並べ、コマごとに見えているかを調べる
for i in keep:
    m=max(int(np.percentile(ln[:,i],90)/STEP),2)+1
    for u in np.linspace(0,1,m): smp.append((i,u))
I=np.array([s[0] for s in smp],int); U=np.array([s[1] for s in smp]); vis=np.zeros((N,len(I)),bool); own=vis.copy(); PT=V[:,A[I,0]]*(1-U)[None,:,None]+V[:,A[I,1]]*U[None,:,None]
def runs(m,n,on):
    """時間の向き(行)に見て、値が on の区間が n コマより短ければひっくり返す(カットの端にかかる区間は、そのまま)"""
    m=m.copy()
    for j in range(m.shape[1]):
        q=np.flatnonzero(np.diff(np.r_[not on,m[:,j],(not on)].astype(int)))
        for x,y in zip(q[::2],q[1::2]):
            if y-x<n and x>0 and y<len(m): m[x:y,j]=not on
    return m
KS=set(C[i] for i in keep)
for k,z in enumerate(Z):
    bv=BVHTree.FromPolygons(V[k].tolist(),TL); c=z['C']; o=Vector(c); d=PT[k]-c; l=np.linalg.norm(d,axis=1); d/=l[:,None]
    for j in range(len(I)): h=bv.ray_cast(o,Vector(d[j])); vis[k,j]=h[3] is None or h[3]>l[j]-EPS
vis=runs(runs(vis,5,False),5,True)                                                        # 数コマだけの見え隠れをならす
tot=[]
for k,z in enumerate(Z):
    S=scr(z,PT[k]); DR=dr[k][I]; g=np.array([i for i in np.flatnonzero(z['s']>ON) if z['e'][i] not in KS],int); ok=vis[k].copy()
    if len(g):
        Tn=tang(z['S'],z['n'])[g]; v=z['S'][g][None]-S[:,None]; sd=abs(v[:,:,0]*DR[:,None,1]-v[:,:,1]*DR[:,None,0]); al=abs((v*DR[:,None]).sum(2)); par=abs((Tn[None]*DR[:,None]).sum(2)); own[k]=((sd>SIDE[0])&(sd<SIDE[1])&(al<6)&(par>.75)).any(1)
own=runs(runs(own,8,False),6,True)
OUT=('kk','sm','sa','P','S','w','F','B','of')
for k,z in enumerate(Z):
    ok=vis[k]&~own[k]; S=scr(z,PT[k]); add={x:[] for x in OUT}; n=[]; e=np.flatnonzero(np.diff(np.r_[-1,I,-1])); px=0
    for s0,s1 in zip(e[:-1],e[1:]):
        i=I[s0]; q=np.flatnonzero(np.diff(np.r_[0,ok[s0:s1].astype(int),0]))
        for x,y in zip(q[::2]+s0,q[1::2]+s0):
            if y-x<2: continue
            m=y-x; f=fc[C[i]]; t=TL[f]; B=np.zeros((m,3)); B[:,t.index(A[i,0])]=1-U[x:y]; B[:,t.index(A[i,1])]=U[x:y]; px+=np.hypot(*(S[y-1]-S[x]))
            for key,val_ in zip(OUT,(np.full(m,KK[i]),np.full(m,SM[i],np.int8),np.ones(m,bool),PT[k][x:y],S[x:y],np.full(m,WT[i]),np.full(m,f,np.int32),B,np.zeros(m,bool))): add[key].append(val_)
            n.append(m)
    off=np.array([e in DS for e in z['e']]); kn=np.array([e is not None for e in z['e']]); i=0
    for m in z['n']:                                                                      # 薄い線は、ひと続きの半分以上が「引かない」なら全体を引かない(消し残しを防ぐ)
        q=np.flatnonzero(np.diff(np.r_[0,z['sa'][i:i+m].astype(int),0]))
        for x,y in zip(q[::2]+i,q[1::2]+i):
            if z['s'][x:y].max()<PALE and off[x:y].sum()>=max(1,.5*kn[x:y].sum()) or z['s'][x:y].max()<ON and not any(e in ks for e in z['e'][x:y]): off[x:y]=True
        i+=m
    q=np.flatnonzero(kn); sid=np.repeat(np.arange(len(z['n'])),z['n'])                    # 辺からわずかに外れた点は、同じ線のいちばん近い点にそろえる
    if len(q):
        for p in np.flatnonzero(z['sa']&~kn):
            y=q[abs(q-p).argmin()]
            if sid[y]==sid[p] and abs(y-p)<4 and off[y]: off[p]=True
    z['w']=np.where(off,0,z['w']); z['of']=off; o={x:z[x] for x in z if x not in ('s','e','r','t','ke')}
    if n:
        for x in OUT: o[x]=np.concatenate([z[x],*add[x]])
    o['L']=np.r_[z['L'],np.zeros(len(n),int)]; o['ke']=np.r_[np.zeros(len(z['n']),int),np.ones(len(n),int)]; o['n']=np.r_[z['n'],np.array(n,int)]; tot.append(px); np.savez(f'{D}/{FR[k]:03d}.npz',**o)
print('KEEP OK',FR[0],FR[-1],'引き続ける辺',nC,'引かない辺',len(DS),'足した長さ(もとの線との重なりを含む) 平均%.0fpx'%(np.mean(tot) if tot else 0))
