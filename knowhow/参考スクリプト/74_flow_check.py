"""筋肉の線が黒い面になっているか(線の中心の真下の面の色)と、メッシュの傷を調べる。引数: game.npz"""
import sys,numpy as np
from scipy.spatial import cKDTree
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'work/game.npz'); V,F,S=z['V'],z['F'],z['S']; ps=list(z['parts']); pt=z['PT'][F[:,0]]; ink=list(z['mats']).index('ink'); ln=np.load('work/lines.npz'); rng=np.random.default_rng(0); r={}
for i,n in enumerate(ps):
    if n.endswith('_outline') or n.endswith('_L'): continue
    m=pt==i; f=F[m]; v=V[f]; cr=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]); ar=np.linalg.norm(cr,axis=1)/2; l=np.linalg.norm(v-np.roll(v,1,1),axis=2).max(1)
    f=np.unique(np.round(V,3),axis=0,return_inverse=True)[1].ravel()[f]; f0=(f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,0]==f[:,2]); f=np.where(f0[:,None],-1-np.arange(len(f)*3).reshape(-1,3),f)   # 同じ位置の点は1つとみなし、畳まれた面は除く
    e=np.sort(np.r_[f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],1); u,inv,c=np.unique(e,axis=0,return_inverse=True,return_counts=True); N=cr/(2*ar[:,None]+1e-9); o=np.argsort(inv.reshape(-1)); fi=np.tile(np.arange(len(f)),3)[o]; st=np.r_[0,np.cumsum(c)[:-1]][c==2]
    k=(N[fi[st]]*N[fi[st+1]]).sum(1)<-.75                      # 帯の縁の角(約120度)は折れ返りに数えない
    k3=[ln[x] for x in ln.files if x.split('|')[0]==n.split('_')[0]]; k3=[q for q in k3 if not n.endswith('_R') or q[:,0].mean()<0]; t=''
    if k3:
        w=rng.random((len(f),400,2)); w=np.where(w.sum(2,keepdims=True)>1,1-w,w); q=v[:,None,0]+(v[:,1]-v[:,0])[:,None]*w[...,:1]+(v[:,2]-v[:,0])[:,None]*w[...,1:]; T=cKDTree(q.reshape(-1,3))
        a=np.concatenate(k3); j=T.query(a[:,:3],workers=8)[1]//400; hit=S[m][j]==ink; r[n]=hit.mean(); t='線が黒い面 %.0f%%'%(100*hit.mean())
    print(f'{n:12s} {len(f):5d}△ 開いた辺{(c==1).sum()-3*f0.sum():3d} 3面共有{(c>2).sum():2d} 折れ返り{k.sum():3d} 極細{(l**2/(2*ar+1e-9)>15).sum():3d} {t}')
print('線の平均 %.0f%%'%(100*np.mean(list(r.values()))))
