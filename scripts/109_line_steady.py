"""線画の絵のちらつきを、時間の多数決で消す: python 109_line_steady.py 取り出し先(###.npz) 線画の絵 出力先 コマ数 [コマ,コマ…]
体の表面の動きに合わせて前後3コマの線画を今のコマへ重ね、7枚までの真ん中の濃さを採る。1〜2コマだけの出っぱり・ひげ・欠けが消え、体と一緒に動く線は変わらない。
重ねた絵どうしが合わない所(速い回り込みや、手足に隠れる所)は、元の絵のまま使う"""
import sys,os,numpy as np; from PIL import Image; from scipy import ndimage as nd; from concurrent.futures import ProcessPoolExecutor
D,I,O,N=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); FR=[int(x) for x in sys.argv[5].split(',')] if len(sys.argv)>5 else range(1,N+1); RAD=5; CUTPX=45; JOIN=18; TEAR=(1.,2.5)   # となり合う面の動きの差(px): 左の値までは直し、右の値以上なら触らない
ld=lambda f:(lambda z:{k:z[k] for k in ('V','T','C','R','K','H') if k in z.files})(np.load(f'{D}/{f:03d}.npz'))
def scr(z,p): q=(p-z['C'])@z['R']; a,b=z.get('H',(960,540)); return np.stack([a+z['K']*q[:,0]/-q[:,2],b-z['K']*q[:,1]/-q[:,2]],1),-q[:,2]
img=lambda f:1-np.asarray(Image.open(f'{I}/{f:03d}.png').convert('L')).astype(np.float32)/255
def ids(z,S,d,h,w):
    """画素ごとに、いちばん手前の三角形の番号と重心座標(縦横半分の細かさ)"""
    T=z['T']; P=S[T]/2; n=np.ceil(np.maximum.reduce([np.hypot(*(P[:,i]-P[:,j]).T) for i,j in ((0,1),(1,2),(2,0))])*1.5).clip(1,400).astype(int); c=P.mean(1); ok=(d[T].min(1)>0)&(P.max(1)>-4).all(1)&(P[:,:,0].min(1)<w+4)&(P[:,:,1].min(1)<h+4)
    Z=np.full(h*w,np.inf,np.float32); id_=np.full(h*w,-1); B=np.zeros((h*w,3),np.float32)
    for k in np.unique(n[ok]):
        t=np.flatnonzero(ok&(n==k)); i,j=np.meshgrid(np.arange(k+1),np.arange(k+1),indexing='ij'); m=i+j<=k; b=np.stack([i[m],j[m],k-i[m]-j[m]],1)/k
        for q in np.array_split(t,max(1,len(t)*len(b)//2000000+1)):
            p=np.einsum('kc,tcx->tkx',b,P[q]).reshape(-1,2); e=(d[T[q]]@b.T).ravel(); x,y=np.floor(p).astype(int).T; g=np.flatnonzero((x>=0)&(x<w)&(y>=0)&(y<h)); u=y[g]*w+x[g]; o=np.lexsort((e[g],u)); u,g=u[o],g[o]; f=np.r_[True,u[1:]!=u[:-1]]; u,g=u[f],g[f]; r=e[g]<Z[u]; u,g=u[r],g[r]; Z[u]=e[g]; id_[u]=q[g//len(b)]; B[u]=b[g%len(b)]
    return Z.reshape(h,w),id_.reshape(h,w),B.reshape(h,w,3)
def job(f):
    z=ld(f); S,d=scr(z,z['V']); a=img(f); H,Wd=a.shape; h,w=H//2,Wd//2; Z,t,B=ids(z,S,d,h,w)
    # 線の半分は奥の面や背景にはみ出すので、近く(RAD画素)でいちばん手前の面の動きを使う
    r=RAD//2+1; best=Z.copy(); src=np.arange(h*w).reshape(h,w)
    for dy in range(-r,r+1):
        for dx in range(-r,r+1):
            if 0<dy*dy+dx*dx<=r*r+1:
                q=np.roll(Z,(dy,dx),(0,1)); m=q<best*.985; best=np.where(m,q,best); src=np.where(m,np.roll(np.arange(h*w).reshape(h,w),(dy,dx),(0,1)),src)
    ok=np.isfinite(best); T=z['T'][t.ravel()[src]]; b=B.reshape(-1,3)[src]; s0=(S[T]*b[...,None]).sum(2)
    L=[a]; q=np.zeros((h,w)); yy,xx=np.mgrid[:H,:Wd].astype(np.float32)
    def cut(i,j): x,_=scr(ld(i),ld(i)['V'][::7]); y,_=scr(ld(j),ld(j)['V'][::7]); return np.median(np.hypot(*(x-y).T))>CUTPX
    for s in (-1,1):
        for k in (1,2,3):
            g=f+s*k
            if g<1 or g>N or cut(min(g,g-s),max(g,g-s)): break
            y=ld(g); S2,_=scr(y,y['V']); mv=np.where(ok[...,None],(S2[T]*b[...,None]).sum(2)-s0,0); 
            for c in (0,1): q=np.maximum(q,(nd.maximum_filter(np.where(ok,mv[...,c],-1e9),9)-nd.minimum_filter(np.where(ok,mv[...,c],1e9),9))*ok/k)
            mv=np.stack([nd.zoom(mv[...,c],2,order=0)[:H,:Wd] for c in (0,1)],-1); L.append(nd.map_coordinates(img(g),[yy+mv[...,1],xx+mv[...,0]],order=1))
    L=np.stack(L)
    if len(L)<3: o=a
    else:
        m=np.median(L,0); act=nd.binary_dilation(nd.zoom(ok,2,order=0)[:H,:Wd],iterations=1)
        # 前後が今のコマと食い違う広さを見る: 小さな塊の違いだけを直し、広く違う所は元のまま
        w_=np.clip((.16-nd.uniform_filter(abs(m-a),25))/.06,0,1)*act*nd.zoom(nd.gaussian_filter(np.clip((TEAR[1]-nd.maximum_filter(q,5))/(TEAR[1]-TEAR[0]),0,1),1.5),2,order=1)[:H,:Wd]; o=a+(m-a)*w_
    o=np.minimum(o,nd.maximum_filter(a,5))                                               # 元の線から離れた所には足さない
    l,n=nd.label(a-o>.2,np.ones((3,3))); keep=np.zeros_like(a)                              # 多数決で線が短く切れた所(両側に線が残る)は、元の線に戻す
    for i,s in enumerate(nd.find_objects(l),1):
        if max(s[0].stop-s[0].start,s[1].stop-s[1].start)>JOIN: continue
        q=tuple(slice(max(v.start-5,0),v.stop+5) for v in s); mm=nd.binary_dilation(l[q]==i,np.ones((3,3)),1)
        if nd.label(nd.binary_dilation(mm,np.ones((3,3)),2)&~mm&(o[q]>.5),np.ones((3,3)))[1]>=2: keep[q]=np.maximum(keep[q],nd.binary_dilation(mm,iterations=2))
    o=np.where(keep>0,np.maximum(o,a),o)
    Image.fromarray(((1-o)*255).round().clip(0,255).astype(np.uint8)).save(f'{O}/{f:03d}.png'); return f,float(abs(o-a).sum()),float((abs(m-a)*(1-w_)).sum()) if len(L)>=3 else 0.
if __name__=='__main__':
    os.makedirs(O,exist_ok=True)
    with ProcessPoolExecutor(14) as ex: R=list(ex.map(job,FR))
    print('STEADY OK',len(R),'コマ 直した量 平均%.0f画素 見送った量 平均%.0f画素'%(np.mean([r[1] for r in R]),np.mean([r[2] for r in R])))
