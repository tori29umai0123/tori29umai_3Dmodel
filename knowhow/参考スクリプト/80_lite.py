"""軽いゲーム用モデル。頭・身体・装飾品の3つに分け、それぞれを1つの塊として張り直す。
・胴/腕/手/脚/足/爪は形の式の段階で溶け合わせて1つながりにする ・輪郭線の裏返した殻は作らない ・頭の部品と装飾品は部品ごとに、単品で見ても穴のない閉じた塊にする(まぶたと口の奥は、閉じた/開いた表情のときに塊になる)
先に 70_game.py を実行しておくこと(装飾品は work/game.npz の形から作る)"""
import re
src=open('scripts/70_game.py').read(); exec(src[:src.index("put2('claws'")])          # 形の式と筋肉の線の準備
fp=open('scripts/flow_parts.py').read(); exec(fp[:fp.index('with ThreadPoolExecutor')])
import reduce as RD
M.HIND=False                                                      # 後ろの指と爪は、張ったあとで 111_claws.py が付ける(ここで付けると全身の面の並びが変わる)
log('準備')
TOL=float(os.environ.get('TOL','2.4'))                            # 間引きで許すずれ(単位は寸法表と同じ。身長が約1200)
fl=lambda p:(-np.abs(p[0]),p[1],p[2])
PELVIS=[(604,-94,94,80,-72),(655,-106,106,80,-80),(705,-126,126,82,-88),(745,-143,143,79,-90),(785,-134,134,62,-74)]   # 腰布に隠れる腰(高さ, 左, 右, 前, 後ろ)。胴と両脚をつなぐ
ankle=lambda p:M.cap(p,(-98,1015,-26),(-98,1145,-24),ANK,ANK)                   # 足環に隠れる足首(元の形は針のように細い)
ANK=27.
def f_glute(p): return M.ell(p,(-57,727,-42),(65,60,54))                         # 大殿筋の丸み(左右が中央で接して、割れ目になる)
GROOVES=(([(-104,683),(-78,709),(-48,742),(-14,768)],4.,10.),([(-60,764),(-47,787),(-42,812),(-44,836)],3.,9.))   # 正面のゆるい溝: 鼠径部のV字と、内転筋の付け根。(点(x,高さ), 深さ, 幅)
def groove(q):
    """正面から見て線の近くを、なだらかにへこませる量"""
    o=0.
    for P_,d,s in GROOVES:
        m=1e9
        for (ax,ay),(bx,by) in zip(P_,P_[1:]): t_=np.clip(((q[0]-ax)*(bx-ax)+(q[1]-ay)*(by-ay))/((bx-ax)**2+(by-ay)**2),0,1); m=np.minimum(m,(q[0]-ax-t_*(bx-ax))**2+(q[1]-ay-t_*(by-ay))**2)
        o=o+d*np.exp(-m/s**2)
    return o*np.clip(q[2]/25,0,1)
def f_body(p):
    q=fl(p); a=M.smin(M.f_torso(p),M.f_arm(q),8.); a=M.smin(a,M.smin(M.loft(p,PELVIS,2.2,10),M.f_leg(q),14.),10.); a=M.smin(a,f_glute(q),7.)+groove(q); a=M.smin(a,ankle(q),6.); a=M.smin(a,M.f_hand(q),4.); a=M.smin(a,M.f_foot(q),4.); return np.minimum(a,M.f_claws(q)+1.)
def f_top(p): return M.smin(M.f_head(p),M.f_comb(p),2.)
def sparse_mesh(f,lo,hi,h,inset,B=24):
    """表面の近くの区画だけ計算して、細かい表面を作る(左半分を計算して写す)"""
    from skimage import measure
    n=[int(np.ceil((hi[i]-lo[i])/h/B)) for i in range(3)]; G=[lo[i]+h*np.arange(n[i]*B+1) for i in range(3)]; v=np.empty([len(g) for g in G],np.float32); r=h*B*.87+10
    c=np.stack(np.meshgrid(*[lo[i]+h*B*(np.arange(n[i])+.5) for i in range(3)],indexing='ij'),-1); 
    sub=np.stack(np.meshgrid(*[(np.arange(3)-1)*h*B/3]*3,indexing='ij'),-1).reshape(-1,3); q=c[...,None,:]+sub; w=f(tuple(np.moveaxis(q,-1,0)))+inset; near=(np.abs(w).min(-1)<h*B*.5+8)|((w>0).any(-1)&(w<0).any(-1))
    def one(ix):
        s=[slice(i*B,(i+1)*B+1) for i in ix]; v[tuple(s)]=f(tuple(np.meshgrid(*[G[k][s[k]] for k in range(3)],indexing='ij')))+inset
    for ix in np.argwhere(~near): v[tuple(slice(i*B,(i+1)*B+1) for i in ix)]=w[tuple(ix)].mean()
    with ThreadPoolExecutor(3) as ex: list(ex.map(one,np.argwhere(near)))
    V,F,_,_=measure.marching_cubes(v,0.,spacing=(h,)*3); V=V+np.array(lo); V,F=RT.biggest(*weld(V,F[:,::-1],h*.45)); return V,F
# ---- 粗く張る版の flow: 場所ごとの細かさ dens(P) を掛ける ----
fs_=inspect.getsource(RT.flow) if 'inspect' in globals() else __import__('inspect').getsource(RT.flow)
i,j=fs_.index("    # 等距離線の間に残った"),fs_.index("    full=lambda")
fs_=fs_[:i]+"""    q=V if not sym else V[V[:,0]<=0]; a=cKDTree(S).query(q,workers=3)[0]; sp=np.interp(cKDTree(dense).query(q,workers=3)[0]/dens(q),[o[0] for o in offs],[o[1] for o in offs])*dens(q)
    for _ in range(9000):                                           # 一番遠い所へ順に足す
        k=(a/sp).argmax()
        if a[k]<.95*sp[k]: break
        S=np.r_[S,q[k][None]]; R=np.r_[R,sp[k]]; K=np.r_[K,2]; a=np.minimum(a,np.linalg.norm(q-q[k],axis=1))
"""+fs_[j:]
fs_=fs_.replace("D=cKDTree(dense).query(V,workers=8)[0]","D=cKDTree(dense).query(V,workers=3)[0]/dens(V)").replace("push(resample(P,sp,3),sp,1 if j==0 else 2,.72)","dn=float(np.median(dens(P))); push(resample(P,sp*dn,3),sp*dn,1 if j==0 else 2,.72)").replace("def flow(","def flow2(").replace("relax=3","relax=3,dens=None")
exec(fs_,RT.__dict__)
us=__import__('inspect').getsource(RT.unzip); assert us.count("    nb={}\n")==1
exec(us.replace("def unzip(","def unzip2(").replace("    nb={}\n","    ink={e for e in ink if e in de and e[::-1] in de}\n    nb={}\n",1),RT.__dict__)
def build(f,V,F,feats,s,offs,dens,mark):
    V0,F0,pa=RT.flow2(f,V,F,-L,feats,s,offs,True,dens=dens); V0,F0=RD.patch(V0,F0); F0=M.orient(V0,F0)
    e,n_=np.unique(np.sort(np.r_[F0[:,[0,1]],F0[:,[1,2]],F0[:,[2,0]]],1),axis=0,return_counts=True); print('  張った直後 面',len(F0),'開いた辺',(n_!=2).sum(),V0[e[n_!=2].ravel()].round().astype(int).tolist()[:12])
    c=V0.mean(0); fl_=(np.cross(V0[F0[:,0]]-c,V0[F0[:,1]]-c)*(V0[F0[:,2]]-c)).sum()<0; G=F0[:,::-1] if fl_ else F0
    V2,F2,st=RT.unzip2(V0,G,pa,lambda P_:RT.project(f,P_,-L,3)); F2=F2[:,::-1] if fl_ else F2; C=np.full(len(F2),'skin',object); mark(V2[F2].mean(1),C); C[st]='ink'; return V2,F2,C
ln=lambda P_:np.linalg.norm(np.diff(P_,axis=0),axis=1).sum()
HTOL=float(os.environ.get('HTOL','.6')); ATOL=float(os.environ.get('ATOL','2.')); OUTF=os.environ.get('OUTF','work/lite.npz'); DH=float(os.environ.get('DH','.6'))
low={}
# ---------- 身体 ----------
def dens_body(P_):
    x,y=np.abs(P_[:,0]),P_[:,1]; hand=np.clip((y-655)/40,0,1)*np.clip((x-250)/30,0,1); foot=np.clip((y-1120)/40,0,1); return 1-DH*hand-.4*foot
def full_mesh(f,lo,hi,h):
    n=int(np.ceil(-lo[0]/h)); return sparse_mesh(f,(-n*h,lo[1],lo[2]),(n*h,hi[1],hi[2]),h,L)
def cached(name,make):
    """細かい表面は計算に時間がかかるので、形の式を書いたファイルが変わらない限り使い回す"""
    import hashlib; h=hashlib.md5(b''.join(open('scripts/'+n,'rb').read() for n in ('10_model.py','muscles.py'))+re.search(r'ankle=.*?\ndef sparse',open('scripts/80_lite.py').read(),re.S)[0].encode()).hexdigest()[:10]; p=f'work/lite_{name}_{h}.npz'
    if not os.path.exists(p): V,F=make(); q=f'{p}.{os.getpid()}.npz'; np.savez(q,V=V,F=F); os.replace(q,p)
    z=np.load(p); return z['V'],z['F']
V,F=cached('body',lambda:full_mesh(f_body,(-430,285.2,-160.1),(430,1262,160),1.6)); log('身体の細かい表面',len(F))
# 腹筋の線はベルトの所で途切れるので、見えている所は元のまま、ベルトの下へ軽く伸ばして自然に消す。ほかは鼠径部・内転筋・お尻の境目だけ。(向き, 点, 太さ, 筆の抜け方)
# 向き: f=正面 b=背面 → 点は(x,高さ)   s=真横 → 点は(奥行き,高さ)。左側だけ書き、反対側は鏡に写す
HIPS=(('f',[(0,513),(0,560),(0,618),(0,645),(0,672)],7.5,(0,1)),                    # 白線
      ('f',[(-49,593),(-55.5,600),(-56,609),(-54,624),(-49,642),(-41,658)],7.5,(0,1)),   # 腹直筋3段目の外の縁
      # 添削画像の赤線に合わせた、筋肉の境目
      ('f',[(-100,687),(-78,709),(-48,741),(-20,763)],7,(1,1,.55)),                 # 鼠径部のV字
      ('f',[(-60,766),(-50,782),(-44,802),(-43,824)],6.5,(1,1,.45)),                # 内転筋の付け根
      ('b',[(0,684),(0,728),(0,770)],7,(1,0)),                                     # お尻の割れ目
      ('b',[(0,768),(-14,778),(-36,786),(-62,787),(-88,778),(-107,760),(-118,734)],7.5,(0,1)))   # 大殿筋の下の縁: 割れ目から外へ、丸く持ち上がる
def drop(k,x,y,front):
    """引き直す元の線を外す。(|x|,高さ)は線の重心"""
    n=len(SEG[k]); SEG[k][:]=[s for s in SEG[k] if not (abs(np.abs(s[0][:,0]).mean()-x)<9 and abs(s[0][:,1].mean()-y)<9 and (s[0][:,2].mean()>-20)==front)]; print('  元の線を外す',k,x,y,n-len(SEG[k]),'本')
for a_ in (('torso',0,565,True),('torso',54,606,True)): drop(*a_)
fe=[]
for k in ('torso','arm','leg','hand','foot'):
    for P_,w in SEG[k]:
        P_=RT.project(f_body,np.array(P_,float),-L,3); fe.append((P_,np.clip(ln(P_)/4,5,8 if k in('hand','foot') else 11),np.asarray(w)))
def hip_lines():
    from scipy.interpolate import CubicSpline
    out=[]; r=np.arange(0,240,1.)[:,None]
    for d,p,wd,tp in HIPS:
        p=np.array(p,float); s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; q=CubicSpline(s,p)(np.linspace(0,s[-1],max(12,int(s[-1]/3)))); o=np.zeros(len(q))
        X={'f':(q[:,0]+0*r,q[:,1]+0*r,170-r),'b':(q[:,0]+0*r,q[:,1]+0*r,r-170),'s':(r-200,q[:,1]+0*r,q[:,0]+0*r)}[d]; X=np.broadcast_arrays(*X); k=(f_body(X)<-L).argmax(0); i=np.arange(len(q)); P_=np.stack([v[k,i] for v in X],1)
        g=RT.grad(f_body,P_,1.); g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9; face=(g@np.array({'f':(0,0,1.),'b':(0,0,-1.),'s':(-1.,0,0)}[d])>.3)&(k>0)   # 体に当たらない点と、輪郭の際で面が横を向く点は使わない
        b_=[v for v in np.split(i,np.flatnonzero(np.diff(face.astype(int)))+1) if face[v[0]]]; m=max(b_,key=len); P_=P_[m]
        if len(m)<len(q): print('  線の端を切った',d,p[0].tolist(),len(q),'→',len(m))
        P_=RT.project(f_body,P_,-L,6); w=width(len(P_),wd,tp)
        if np.abs(p[:,0]).max()==0 and d!='s': P_[:,0]=0; out.append((P_,w)); continue
        out+=[(P_,w),(P_*[-1,1,1],w)]
    return out
for P_,w in hip_lines(): fe.append((P_,np.clip(ln(P_)/4,5,11),w))
for g,m,sp in ((mid,lambda p:p[1]<830,18),(lambda p:np.hypot(np.abs(p[0])-107,p[1]-460)-10.5,lambda p:(p[2]>0)&(p[1]<500),7.),(lambda p:M.f_claws(fl(p))+1-M.f_foot(fl(p)),lambda p:p[1]>1150,8.)):
    for P_ in RT.contour(V,F,g(tuple(V.T))):
        for q in RT.split(P_,np.asarray(m(tuple(P_.T))),20): fe.append((q,sp,None))
SP_=float(os.environ.get('SP','30.6')); OFF=[(d*SP_/16,g*SP_/16) for d,g in ((10,12),(22,15),(38,18),(60,21),(200,24))]
def mk(c,C): C[(M.f_claws(fl(tuple(c.T)))+1<M.f_foot(fl(tuple(c.T))))&(c[:,1]>1150)]='claw'
V,F,C=build(f_body,V,F,fe,float(os.environ.get('SP','30.6')),OFF,dens_body,mk); log('身体 張り直し',len(F))
V,F,C=nipples(V,F,C); V,F,C=RT.mend(V,F,C,lambda q:RT.grad(f_body,q,1.),rounds=25,reach=10.); V,F,C=RD.better_half(V,F,C); V=RD.untangle(V,F,lambda q:RT.project(f_body,q,-L,3)); n1=len(F)
full_=(V,F,C)
for k_ in (1,.97,1.03,.94,1.06,.9,1.1):                             # 間引いたあとに折れ返りが残ったら、許すずれを少し変えてやり直す
    V,F,C=RD.halves(*full_,TOL*k_,longest=48.)
    if not len(RD.folds(V,F)): break
else: V,F,C=RD.halves(*full_,TOL,longest=48.)                     # どれでも残るなら標準の細かさに戻し、その場でならす
if len(RD.folds(V,F)):
    v_,f_,c_=RD.symmetrize(RD.untangle(V,F,lambda q:RT.project(f_body,q,-L,3)),F,C)
    if len(RD.folds(v_,f_))<len(RD.folds(V,F)): V,F,C=v_,f_,c_
low['body']=dict(V=V,F=M.orient(V,F),C=C); log('身体 間引き',n1,'→',len(F),'折れ返り',RD.folds(V,F).round().tolist())
# ---------- 頭(とさかと一体) ----------
V,F=cached('top',lambda:full_mesh(f_top,(-92,30,-80),(92,345,108),1.5)); fe=[]
for k in ('head','comb'):
    for P_,w in SEG[k]: P_=RT.project(f_top,np.array(P_,float),-L,3); fe.append((P_,np.clip(ln(P_)/4,5,8),np.asarray(w)))
for g,m,sp,w in ((mid,lambda p:True|(p[2]>0),13,None),(lambda p:M.f_comb(p)-M.f_head(p),lambda p:np.ones(np.shape(p[0]),bool),9,3.),(M.f_beak1,lambda p:p[2]>0,8,None),(M.f_beak2,lambda p:p[2]>0,8,None)):
    for P_ in RT.contour(V,F,g(tuple(V.T))):
        for q in RT.split(P_,np.broadcast_to(m(tuple(P_.T)),len(P_)),20): fe.append((q,sp,None if w is None else np.full(len(q),w)))
cheek=lambda P_:np.clip((np.abs(P_[:,0])-52)/8,0,1)*np.clip((P_[:,1]-185)/8,0,1)*np.clip((292-P_[:,1])/8,0,1)*np.clip((P_[:,2]+22)/10,0,1)   # 頬のひだは細かくして丸く見せる
back=lambda P_:(1+.9*np.clip((-P_[:,2]-5)/25,0,1)*(P_[:,1]>120))*(1-.5*cheek(P_))
def mk(c,C): C[(M.f_beak1(tuple(c.T))<0)|(M.f_beak2(tuple(c.T))<0)]='ink'
V,F,C=build(f_top,V,F,fe,12,[(8,9),(18,12),(35,14),(200,16)],back,mk); V,F,C=RT.mend(V,F,C,lambda q:RT.grad(f_top,q,1.)); V,F,C=RD.symmetrize(V,F,C); n1=len(F); V,F,C=RD.halves(V,F,C,HTOL,longest=32.); low['head']=dict(V=V,F=M.orient(V,F),C=C); log('頭 間引き',n1,'→',len(F))
# ---------- 装飾品とくちばし: 完成形から、色の境目を保って間引く ----------
z=np.load('work/game.npz'); PN=[str(p) for p in z['parts']]; MN_=np.array([str(m) for m in z['mats']],object); T_=z['PT'][z['F'][:,0]]
ACC=['hood','collar','belt','skirt','apron','wristband_R','wristband_L','ankleband_R','ankleband_L']
for n in ACC+['beak_upper','beak_lower']:
    k=T_==PN.index(n); u,i=np.unique(z['F'][k],return_inverse=True); V,F,C=z['V'][u],i.reshape(-1,3),MN_[z['S'][k]]; low[n]=dict(V=V,F=M.orient(V,F),C=C)
for n in ('ankleband_R','ankleband_L'): d=low[n]; V,F,C,_=RD.ankle_wall(d['V'],d['F'],d['C']); low[n]=dict(V=V,F=M.orient(V,F),C=C)
ss_=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
# 布の内側: 縁からこの幅だけ黒い線にして、奥は影色(colors.pyのSHADE)にしてくぼませる(腰布・腕輪・襟の幅は、側面に見える線の幅を含む)。くぼみは、首や太ももの輪郭線が布の面に埋もれないためのもの
# (幅, 動かす量, 範囲, くぼみの壁の幅, 奥の色)。腕輪・襟・足環の奥は、近い方の縁の帯の影色にする。足環はすねとのすき間がほとんどないので、くぼませない(くぼませると縁が鋭くなり、輪郭線の殻が上へはみ出す)。頭巾の顔側の面は、顔を囲む線なので黒のまま残し、下向きの面だけを対象にする。腰布は両脚の間を浅くする
def toward(c,a):
    """点cへ向けて a(点) だけ動かす"""
    return lambda q:(lambda r:r/np.linalg.norm(r,axis=1,keepdims=True)*np.broadcast_to(a(q),len(q))[:,None])(np.asarray(c,float)-q)
WN=np.array([-.5,1,.33]); WN/=np.linalg.norm(WN)                    # 右の腕輪の軸(腕に沿った向き)。口の面はこれに垂直
def wrist_in(q):
    """両方の口から、軸に沿って真ん中へ"""
    s=q@WN; m=(s.min()+s.max())/2; return -np.clip(s-m,-1,1)[:,None]*WN*np.minimum(WD,np.abs(s-m)*.6)[:,None]
def collar_in(q):
    """首側だけ真下へ(胸の中に隠れる側)。外側のふちは動かさない"""
    r=np.hypot(q[:,0]/62,(q[:,2]+2)/74); return np.c_[0*r,CD*(1-ss_(r,1.05,1.45)),0*r]
SW,AW=[float(x) for x in os.environ.get('RIM','9,14').split(',')]
WD,CD,CW=[float(x) for x in os.environ.get('INSIDE','14,16,15').split(',')]
INSIDE=dict(hood=(6.,toward((0,235,-45),lambda q:24.),lambda q:np.minimum(14-q[:,2],q[:,1]-270),12.,'cream_shade'),
            skirt=(SW,toward((0,0,-10),lambda q:60*ss_(np.abs(q[:,0]),0,55)),None,3.,'cream_shade'),
            wristband_R=(7.,wrist_in,None,3.,'near'),ankleband_R=(AW,None,None,3.,'near'),collar=(dict(teal=7.,gold=CW),collar_in,None,3.,'near'))
for n,(w,dp,ok,rn,co_) in INSIDE.items(): d=low[n]; V,F,C=RD.hollow(d['V'],d['F'],d['C'],w,dp,ok,rn,co_); low[n]=dict(V=V,F=F,C=C)
for n in ACC+['beak_upper','beak_lower']:
    d=low[n]; n0=len(d['F']); tol=.4 if 'beak' in n else ATOL*.6 if n in ('hood','skirt') else ATOL
    if n.endswith('_L'): r_=low[n[:-1]+'R']; low[n]=dict(V=r_['V']*[-1,1,1],F=r_['F'][:,::-1],C=r_['C'].copy()); continue
    V,F,C=RD.reduce(d['V'],d['F'],d['C'],tol,longest=70.) if n.endswith('_R') else RD.halves(*RD.symmetrize(d['V'],d['F'],d['C']),tol,longest=70.); low[n]=dict(V=V,F=F,C=C); print('  間引き',n,n0,'→',len(F))
def closed(n,d=None):
    """穴・3面以上が集まる辺・向きの食い違い・つぶれた面がないことを確かめる"""
    d=d or low[n]; e=RD.edges(d['F']); X=d['V'][d['F']]; a=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)/2; bad=sum(len(l)!=1 or len(e.get(k[::-1],[]))!=1 for k,l in e.items())
    assert bad==0 and a.min()>1e-3,(n,'閉じていない辺',bad,'最小の面積',a.min())
    # 自分の面どうしの突き抜け: すべての辺と、頂点を共有しないすべての面の交差を調べる
    V,F=d['V'],d['F']; e=np.unique(np.sort(np.r_[F[:,:2],F[:,1:],F[:,[2,0]]],1),axis=0); P=V[e[:,0]][:,None]; D=(V[e[:,1]]-V[e[:,0]])[:,None]; A=X[:,0][None]; E1=(X[:,1]-X[:,0])[None]; E2=(X[:,2]-X[:,0])[None]
    h=np.cross(D,E2); a=(E1*h).sum(-1); a=np.where(np.abs(a)<1e-9,np.nan,a); s=P-A; u=(s*h).sum(-1)/a; q=np.cross(s,E1); v=(D*q).sum(-1)/a; t=(E2*q).sum(-1)/a
    hit=(u>1e-4)&(v>1e-4)&(u+v<1-1e-4)&(t>1e-4)&(t<1-1e-4)&~(F[None,:,:,None]==e[:,None,None,:]).any((2,3)); assert not hit.any(),(n,'突き抜け',hit.sum())
for n in ACC: closed(n)
print('  装飾品の検査 OK(閉じている・突き抜けなし)')
log('装飾品')
# ---------- 目・まぶた・口と表情(70_game.py と同じ処理) ----------
exec(src[src.index("EX=dict(M.RGB"):src.index("# ---------- 6. ")])
from colors import SHADE
EX.update(SHADE); names=list(EX)
# ---------- 目・まぶた・口の奥を閉じた塊にする(表から見える面と動きは変えない) ----------
def strip(a,b): return np.r_[np.c_[a[:-1],a[1:],b[1:]],np.c_[a[:-1],b[1:],b[:-1]]]
def solid(n,k,Q,C,F,ms):
    """Q=ふだんの形 C=表情が最大のときの形。向きは、体積が出るCで決める"""
    F=np.concatenate(F); ms=np.array(ms,object); ok=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]); F=M.orient(C,F[ok]); extra[n]=dict(V=Q,F=F,C=ms[ok]); keys[k][n]=C-Q
for e in range(2):
    sf=eyes[e*3][0]; side='L' if sf.s>0 else 'R'; back=-np.array([sf.s,0,sf.c])
    # 目: 円盤のふちから、頭の中の1点へ向けて裏を張る
    n='eye_'+side; d=extra[n]; V=np.r_[d['V'],(d['V'][41:].mean(0)+back*9)[None]]; j_=41+np.arange(20); G=np.c_[j_,np.roll(j_,-1),np.full(20,61)]
    if set(RD.edges(G))&set(RD.edges(d['F'])): G=G[:,::-1]
    extra[n]=dict(V=V,F=M.orient(V,np.r_[d['F'],G]),C=np.r_[d['C'],np.full(20,'gold',object)])
    for k in keys:
        if n in keys[k]: keys[k][n]=np.r_[keys[k][n],np.zeros((1,3))]
    # まぶた: 上まぶた(まつ毛の線まで)と下まぶたに分け、それぞれ頭の中の1本の線へ向けて裏を張る。目尻と目頭は1点にまとめる
    n='lid_'+side; k='Blink_'+side; q=extra[n]['V'].reshape(7,13,3); c=q+keys[k][n].reshape(7,13,3); ks='EyeSmile_'+side; g=q+keys[ks][n].reshape(7,13,3); Q=[];C=[];G=[];F=[];ms=[]; o=0
    for rows,mat in (((0,1,2,4),('skin','skin','ink')),((5,6),('skin',))):
        m=len(rows); a,b=q[list(rows)],c[list(rows)]; Q+=[a.reshape(-1,3),(a[0]+a[-1])/2]; C+=[b.reshape(-1,3),(b[0]+b[-1])/2+back*5]; b=g[list(rows)]; G+=[b.reshape(-1,3),(b[0]+b[-1])/2+back*5]
        I=o+np.arange((m+1)*13).reshape(m+1,13); I[:,0]=I[0,0]; I[:,12]=I[0,12]; o+=(m+1)*13
        for i,mm in enumerate(mat+(mat[-1],'skin')): F.append(strip(I[i],I[(i+1)%(m+1)])); ms+=[mm]*24
    solid(n,k,np.concatenate(Q),np.concatenate(C),F,ms); keys[ks][n]=np.concatenate(G)-np.concatenate(Q)
# 口の奥: 上の線・下の線・少し外側の線の3本を結んだ、くさび形の塊
A=extra['mouth_inner']['V'][:13]; o=(A-[0,201.,84.])*[1/23,0,1/24]; o/=np.linalg.norm(o,axis=1,keepdims=True); I=np.arange(39).reshape(3,13)
solid('mouth_inner','MouthOpen',np.r_[A,A,A],np.r_[rot(A,UP),rot(A,DN),A+o*1.2],[strip(I[i],I[(i+1)%3]) for i in range(3)]+[np.array([[0,13,26],[12,38,25]])],['mouth']*74)
# 口の奥と舌は中央で折り返し、左の目とまぶたは右を鏡に写して、面の割り方も表情の動きも左右対称にする
for n in ('mouth_inner','tongue'):
    d=extra[n]; W,F,C=RD.symmetrize(np.c_[d['V'],keys['MouthOpen'][n]],d['F'],d['C']); extra[n]=dict(V=W[:,:3],F=F,C=C); keys['MouthOpen'][n]=W[:,3:]
for n in ('eye_','lid_'):
    d=extra[n+'R']; extra[n+'L']=dict(V=d['V']*[-1,1,1],F=d['F'][:,::-1],C=d['C'].copy())
    for a,b in (('Blink_R','Blink_L'),('EyeSmile_R','EyeSmile_L'),('LookLeft','LookRight'),('LookRight','LookLeft'),('LookUp','LookUp'),('LookDown','LookDown')):
        if n+'R' in keys[a]: keys[b][n+'L']=keys[a][n+'R']*[-1,1,1]
# 足環に隠れるすねを芯へ少し寄せる(間引いた面の角が足環から突き抜けないようにする)
v=low['body']['V']; k=(v[:,1]>1034)&(v[:,1]<1144)&(np.abs(v[:,0])>60)&(np.abs(v[:,0])<136); o=np.c_[np.where(v[:,0]>0,98.,-98.),v[:,1],np.full(len(v),-25.)]; r=np.linalg.norm(v-o,axis=1,keepdims=True)
low['body']['V']=np.where(k[:,None],o+(v-o)*np.maximum(1-3/np.maximum(r,1e-6),.5),v)
for n in ('body','head'): e_=RD.edges(low[n]['F']); assert all(len(l)==1 and len(e_.get(k[::-1],[]))==1 for k,l in e_.items()),(n,'閉じていない')
for n in ('head','beak_upper','beak_lower'): closed(n)
for n,d in extra.items():
    k={'l':'Blink_'+n[-1],'m':'MouthOpen'}.get(n[0]); closed(n,dict(d,V=d['V']+keys[k][n]) if k else d)
    if n[0]=='l': closed(n,dict(d,V=d['V']+keys['EyeSmile_'+n[-1]][n]))
print('  頭の部品の検査 OK(閉じている・突き抜けなし)')
GROUP=dict(Head=['head','beak_upper','beak_lower']+list(extra),Body=['body'],Accessories=ACC); out={}; tot=0; used=set()
for g,l in GROUP.items():
    V=[];F=[];S=[];PT=[];K={k:[] for k in keys}; o=0
    for i,n in enumerate(l):
        d=low.get(n) or extra[n]; v=d['V']; V.append(v);F.append(d['F']+o);S.append(np.array([names.index(c) for c in d['C']]));PT.append(np.full(len(d['F']),i)); o+=len(v)
        for k in K: K[k].append(keys[k].get(n,np.zeros_like(v)))
    V,F,S,PT=map(np.concatenate,(V,F,S,PT)); u,x=np.unique(F,return_inverse=True); out.update({g+'_V':V[u],g+'_F':x.reshape(-1,3),g+'_S':S,g+'_PT':PT,g+'_parts':np.array(l)})
    if g=='Head': out.update({'K_'+k:np.concatenate(v)[u] for k,v in K.items()})
    print(g,'△',len(F),{names[s]:int((S==s).sum()) for s in np.unique(S)}); tot+=len(F)
b_=np.c_[out['Body_V'][:,0],-out['Body_V'][:,2],-out['Body_V'][:,1]]; q=b_[out['Body_F']]; flip=np.einsum('ij,ij->i',np.cross(q[:,0],q[:,1]),q[:,2]).sum()<0   # Blenderの座標での面の向き
def mirrored(g):
    """すべての面に、鏡写しの位置・同じ色の面があることを確かめる"""
    key=lambda s:sorted((*sorted(map(tuple,(np.round(q*[s,1,1],4)+0.).tolist())),int(c)) for q,c in zip(out[g+'_V'][out[g+'_F']],out[g+'_S'])); return key(1)==key(-1)
for g in GROUP: assert mirrored(g),(g,'左右対称でない')
print('  左右対称の検査 OK')
np.savez(OUTF,flip=flip,mats=np.array(names),cols=np.array([EX[n] for n in names]),**out); log('合計△',tot)
