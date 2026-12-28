# 70_game.py から読み込まれる。部位ごとの特徴線と間隔の指定
PF=dict(torso=M.f_torso,arm=M.f_arm,leg=M.f_leg,hand=M.f_hand,foot=M.f_foot,head=M.f_head,comb=M.f_comb,hood=M.f_hood,beak_upper=M.f_beak1,beak_lower=M.f_beak2)
Pn=list(PF); SEG={k:[] for k in Pn}                                 # 筋肉の線を、乗っている部位ごとに分ける
for q,w in LN:
    d=np.array([np.abs(PF[k](tuple(q.T))+L) for k in Pn]); b=d.argmin(0); ok=d.min(0)<3
    for i,k in enumerate(Pn): SEG[k]+=[(x[:,:3],x[:,3]) for x in RT.split(np.c_[q,w],ok&(b==i))]
# 大胸筋の縁: 膨らみの輪郭と同じ曲線(MU.PEC_LINE)を、胴の表面に乗せる
def pec_line():
    c=MU.pec_curve(); out=[]
    for k in (-1,1):
        q=np.c_[c[:,0]*k,c[:,1],M.pec_Z(c[:,0],c[:,1])]
        for _ in range(3):
            q=RT.project(M.f_torso,q,-L,6)
            for _ in range(6): q[1:-1]=q[1:-1]*.5+(q[:-2]+q[2:])*.25
        q=RT.project(M.f_torso,q,-L,6); q[0,0]=0; u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; u/=u[-1]; out.append((q,5.*(1-.2*np.clip((np.abs(q[:,0])-118)/22,0,1))*np.clip((1-u)/.14,.06,1)**.8))
    return out
PEC=pec_line(); print('大胸筋の縁',[(len(q),[tuple(int(round(v)) for v in q[i]) for i in np.linspace(0,len(q)-1,8).astype(int)]) for q,_ in PEC]); SEG['torso']+=PEC
# 腕の玉と玉の境目: 立体の谷をたどるので、どの角度から見ても輪郭の食い込みとつながる
def creases(f,box,h,spec):
    """spec: (塊, 相手の塊かNone, 範囲, 太さ, 谷の許容幅)"""
    lo,hi=box; V,F=M.mesh(f,np.array(lo)-h*.37,hi,h,L); V,F=RT.biggest(*weld(V,F,h*.45)); W=f.fields(tuple(V.T)); N=f.names; out=[]
    for a,b,ok,wd,tol in spec:
        nm=a; a=N.index(a); b=N.index(b) if b else None; best=None; Wb=W[b] if b else np.min([w for i,w in enumerate(W) if i!=a],0)
        for P_ in RT.contour(V,F,W[a]-Wb):
            w=np.stack(f.fields(tuple(P_.T)))
            for q in RT.split(P_,ok(P_)&(w[a]<=np.delete(w,[a]+([b] if b else []),0).min(0)+tol),9):
                if best is None or len(q)>len(best): best=q
        if best is None or len(best)<5: print('谷なし',nm); continue
        q=best.copy(); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; x=np.linspace(0,t[-1],max(12,int(t[-1]/3))); q=np.stack([np.interp(x,t,q[:,i]) for i in range(3)],1)
        for _ in range(20): q[1:-1]=q[1:-1]*.5+(q[:-2]+q[2:])*.25
        q=RT.project(f,q,-L,6); u=np.linspace(0,1,len(q)); out.append((q,wd/2*np.clip(np.minimum(u,1-u)/.4,.06,1)**.8)); print('谷',nm,round(t[-1]),q[[0,len(q)//2,-1]].round().tolist())
    return out
SEG['arm']+=creases(M.f_arm,((-372,312,-138),(-90,690,84)),2.4,(('上腕二頭筋',None,lambda q:(q[:,0]>-229)&(q[:,1]>528),8,3),('三角筋','上腕三頭筋',lambda q:q[:,0]<-219,8,3)))
SEG['leg']+=creases(M.f_leg,((-172,732,-110),(0,1040,94)),2.4,(('ふくらはぎ',None,lambda q:(q[:,0]<-112)&(q[:,1]<935),8,9),('ふくらはぎ',None,lambda q:(q[:,0]>-62)&(q[:,1]<940),8,9)))
# 足の線: 指の股・関節の弧・足裏のふちの切れ込み。量と雰囲気は元動画に合わせ、足の表面に直接引く
def foot_lines():
    f=M.f_foot; out=[]; T=[[np.array(q,float) for q in t] for t in M.TOES]
    def hit(c,d,first=False):                                                   # 点cから向きdへ進んで、最後に(firstなら最初に)表面を抜ける位置
        r=np.arange(0,90,.5)[:,None,None]; P_=c+d*r; v=f(tuple(np.moveaxis(P_,-1,0)))<-L; k=v.argmin(0) if first else len(r)-1-v[::-1].argmax(0); return RT.project(f,c+d*(k*.5)[:,None],-L,6)
    def add(q,wd,ta,tb):                                            # ta,tb=始点側・終点側の、細くなる区間の割合
        for _ in range(6): q[1:-1]=q[1:-1]*.5+(q[:-2]+q[2:])*.25
        q=RT.project(f,q,-L,4); u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; u/=u[-1]; out.append((q,wd/2*np.clip(np.minimum(u/ta,(1-u)/tb),.08,1)**.8))
    # 指の股: 甲から谷を下りて、指が分かれる所まで。下ほど太い
    for a0,a1 in ((-21,-37),(21,37)):                               # 足の中心から、谷の向きへ放射状に当てる(上端の向き, 下端の向き)
        y=np.linspace(1155,1203,20); h=np.radians(np.interp(y,[1155,1172,1203],[a0,a1,a1])); add(hit(np.c_[np.full(20,-108.),y,np.zeros(20)],np.c_[np.sin(h),0*h,np.cos(h)],True),7.5,.7,.1)
    # 関節の弧: 指の上を横切る。(指, 位置0-1, 弧の開始角, 終了角, 太さ, ふくらみ)
    for i,s,a0,a1,wd,bow in FOOT_ARCS:
        a,m,b=T[i]; c=m+(b-m)*s; d=(b-m)/np.linalg.norm(b-m); e=np.cross(d,[0,-1.,0]); e/=np.linalg.norm(e); up=np.cross(e,d); up*=-np.sign(up[1]); h=np.radians(np.linspace(a0,a1,18))[:,None]
        add(hit(c-d*bow*np.cos(h),up*np.cos(h)+e*np.sin(h)),wd,.45,.45)
    # 足裏のふちの切れ込み: かかとと横の指の間
    for az,y0,y1,wd in FOOT_NICKS:
        y=np.linspace(y0,y1,12); h=np.radians(az); add(hit(np.c_[np.full(12,-107.),y,np.full(12,-20.)],np.array([np.sin(h),0,np.cos(h)]),True),wd,.8,.1)
    return out
FOOT_ARCS=((0,-.05,-62,48,4.6,5),(0,.42,-42,34,3.6,4),(1,.0,-55,50,6,5),(1,.40,-36,40,5,4),(2,-.05,-48,62,4.6,5),(2,.42,-34,42,3.6,4))
FOOT_NICKS=((-112,1190,1212,6),(-146,1199,1213,4.5),(112,1190,1212,6),(146,1199,1213,4.5))
SEG['foot']=foot_lines()
def hood_parts(p):
    yy=np.clip(p[1],105,330); t=np.clip((np.abs(p[0])-72)/18,0,1); cut=M.FACE(yy)*(1-t)+np.minimum(M.FACE_OUT(yy),M.FACE(yy)+20*(1-t))*t
    return M.hood_cloth(p),p[2]-cut-5,p[1]-M.hood_hem(p)-L
plane=lambda c,n:(lambda p:sum((p[i]-c[i])*n[i] for i in range(3))/np.linalg.norm(n))
near=lambda c,r:(lambda p:sum((p[i]-c[i])**2 for i in range(3))<r*r)
mid=lambda p:p[0]; allp=lambda p:np.ones(np.shape(p[0]),bool); arr=np.array
tipz=lambda p:np.clip((p[2]-24)/14,0,1)                             # とさかと頭の境目の線: 額の先へ向かって細くする
CH=lambda p:M.f_head(p)+3+3.5*tipz(p)
HC=lambda p:M.f_comb(p)+2.*tipz(p)
fin=[]                                                              # 指: 境目の線と、関節の輪
fin=[(plane(M.THUMB[1][0],arr(M.THUMB[2][0])-arr(M.THUMB[0][0])),near(M.THUMB[1][0],30)),(plane(M.THUMB[2][0],arr(M.THUMB[2][0])-arr(M.THUMB[1][0])),near(M.THUMB[2][0],24),4.2),   # 親指の先は細かくして丸く見せる
     (plane(arr(M.THUMB[2][0])+(0,9,4),arr(M.THUMB[2][0])-arr(M.THUMB[1][0])),near(M.THUMB[2][0],24),4.2),(lambda p:p[1]-668,allp)]
# 指の間の線: 溝の谷底に沿って、手の甲から指先を回って手のひらまで1本で通す
def finger_lines():
    f=M.f_hand; lo,hi=(-426,606,-26),(-262,848,152); V,F=M.mesh(f,np.array(lo)-.5,hi,1.3,L); V,F=RT.biggest(*weld(V,F,.6)); out=[]
    for i in range(3):
        d=lambda p:M.f_finger(p,i)-M.f_finger(p,i+1); y0=(M.FINGERS[i][0][1]+M.FINGERS[i+1][0][1])/2-6; best=None
        for P_ in RT.contour(V,F,d(tuple(V.T))):
            p=tuple(P_.T); ok=(P_[:,1]>y0)&(np.minimum(M.f_finger(p,i),M.f_finger(p,i+1))<3)
            if ok.all() or ok.sum()<9: continue
            k=np.flatnonzero(~ok)[0]; P_=np.r_[P_[k:],P_[:k]] if np.linalg.norm(P_[0]-P_[-1])<4 else P_          # 輪の切れ目を、線の外側へ移す
            p=tuple(P_.T); ok=(P_[:,1]>y0)&(np.minimum(M.f_finger(p,i),M.f_finger(p,i+1))<3)
            for q in RT.split(P_,ok,9):
                if best is None or len(q)>len(best): best=q
        q=best; t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; x=np.linspace(0,t[-1],int(t[-1]/2.5)); q=np.stack([np.interp(x,t,q[:,k]) for k in range(3)],1)
        for _ in range(12): q[1:-1]=q[1:-1]*.5+(q[:-2]+q[2:])*.25
        q=RT.project(f,q,-L,6); u=np.minimum(x,x[-1]-x); out.append((q,3.8*np.clip(u/26,.06,1)**.8)); print('指の線',i,round(x[-1]),q[[0,len(q)//2,-1]].round().tolist())
    return out
SEG['hand']+=finger_lines()
FE=dict(
 torso=[(mid,allp),(M.fx(M.f_arm),allp),(lambda p:np.hypot(np.abs(p[0])-107,p[1]-460)-10.5,lambda p:p[2]>0,4.)],
 arm=[(M.f_torso,allp),(plane((-232,508,-24),(-23,40,14)),allp),(lambda p:p[1]-(628+.33*(p[0]+318)),allp)],
 leg=[(lambda p:p[1]-(805-24*(p[0]/160)**2),allp),(lambda p:p[1]-934,allp),(lambda p:p[1]-1028,allp),(lambda p:p[1]-1110,allp)],
 hand=fin, foot=[(M.f_claws,allp),(lambda p:p[1]-1146,allp)],
 head=[(mid,lambda p:p[2]>0),(lambda p:p[2]-M.FACE(np.clip(p[1],105,330))-4,allp),(M.f_beak1,lambda p:p[2]>0),(M.f_beak2,lambda p:p[2]>0),(lambda p:p[1]-307,allp),(HC,allp)],
 comb=[(mid,allp,5.2),(M.f_hood,allp),(CH,allp)],
 hood=[(mid,allp),(lambda p:(lambda a,b,c:a-b)(*hood_parts(p)),lambda p:p[1]<330),(lambda p:(lambda a,b,c:np.maximum(a,b)-c)(*hood_parts(p)),allp,7.),(lambda p:p[1]-M.hood_hem(p)+M.HEMW,lambda p:(p[1]>270)&((np.abs(p[0])>40)|(p[2]<-40)),5.),(M.f_head,allp,6.),(M.f_comb,allp,8.),
  (lambda p:np.abs(p[0])-95,lambda p:(p[1]>250)&(p[1]<318)&(p[2]>8),lambda p:np.clip((p[1]-250)/8,.3,3.2))],
 beak_upper=[(lambda p:p[1]-(203+np.maximum(p[2]-75,0)*.25)+5,allp)], beak_lower=[(lambda p:p[1]-204,allp)])
o1=lambda s,k=1.:[(d*k,s*min(g,1.4)) for d,g in ((10,1),(21,1.1),(34,1.3),(50,1.5),(68,1.7),(88,1.8),(110,1.9),(135,2),(165,2))]
CFG=dict(torso=((-184,285,-150),(184,670,150),2.6,12,o1(12),True),arm=((-372,312,-138),(-90,690,84),2.4,10.5,o1(11),False),leg=((-172,708,-116),(0,1166,94),2.4,10.5,o1(11),False),
 hand=((-426,606,-26),(-262,848,152),1.1,5.2,o1(5.4,.6),False),foot=((-225,1130,-140),(0,1245,130),2.,10,o1(11,.85),False),
 head=((-92,108,-68),(92,336,108),1.5,7.5,o1(7.5,.68),True),comb=((-52,30,-68),(52,156,84),1.4,6.5,o1(6.8,.62),True),hood=((-154,102,-150),(154,376,40),2.4,14,o1(16,1.2),True),beak_upper=((-36,160,24),(36,226,128),1.,4.8,o1(5.2,.42),True),beak_lower=((-32,190,30),(32,238,108),1.,4.8,o1(5.2,.42),True))
LV={'beak_upper':4,'beak_lower':4}                                  # 表面を内側へ下げる量(=輪郭線の太さ)
from concurrent.futures import ThreadPoolExecutor
VAL={}
# 面の色: (範囲の式<0 ならその色)。境目には必ず辺が通っている
AREA=dict(leg=[(FE['leg'][0][0],'ink')],foot=[(M.f_claws,'ink')],comb=[(M.f_hood,'ink'),(CH,'ink')],hood=[(lambda p:M.hood_hem(p)-M.HEMW-p[1],'ink'),(lambda p:M.f_head(p)+.8,'ink'),(lambda p:M.f_comb(p)+.8,'ink')],
 head=[(FE['head'][1][0],'ink'),(lambda p:307-p[1],'ink'),(M.f_beak1,'ink'),(M.f_beak2,'ink'),(HC,'ink')],
 beak_upper=[(lambda p:-FE['beak_upper'][0][0](p)-.0,'mouth')],beak_lower=[(lambda p:p[1]-204,'mouth')])
BASE=dict(hood='cream',beak_upper='gold',beak_lower='gold')
def nipples(V,F,C):
    """乳首: 輪の内側を、黒い縁と中の色に分ける"""
    c=V[F].mean(1); inn=(np.hypot(np.abs(c[:,0])-107,c[:,1]-460)<9.6)&(c[:,2]>0)
    for sx in (-1,1):
        m=inn&(np.sign(c[:,0])==sx); f=F[m]; d={(a,b) for q in f for a,b in zip(q,np.roll(q,-1))}; rim=dict(e for e in d if e[::-1] not in d); l=[next(iter(rim))]
        while rim[l[-1]]!=l[0]: l.append(rim[l[-1]])
        n=len(l); ce=V[f].reshape(-1,3).mean(0); R=V[l]; o=len(V); V=np.r_[V,ce+(R-ce)*.55,ce[None]]; j=np.arange(n);k=(j+1)%n; l=np.array(l)
        N=np.r_[np.c_[l[j],l[k],o+k],np.c_[l[j],o+k,o+j],np.c_[o+j,o+k,np.full(n,o+n)]]; F=np.r_[F[~m],N]; C=np.r_[C[~m],['ink']*(2*n)+['nip']*n]; c=V[F].mean(1); inn=np.r_[inn[~m],np.zeros(len(N),bool)]
    return V,F,C
SHD={}                                                              # 影の塗り分けは使わない(フラットな単色)
def make(k):
    lo,hi,h,s,of,sym=CFG[k]; f=PF[k]; lv=LV.get(k,L); V,F=M.mesh(f,np.array(lo)-h*.37,hi,h,lv); V,F=RT.biggest(*weld(V,F,h*.45)); fe=[]
    ln=lambda P_:np.linalg.norm(np.diff(P_,axis=0),axis=1).sum()
    for P_,w in SEG[k]: fe.append((P_,np.clip(ln(P_)/5,4.5,min(s,6 if k=='torso' else 8)),w))
    for g,m,*o in FE[k]:
        sp=o[0] if o and not callable(o[0]) else s; wf=o[0] if o and callable(o[0]) else None
        for P_ in RT.contour(V,F,g(tuple(V.T))):
            for q in RT.split(P_,np.asarray(m(tuple(P_.T))),20): fe.append((q,sp,wf(tuple(q.T)) if wf else None))
    if k in SHD:                                                    # 影の境目にも辺を通す(小さすぎる影は無視)
        sg=SHD[k]
        for P_ in RT.contour(V,F,sg(tuple(V.T))):
            if ln(P_)<=70: continue
            for q in RT.split(P_,np.hypot(np.abs(P_[:,0])-107,P_[:,1]-460)>17,12): fe.append((q,min(s,9.),None))   # 乳首の輪を押しつぶさないよう、近くは避ける
    V0,F0,pa=RT.flow(f,V,F,-lv,fe,s,of,sym); F0=M.orient(V0,F0); O=V0+M.normals(V0,F0)*lv
    if k=='hand':                                                   # 指の溝で殻が折れ重ならないよう、ならしながら溝のゆるい外形に乗せる
        fo=lambda p:M.f_hand(p,14); e,c_=np.unique(np.sort(np.r_[F0[:,[0,1]],F0[:,[1,2]],F0[:,[2,0]]],1),axis=0,return_counts=True); rim=np.zeros(len(O),bool); rim[e[c_==1]]=True; dg=np.bincount(e.ravel(),minlength=len(O))[:,None]
        for _ in range(8):
            m_=np.zeros_like(O); np.add.at(m_,e[:,0],O[e[:,1]]); np.add.at(m_,e[:,1],O[e[:,0]]); O=np.where(rim[:,None],O,O*.5+m_/np.maximum(dg,1)*.5); O=np.where(rim[:,None],O,RT.project(fo,O,0,3))
    # 開く処理は外向きが反時計回りの向きで行う
    fl=(np.cross(V0[F0[:,0]]-V0.mean(0),V0[F0[:,1]]-V0.mean(0))*(V0[F0[:,2]]-V0.mean(0))).sum()<0; G=F0[:,::-1] if fl else F0
    V2,F2,st=RT.unzip(V0,G,pa,lambda P_:RT.project(f,P_,-lv,3)); F2=F2[:,::-1] if fl else F2; c=V2[F2].mean(1); C=np.full(len(F2),BASE.get(k,'skin'),object)
    for g,m in AREA.get(k,[]): C[g(tuple(c.T))<0]=m
    if k in SHD:
        m=(SHD[k](tuple(c.T))<0)&(C=='skin'); C[RT.tidy(F2,m,14)&(C=='skin')]='shade'
    C[st]='ink'
    if k=='torso': V2,F2,C=RT.joints(V2,F2,C,SEG[k]); V2,F2,C=nipples(V2,F2,C); V2,F2,C=RT.mend(V2,F2,C,lambda q:RT.grad(f,q,1.))
    if k=='hand': V2,F2,C=RT.mend(V2,F2,C,lambda q:RT.grad(f,q,1.)); V2=RT.unfold(V2,F2)      # 指の間で折れ重なった面を直す
    if k=='head': q=(V2[F2][...,2]>-14).any(1); F2,C=F2[q],C[q]; F0=F0[(V0[F0][...,2]>-14).any(1)]   # 頭巾に隠れる後頭部は省く
    return V2,F2,C,O,F0
with ThreadPoolExecutor(10) as ex_: DONE=dict(zip(CFG,ex_.map(make,CFG)))
for k,(V,F,C,O,OF) in DONE.items(): (put if CFG[k][5] else put2)(k,V,F,O,C,OF)
SEG['skirt']=[(q,w) for q,w in LN if abs(q[:,1].mean()-705)<8 and np.ptp(q[:,1])>60 and np.abs(q[:,0]).mean()<120]
np.savez('work/lines.npz',**{f'{k}|{i}':np.c_[q,w] for k in SEG for i,(q,w) in enumerate([x[::2] for x in VAL[k]] if k in VAL else SEG[k])})
