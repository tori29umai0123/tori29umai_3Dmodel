"""解剖学に沿った筋肉。1本ずつ、起始→停止の道すじと太さで定義し、土台の表面に沿わせる。
黒い線は、隣り合う筋肉の谷から求める(谷が深いほど太い)。
座標は 10_model.py と同じ(x=画面右, y=下, z=手前)。片側だけ定義し、反対側は左右反転"""
import numpy as np, numba as nb, inspect
A=np.array
@nb.njit(nogil=True,cache=True,fastmath=True)
def _chains(X,Y,Z,Q,ow,n):
    out=np.full((n,len(X)),1e9,np.float32)
    for s in range(len(Q)):
        ax,ay,az,ra,bx,by,bz,rb=Q[s]; bx-=ax;by-=ay;bz-=az; L=bx*bx+by*by+bz*bz+1e-9; o=ow[s]
        for i in range(len(X)):
            px=X[i]-ax;py=Y[i]-ay;pz=Z[i]-az; t=(px*bx+py*by+pz*bz)/L; t=0. if t<0 else (1. if t>1 else t)
            d=np.sqrt((px-t*bx)**2+(py-t*by)**2+(pz-t*bz)**2)-(ra+(rb-ra)*t)
            if d<out[o,i]: out[o,i]=d
    return out
class Body:
    """土台の形 + 筋肉の束。fields(p) は [土台, 筋肉1, 筋肉2..] の距離"""
    def __init__(s,base,muscles,extra=(),k=4.,mirror=False,post=None):
        from scipy.interpolate import PchipInterpolator as P
        s.base,s.extra,s.k,s.mirror,s.post=base,list(extra),k,mirror,post; Q=[];ow=[]; s.names=['土台']
        for m,(name,path,r,h,sk) in enumerate(muscles):
            path=A(path,float); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]; t/=t[-1]; u=np.linspace(0,1,11); p=P(t,path)(u)
            for _ in range(12): g=s.gr(base,p); d=base(tuple(p.T)); p=p-np.clip(d/((g**2).sum(1)+1e-6),-8,8)[:,None]*g       # 土台の表面へ寄せる
            g=s.gr(base,p); g/=np.linalg.norm(g,axis=1,keepdims=True)+1e-9; b=np.sin(np.pi*u**sk)**.75; rr=r*(.3+.7*b); hh=(h+3)*b-3
            c=p-g*(rr-hh)[:,None]; Q.append(np.c_[c[:-1],rr[:-1],c[1:],rr[1:]]); ow+=[m]*10; s.names.append(name)
        s.Q=np.concatenate(Q); s.ow=A(ow); s.n=len(muscles); s.names+=[e[0] for e in s.extra]
    @staticmethod
    def gr(f,V,e=.6): return np.stack([f(tuple((V+e*d).T))-f(tuple((V-e*d).T)) for d in np.eye(3)],1)/(2*e)
    def fields(s,p):
        if s.mirror: p=(np.abs(p[0]),p[1],p[2])
        sh=np.shape(p[0]); x=[np.ascontiguousarray(np.asarray(q,np.float64)).ravel() for q in np.broadcast_arrays(*p)]
        c=_chains(*x,s.Q,s.ow,s.n).reshape((s.n,)+sh); return [s.base(p)]+list(c)+[e[1](p) for e in s.extra]
    def __call__(s,p):
        F=s.fields(p); r=F[0]
        for f in F[1:]:
            h=np.clip(.5+.5*(f-r)/s.k,0,1); r=f*(1-h)+r*h-s.k*h*(1-h)
        return s.post(p,r) if s.post else r

# 大胸筋の縁(正面から見た |x|, y)。線も膨らみもこの1本から作るので、必ず一致する
PEC_LINE=A([(0,464),(7,472.5),(16,480),(28,486),(45,490),(63,492),(80,493.5),(95,493),(109,489.5),(121,482.5),(131,472),(139,459),(146,444),(150.5,427),(150,410),(143,393)],float)
def pec_curve(n=110):
    from scipy.interpolate import CubicSpline
    t=np.r_[0,np.cumsum(np.hypot(*np.diff(PEC_LINE,axis=0).T))]; return CubicSpline(t,PEC_LINE)(np.linspace(0,t[-1],n))
def make_pec(others,L):
    """others: 大胸筋以外の胴の形。その表面から、縁の内側だけを丸く盛り上げる"""
    import cv2
    from scipy.ndimage import distance_transform_edt as edt,gaussian_filter as gf,map_coordinates as mc
    x0,y0,W,H=-20,300,200,230; c=np.r_[pec_curve(200),[(140,372),(128,352),(100,345),(0,345)]]
    m=np.zeros((H*4,W*4),np.uint8); cv2.fillPoly(m,[np.round((np.r_[c,[(-15,345),(-15,464)]]-(x0,y0))*4).astype(np.int32)],1); d=(edt(1-m)-edt(m))/4; d=gf(d,3)[::4,::4]      # 縁までの距離(内側が負)
    mx=np.arange(W)+x0; my=np.arange(H)+y0; zz=np.arange(135,-31,-1.5); gx,gy=np.arange(-20,181,4.),np.arange(300,531,4.); X,Y,Z=np.meshgrid(gx,gy,zz,indexing='ij'); f=others((X,Y,Z))+L
    hit=f<0; i=hit.argmax(2); b=np.where(hit.any(2),zz[i],-30.); a=np.take_along_axis(f,np.maximum(i-1,0)[...,None],2)[...,0]; e=np.take_along_axis(f,i[...,None],2)[...,0]; b=np.where(hit.any(2)&(i>0),b+1.5*(-e)/(a-e+1e-9),b)
    GX,GY=np.meshgrid(mx,my); B=mc(b,[(GX+20)/4,(GY-300)/4],order=1,mode='nearest'); ax=np.abs(GX)
    side=np.interp(ax,[0,95,122,139,151,170],[66,66,52,38,38,30])-np.maximum(400-GY,0)*1.3                             # 脇側は、腕の陰に沈まない高さを保つ
    mid=np.interp(GY,[318,330,342,354,366,378,390,402,430],[10,18,25,37,49,56,61,63,66]); c_=np.clip((ax-40)/62,0,1); c_=c_*c_*(3-2*c_)   # 内側は、鎖骨から下の縁へなだらかに張り出す(襟や布を避けてへこませない)
    B=np.maximum(B,mid*(1-c_)+side*c_); B=gf(B,3)
    di=np.maximum(np.minimum(-d,ax)-4.5,0)                                                    # 胸骨の谷も縁として扱う
    w=np.clip(di/26,0,1)**1.2; B=B*(1-w)+gf(B,(20,8))*w                                                      # 内側は土台の凹凸をならす
    R=np.interp(GY,[380,440,480],[62,52,46]); t=np.clip(di/R,0,1); h=np.interp(GY,[345,375,400,435,465],[-8,8,23,33,33])*np.interp(ax,[0,110,150],[1,1,.72])
    Zs=gf(B+h*np.sqrt(np.maximum(1-(1-t)**2,0)),1.); g=np.gradient(Zs); k=1/np.sqrt(1+np.clip(g[0]**2+g[1]**2,0,9))
    at=lambda G,x,y:mc(G,[np.clip(y-y0,0,H-1),np.clip(x-x0,0,W-1)],order=1,mode='nearest')
    def pec(p):
        x,y,z=np.broadcast_arrays(np.abs(p[0]),p[1],p[2]); v=np.full(x.shape,40.); q=(x<178)&(y>302)&(y<528)&(z>-20); xx,yy,zz_=x[q],y[q],z[q]
        v[q]=np.maximum(np.maximum((zz_-at(Zs,xx,yy))*at(k,xx,yy)-L,at(d,xx,yy)-L),np.maximum(-zz_-L,312-yy)); return v
    pec.Z=lambda x,y:at(Zs,np.abs(x),y); return pec

def install(M):
    """10_model の胴・腕・脚を、筋肉入りの形に差し替える"""
    ell,loft,smin,smax,cap=M.ell,M.loft,M.smin,M.smax,M.cap; sc=lambda *p:[tuple(map(float,q)) for q in p]
    from scipy.interpolate import PchipInterpolator as P_
    # ---- 胴 (右半分 |x|)。T(y,角度): 角度0=正面 90=真横 180=背中
    def bt(p): return smin(loft(p,[(y,-w,w,f,b) for y,w,f,b in M.TORSO],2.25)+5,ell(p,(66,440,-84),(62,46,42)),16)
    T=lambda y,a:(150*np.sin(np.radians(a)),y,-15+130*np.cos(np.radians(a)))
    tor=[('広背筋1',[T(405,104),T(470,118),T(540,142),T(610,166)],42,15,.7),('広背筋2',[T(440,98),T(500,106),T(560,124),T(615,148)],35,13,.65),
         ('僧帽筋',[T(350,140),T(400,155),T(460,168),T(530,177)],31,11,.75),('棘下筋',[T(392,118),T(412,136),T(432,154)],27,12,1),('大円筋',[T(432,108),T(446,126),T(462,148)],21,11,1),
         ('脊柱起立筋',[T(510,170),T(560,168),T(640,166)],22,12,.9),
         ('前鋸筋1',[T(476,86),T(489,62),T(499,42)],17,7,1),('前鋸筋2',[T(499,84),T(512,56),T(524,43)],15,8,1),('外腹斜筋上段',[T(524,45),T(540,34),T(550,27)],15,7,1),
         ('外腹斜筋',[T(536,74),T(562,50),T(592,38),T(626,34)],32,9,.9)]
    sup=lambda p,c,r,n:(((np.abs((p[0]-c[0])/r[0])**n+np.abs((p[1]-c[1])/r[1])**n+np.abs((p[2]-c[2])/r[2])**n)**(1/n)-1)*min(float(np.min(v)) for v in r))   # 角の立った楕円体
    ex=[]
    fy=P_([490,520,560,600,640],[104,110,108,101,90])
    BLK=((534,24,31),(575.5,21,29.5),(612,19,27))                   # 腹直筋の3段: 中心の高さ, 縦の半径, 横の半径
    def rectus(p):                                                  # 腹直筋: 1段ずつ、角の丸い枕を積む
        x=np.abs(p[0]); d=None
        for cy,ry,rx in BLK:
            b=sup((x,p[1]-(x-30)**2*.004,p[2]+x*.1),(rx+.5,cy,fy(cy)-25),(rx,ry,27.5),2.4); d=b if d is None else smin(d,b,5)
        return smin(d,sup((x,p[1],p[2]+x*.1),(0,572,fy(np.clip(p[1],490,640))-26),(52,66,20),2.6),5)   # 段の間の谷を埋めて、浅く丸い溝にする
    ex.append(('腹直筋',rectus))
    post=lambda p,s:smax(s,-cap(p,(0,400,-152),(0,600,-90),10,7),8)
    pec=make_pec(Body(bt,tor,ex,9.,True,post),M.LINE); M.f_torso=Body(bt,tor,[('大胸筋',pec)]+ex,6.,True,post); M.pec_Z=pec.Z
    # ---- 腕 (画面左)。R(t,角度): t=肩0→手首1, 角度0=正面 90=外側 180=後ろ -90=内側
    from scipy.interpolate import PchipInterpolator as P
    ak=A([(-140,378,-48),(-176,402,-46),(-206,450,-42),(-222,490,-32),(-245,530,-18),(-275,575,0),(-300,615,16),(-316,645,24),(-326,672,28)],float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ak,axis=0),axis=1))]; ax=P(s/s[-1],ak)
    def R(t,a):
        c=ax(t); d=ax(min(t+.03,1))-ax(max(t-.03,0)); d/=np.linalg.norm(d); fr=A([0,0,1.])-d[2]*d; fr/=np.linalg.norm(fr); o=np.cross(fr,d); o=o if o[0]<0 else -o; a=np.radians(a); return tuple(c+75*(fr*np.cos(a)+o*np.sin(a)))
    ba=lambda p:smin(loft(p,M.ARM,2.1,14)+7,ell(p,(-180,398,-36),(52,54,62)),14)
    arm=[('三角筋前部',[(-128,352,8),(-180,380,40),(-232,430,20),(-276,474,-22)],33,11,.9),('三角筋中部',[(-150,325,-38),(-222,352,-36),(-262,410,-38),(-282,474,-34)],33,12,.9),('三角筋後部',[(-128,345,-105),(-185,380,-122),(-240,430,-100),(-278,474,-48)],33,11,.9),
         ('上腕二頭筋(長頭)',[R(.2,22),R(.33,20),R(.45,14),R(.55,2)],25,12,1.15),('上腕二頭筋(短頭)',[R(.18,-30),R(.32,-28),R(.45,-22),R(.55,-8)],25,11,1.15),('上腕筋',[R(.36,64),R(.45,58),R(.54,42)],17,8,1),
         ('上腕三頭筋(外側頭)',[R(.2,140),R(.32,132),R(.42,135),R(.5,150)],28,12,.9),('上腕三頭筋(長頭)',[R(.12,205),R(.27,205),R(.4,200),R(.5,185)],30,12,1),('上腕三頭筋(内側頭)',[R(.33,-112),R(.42,-125),R(.5,-150)],19,7,1),
         ('腕橈骨筋',[R(.42,86),R(.53,66),R(.66,42),R(.85,18)],23,11,.75),('橈側手根伸筋',[R(.46,112),R(.57,96),R(.7,78),R(.88,60)],19,9,.75),('指伸筋',[R(.51,140),R(.62,126),R(.76,112),R(.9,100)],19,8,.75),
         ('尺側手根屈筋',[R(.5,-148),R(.6,-150),R(.75,-160),R(.9,-165)],24,9,.7),('橈側手根屈筋',[R(.49,-58),R(.58,-62),R(.72,-50),R(.9,-30)],25,10,.7),('円回内筋',[R(.48,-40),R(.56,-20),R(.65,8)],15,6,.9)]
    # 元の絵の腕は、丸い玉の連なり。1つずつ傾いた卵形で置き、境目は浅く食い込ませる
    def egg(c,d,l,w,t,n=2.1):                                       # 中心, 長手の向き, 長手・横・前後の半径
        d=A(d,float); d/=np.linalg.norm(d); f=A([0,0,1.])-d[2]*d; f/=np.linalg.norm(f); o=np.cross(f,d); B=(d,o,f); R3=(l,w,t); m=min(R3)
        def g(p):
            q=[p[i]-c[i] for i in range(3)]; return (sum(np.abs((q[0]*b[0]+q[1]*b[1]+q[2]*b[2])/r)**n for b,r in zip(B,R3))**(1/n)-1)*m
        return g
    ARMS=[('三角筋',egg((-166,394,-38),(-.35,1,0),71,68,75)),                                    # 肩の球
          ('上腕三頭筋',egg((-222,472,-54),(-.55,1,.1),66,51,60)),                             # 外と後ろへ張る
          ('上腕二頭筋',egg((-187,482,-6),(-.5,1,.12),64,49,45)),                              # 前と内へ張る力こぶ
          ('前腕',egg((-261,566,-12),(-.62,1,.35),66,59,62))]                                    # 卵形の前腕
    bs=lambda p:ba(p)+9*np.clip((612-p[1])/45,0,1)+9*np.exp(-((p[1]-552)/26)**2)                    # 芯は細くして、玉の丸みを出す
    M.f_arm=Body(bs,[m for m in arm if m[0] in ('橈側手根屈筋','尺側手根屈筋')],ARMS,7.)
    # ---- 脚 (画面左)。G(y,角度): 角度0=正面 90=外側 180=後ろ -90=内側
    lt=A(M.LEG,float); lc=[P(lt[:,0],(lt[:,1]+lt[:,2])/2),P(lt[:,0],(lt[:,3]+lt[:,4])/2)]
    G=lambda y,a:(lc[0](y)-85*np.sin(np.radians(a)),y,lc[1](y)+85*np.cos(np.radians(a)))
    bl=lambda p:loft(p,M.LEG,2.1,10)+7
    leg=[('大腿直筋',[G(745,10),G(800,8),G(845,2),G(878,-2)],28,9,.9),('外側広筋',[G(745,62),G(800,60),G(850,48),G(884,26)],33,11,.95),('内側広筋',[G(790,-38),G(835,-46),G(866,-46),G(892,-26)],29,12,1.35),
         ('縫工筋',[G(745,-60),G(810,-88),G(860,-108),G(905,-92)],18,7,1),('大腿二頭筋',[G(745,150),G(810,146),G(860,134),G(905,112)],30,10,.9),('半腱様筋',[G(745,-158),G(810,-152),G(860,-142),G(905,-125)],29,10,.9),('腸脛靱帯',[G(760,104),G(830,98),G(890,86)],17,5,1),
         ('腓腹筋(内側頭)',[G(893,-158),G(935,-140),G(970,-134),G(1012,-152)],34,13,.95),('腓腹筋(外側頭)',[G(893,158),G(930,140),G(962,134),G(1000,152)],33,12,.95),
         ('ヒラメ筋外',[G(935,104),G(975,106),G(1030,130)],18,7,1),('ヒラメ筋内',[G(935,-92),G(985,-100),G(1035,-128)],18,7,1),('前脛骨筋',[G(908,36),G(945,34),G(985,22),G(1035,4)],20,8,.75),('長腓骨筋',[G(908,72),G(950,72),G(1030,84)],16,7,.8)]
    # 脚も丸い塊の重なり: 膝へすぼまる太もも、膝の皿、そのすぐ下から始まる球のようなふくらはぎ
    bs2=lambda p:bl(p)+5*np.clip((1022-p[1])/30,0,1)
    LEGS=[('太もも',egg((-82,814,-4),(-.09,1,0),94,69,76)),('ふくらはぎ',egg((-90.5,960,-32),(0,1,0),74,65,62)),
          ('内側広筋',egg((-62,866,24),(-.35,1,.1),33,24,28)),('膝',egg((-88,900,-4),(0,1,0),46,45,46)),('膝蓋骨',egg((-95,899,27),(0,1,0),26,19,21))]
    M.f_leg=Body(bs2,[m for m in leg if m[0]=='前脛骨筋'],LEGS,9.)
    # 手描きの線は、体の中心線だけ残す(手足・顔・鶏冠・布はそのまま)
    src=inspect.getsource(M.lines); head=src[:src.index("    # 正面(画面左半分")]; tail=src[src.index("    # 手\n"):].replace('stroke(h,[(37,700)','if 0: stroke(h,[(37,700)')
    mid=''.join('    '+l+'\n' for l in LINES.strip().splitlines())
    exec(compile(head+mid+tail,'lines','exec'),M.__dict__)

SOFT={'前鋸筋1':.6,'前鋸筋2':.6,'前鋸筋3':.6,'膝蓋骨':.45,'膝蓋腱':0.,'縫工筋':.6,'腸脛靱帯':.5,'円回内筋':.6,('三角筋前部','三角筋中部'):.6,('三角筋中部','三角筋後部'):.6}   # 控えめにする線
def valleys(B,V,F,level,contour,split,lo=30,hi=88,wmax=5.2,part=None):
    """筋肉の谷 -> [(折れ線, 半幅)]。折れ角 lo 度未満は線にしない"""
    W=np.stack(B.fields(tuple(V.T))); lab=W.argmin(0); a=lab[F]; pr=np.unique(np.sort(np.r_[a[:,[0,1]],a[:,[1,2]]],1),axis=0); pr=pr[pr[:,0]!=pr[:,1]]; out=[]
    for i,j in pr:
        near=np.minimum(W[i],W[j])-W.min(0)<3; f=F[near[F].all(1)]
        if len(f)<4: continue
        for P in contour(V,f,W[i]-W[j]):
            w=np.stack(B.fields(tuple(P.T))); ok=np.minimum(w[i],w[j])<=w.min(0)+.4
            for q in split(P,ok,9):
                if len(q)<6: continue
                for _ in range(30): q[1:-1]=q[1:-1]*.5+(q[:-2]+q[2:])*.25
                e=.8; g=[]
                for m in (i,j): g.append(np.stack([np.asarray(B.fields(tuple((q+e*d).T))[m]-B.fields(tuple((q-e*d).T))[m]) for d in np.eye(3)],1))
                c=(g[0]*g[1]).sum(1)/(np.linalg.norm(g[0],axis=1)*np.linalg.norm(g[1],axis=1)+1e-9); an=np.degrees(np.arccos(np.clip(c,-1,1)))
                L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; k=np.exp(-((L[:,None]-L[None])/7)**2); an=(k@an)/k.sum(1); h=np.clip((an-lo)/(hi-lo),0,1)**1.15*wmax
                a_,b_=B.names[i],B.names[j]; m=min(SOFT.get(a_,1),SOFT.get(b_,1))*SOFT.get((a_,b_),1); h=h*m
                if '大胸筋' in (a_,b_) and '土台' in (a_,b_): h=h*np.clip((q[:,1]-452)/22,0,1)       # 胸の上側は鎖骨へ溶け込ませる
                if '腹直筋' in (a_,b_): h=h*np.clip((np.abs(q[:,0])-16)/10,0,1)*np.where(q[:,1]<515,.6,1.)   # 中央は白線(中心線)だけにする
                out.append((q,h,{a_,b_}))
    return [(q,h) for q,h,_ in out]
SHADE=.52                                                           # 影の量: 面がこれ以上下を向いた所を暗い肌色にする(1で影なし)
def shade(f,e=4.):
    """真上からの光で影になる所 <0。少し離れた点で傾きを測り、細かい凹凸は無視する"""
    def g(p):
        d=[f(tuple(p[i]+e*(i==k) for i in range(3)))-f(tuple(p[i]-e*(i==k) for i in range(3))) for k in range(3)]
        return SHADE-d[1]/(np.sqrt(sum(x*x for x in d))+1e-6)
    return g
# ---- 描く線 ----
# 元の線画の1本1本を解剖学的に読み替え、起始・停止と筋の流れに沿って置き直したもの(本数は元と同程度)。
# 座標は、その向きから見た画面位置(u,y)。u=360 が体の中心。f=正面 b=背面 lf/lb=脚 a=腕の真横 g=脚の真横
LINES="""
stroke(f,[(360,400),(360,440),(360,482)],9,(1,1,.72))                                         # 胸骨: 左右の大胸筋の谷
stroke(f,[(360,489),(360,503),(360,516)],8,(1,0))                                         # 白線の上端: みぞおちへ抜ける
stroke(f,[(360,513),(360,560),(360,618)],7.5,(0,0))                                       # 白線
stroke(f,[(360,515),(348,511),(332,510.5),(316,514.5),(304,523),(298,534),(298.5,545),(306,554),(318,557.5),(332,558),(346,557),(360,555)],8,(0,0),sym=True)   # 腹直筋1段目: 上辺→外へふくらむ弧→くびれて下辺へ
stroke(f,[(308,555),(301,561),(298.5,571),(301,583),(309,592),(326,596),(344,595),(360,593)],8,(0,0),sym=True)   # 2段目: 1段目の下に潜り、また外へふくらむ
stroke(f,[(311,593),(304.5,600),(304,609),(307,620)],7.5,(0,0),sym=True)                    # 3段目: 帯の下へ
stroke(f,[(298,529.5),(288,531),(278,527),(270,519),(265,507)],6.5,(0,1),sym=True)            # 外腹斜筋・上のライン1段目: 腹筋の角から弧を描き、先が上へ跳ねる
stroke(f,[(270,518),(260,515),(251,510),(242,501)],6.5,(0,1),sym=True)                        # 上のライン2段目: 1段目の途中から継いで脇へ
stroke(f,[(288,563),(280,557),(273,549),(268,537)],6.5,(1,1,.55),sym=True)                    # 下のライン1段目
stroke(f,[(272,546),(262,541),(255,535),(248,525)],6.5,(0,1),sym=True)                        # 下のライン2段目
stroke(f,[(175,406),(167,419),(164,433),(164,446)],6.3,(1,0),sym=True)                       # 三角筋前部の縁(縦)
stroke(f,[(164,446),(182,444),(204,440)],6.3,(0,0),sym=True)                               # 三角筋前部の縁(横): 大胸筋の弧へつながる
stroke(f,[(157,452),(140,464),(128,484),(122,508)],8.5,(1,1,.5),sym=True)                  # 上腕二頭筋と三頭筋の境: 力こぶの丸み
stroke(f,[(114,523),(117,543),(111,565),(98,585)],8,(1,1,.45),sym=True)                    # 前腕の丸み
stroke(b,[(360,395),(360,500),(360,606)],7.5,(0,1))                                       # 背骨
stroke(b,[(222,405),(209,420),(203,437),(207,457),(221,473),(242,480),(263,474),(278,457),(286,434)],8.2,(1,1,.5),sym=True)                # 肩甲骨の下角(棘下筋・大円筋)
stroke(b,[(301,424),(318,460),(336,496),(349,528)],7.7,(1,1,.42),sym=True)                            # 僧帽筋下部の縁
stroke(b,[(246,512),(264,545),(287,575),(307,597)],8.2,(1,1,.42),sym=True)                            # 広背筋の下縁
stroke(b,[(160,438),(180,440),(204,438)],8.8,(1,1,.42),sym=True)                            # 三角筋後部の縁
stroke(b,[(318,532),(318,556),(322,588)],7.5,(1,1,.4),sym=True)                            # 脊柱起立筋の外縁
stroke(b,[(150,454),(131,467),(119,487),(115,508)],8.8,(1,1,.42),sym=True)                            # 上腕三頭筋の長頭と外側頭の割れ目
stroke(b,[(76,537),(65,556),(57,581)],7.7,(1,1,.42),sym=True)                                         # 指伸筋の流れ
stroke(b,[(110,553),(104,568),(88,584)],7.2,(1,1,.42),sym=True)                                    # 尺側手根屈筋
stroke(lf,[(256,875),(248.5,886),(246.5,898),(250,911),(259,924)],7.5,(1,1,.5),sym=True)   # 膝蓋骨の外側を囲む弧
stroke(lf,[(289,895),(286,909),(276,924)],7,(1,1,.4),sym=True)                              # 膝蓋骨の内側を囲む弧
stroke(lf,[(268,855),(272,868),(282,883),(297,893)],8,(1,1,.6),sym=True)                    # 内側広筋: 膝上の涙型の下縁
stroke(lf,[(292,933),(280,953),(273,975),(271,1004)],8,(1,1,.45),sym=True)                  # すねとふくらはぎの境
stroke(lb,[(268,850),(259,868),(255,886),(258,900),(266,908)],8,(1,1,.55),sym=True)         # 大腿二頭筋の腱: 膝裏の外側
stroke(lb,[(300,882),(299,898),(293,909),(284,914)],7,(1,1,.5),sym=True)                    # 半腱様筋の腱: 膝裏の内側
stroke(lb,[(232,950),(224.5,970),(225,990),(233,1007)],8,(1,1,.5),sym=True)                 # 腓腹筋外側頭の丸み
"""
