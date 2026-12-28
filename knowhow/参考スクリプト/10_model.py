"""筋肉ニワトリの造形本体。寸法はすべて参照動画のピクセル単位で書く。
座標: x=画面右(中心0) / y=画面下(動画のy) / d=手前(正面方向)
回転は使わず、パーツごとの寸法表と陰関数(SDF)からメッシュを作る。
"""
import numpy as np, sys, json, os
from skimage import measure
from scipy.interpolate import PchipInterpolator as P
sys.path.insert(0, 'scripts')
from raster import raster

LINE = 6.0   # 外側に見える輪郭線の太さ(px)。寸法表は線を含む外形なので、本体はこの分だけ内側に作る
from colors import RGB

# ---------- 寸法表 ----------
# 胴: y, 半幅, 前d, 後d
TORSO = [(296,52,30,-52),(325,80,36,-70),(350,126,36,-92),(375,144,40,-114),(400,153,50,-130),(440,157,86,-138),(490,149,108,-130),
         (520,138,104,-117),(550,122,101,-98),(580,110,98,-82),(605,105,90,-74),(660,96,72,-62)]
# 腕(画面左側): y, 外x, 内x, 前d, 後d
ARM = [(330,-165,-122,-22,-72),(345,-203,-116,5,-98),(362,-218,-112,18,-108),(382,-231,-112,25,-115),(405,-237,-114,26,-116),(424,-235,-120,24,-114),(442,-260,-128,22,-113),
       (462,-273,-136,24,-110),(482,-279,-141,34,-105),(500,-283,-143,44,-97),(520,-304,-150,54,-87),(540,-320,-170,61,-81),(560,-328,-194,66,-76),
       (590,-338,-204,69,-63),(612,-344,-216,68,-46),(630,-349,-234,67,-28),(645,-354,-258,66,-14),(662,-358,-280,64,-6),(680,-360,-292,62,0)]
# 脚(画面左側)
LEG = [(740,-138,-14,70,-66),(780,-150,-15,76,-82),(820,-152,-20,78,-86),(860,-146,-30,68,-78),(885,-133,-42,60,-48),(900,-146,-42,55,-55),
       (925,-155,-33,40,-88),(950,-157,-28,36,-98),(975,-155,-30,34,-98),(1000,-146,-42,28,-88),(1020,-141,-58,23,-68),
       (1040,-132,-61,14,-62),(1060,-126,-68,9,-61),(1090,-122,-72,6,-60),(1120,-124,-72,7,-60),(1140,-131,-68,11,-62),(1160,-140,-68,18,-62)]

HOOD=[(105,-10,10,0,-26),(109,-30,30,10,-44),(118,-50,50,22,-60),(135,-68,68,29,-73),(165,-87,87,30,-88),(200,-102,102,28,-100),(250,-119,119,26,-111),(300,-133,133,24,-124),(352,-140,140,20,-134)]
# 検査で自動調整した寸法があれば上書きする
TAB=dict(TORSO=TORSO,ARM=ARM,LEG=LEG,HOOD=HOOD)
if os.path.exists('work/fit.json'):
    for k,v in json.load(open('work/fit.json')).items(): TAB[k][:]=[tuple(x) for x in v]

# ---------- 陰関数 ----------
def ell(p, c, r):
    q = [(p[i]-c[i])/r[i] for i in range(3)]
    k0 = np.sqrt(q[0]**2+q[1]**2+q[2]**2); k1 = np.sqrt(sum((q[i]/r[i])**2 for i in range(3)))+1e-9
    return k0*(k0-1)/k1
def cap(p, a, b, ra, rb):
    a=np.array(a,float); b=np.array(b,float); ab=b-a
    t=np.clip(sum((p[i]-a[i])*ab[i] for i in range(3))/(ab@ab),0,1)
    return np.sqrt(sum((p[i]-a[i]-t*ab[i])**2 for i in range(3)))-(ra+(rb-ra)*t)
def smin(a,b,k):
    h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def smax(a,b,k): return -smin(-a,-b,k)
def loft(p, tab, n=2.2, ends=8):
    """高さごとの断面(楕円)を滑らかにつないだ立体"""
    t=np.array(tab,float); y=np.clip(p[1],t[0,0],t[-1,0])
    f=[P(t[:,0],t[:,i])(y) for i in range(1,5)]
    cx,rx,cd,rd=(f[0]+f[1])/2,np.abs(f[1]-f[0])/2,(f[2]+f[3])/2,np.abs(f[2]-f[3])/2
    k=(np.abs((p[0]-cx)/rx)**n+np.abs((p[2]-cd)/rd)**n)**(1/n)
    return smax((k-1)*np.minimum(rx,rd), np.maximum(t[0,0]-p[1],p[1]-t[-1,0]), ends)

def f_torso(p):
    ax=(np.abs(p[0]),p[1],p[2])
    s=loft(p,[(y,-w,w,f,b) for y,w,f,b in TORSO],2.25)
    s=smin(s,ell(ax,(72,450,56),(82,51,65)),10)                     # 大胸筋
    for y,h,w,f in ((531,24,33,113),(573,20,32,109),(604,15,29,105)):  # 腹筋
        s=smin(s,ell(ax,(31,y,f-26),(w,h,26)),5)
    s=smin(s,ell(ax,(78,440,-88),(66,46,47)),16)                    # 肩甲骨まわり
    s=smax(s,-cap(p,(0,420,-150),(0,590,-88),9,7),12)               # 背骨の溝
    return s
def f_arm(p): return smin(loft(p,ARM,2.1,14), ell(p,(-182,398,-34),(60,62,72)),14)
# 指: 付け根, 第二関節, 指先, 太さ(付け根/関節/先)
FINGERS=[((-368,726,96),(-388,768,109),(-387,803,113),(22,21.5,18.5)),((-377,731,71),(-395,776,83),(-391,815,88),(22.5,22,19)),
         ((-374,731,46),(-391,775,56),(-388,812,62),(22.5,21.5,19)),((-361,724,23),(-377,762,31),(-376,795,37),(21,20,17.5))]
THUMB=[((-322,684,50),28),((-303,720,86),23.5),((-303,755,102),20)]
def bend(p,a,b,c,q,n=5):
    """付け根a・関節b・先cを通る曲線に沿った、角のない指"""
    a,b,c=(np.array(v,float) for v in (a,b,c)); u=np.linspace(0,1,n+1); m=2*b-(a+c)/2; m=b+(m-b)*.8
    X=[(1-s)**2*a+2*s*(1-s)*m+s*s*c for s in u]; R=np.interp(u,[0,.5,1],q); g=None
    for k in range(n): d=cap(p,X[k],X[k+1],R[k],R[k+1]); g=d if g is None else np.minimum(g,d)
    return g
def f_finger(p,i): return bend(p,*FINGERS[i])
def f_hand(p,gk=5):                                               # gk=指の間の溝のなめらかさ(輪郭線の殻は大きくして、溝で折れないようにする)
    s=None
    for f in FINGERS:                                              # 手首から指の付け根へ広がる手のひら
        c=cap(p,(-328,666,30),f[0],32,24); s=c if s is None else smin(s,c,16)
    g=None
    for i in range(4): c=f_finger(p,i); g=c if g is None else smin(g,c,gk)      # 指の間は浅くなめらかな溝にする(鋭く折ると、線と輪郭線の殻が乱れる)
    s=smin(s,g,8)
    s=smin(s,ell(p,(-355,704,60),(30,38,46)),14)                  # 手の甲の丸み
    s=smin(s,ell(p,(-314,690,60),(29,36,32)),12)                   # 親指の付け根のふくらみ
    s=smin(s,bend(p,*[v for v,_ in THUMB],[v for _,v in THUMB]),7)
    # 手首: 腕と同じ断面で腕輪の中へ通し、口から先は手へ向かって細くする(腕輪との段差が大きいと、内側の黒い壁が太い線に見える)
    r=np.array(ARM,float); y=np.clip(p[1],r[0,0],r[-1,0]); arm=loft(p,ARM,2.1,14)
    u=p[1]+.33*(p[2]-P(r[:,0],(r[:,3]+r[:,4])/2)(y))-.5*(p[0]-P(r[:,0],(r[:,1]+r[:,2])/2)(y))   # 腕の芯から測った、腕輪の傾きに沿う高さ。口は653
    s=smin(s,np.maximum(arm+.8*np.maximum(u-655,0),636-u),12)
    return smax(s,arm-1.6*np.maximum(u-653,0),4)                   # 腕輪の中では腕の断面から出さない
def finger_gap(i):
    """隣り合う指の境目に、付け根側が細くなる線を引くための範囲"""
    y0=(FINGERS[i][0][1]+FINGERS[i+1][0][1])/2-6
    def f(p):
        p=(-np.abs(p[0]),p[1],p[2]); a,b=f_finger(p,i),f_finger(p,i+1)
        return np.maximum.reduce([np.abs(a-b)-np.clip((p[1]-y0)/4,0,8),y0-p[1],np.minimum(a,b)-4])   # 親指など離れた所は除く
    return f
def f_leg(p):
    s=loft(p,LEG,2.1,10)
    s=s+1.2*np.maximum(p[1]-1132,0)                                # 足環の中で細くして、すねの殻が足の甲から出ないようにする
    return smin(s,ell(p,(-93,893,38),(33,24,24)),12)               # 膝
TOES=(((-120,1170,0),(-165,1184,28),(-194,1196,44)),((-108,1168,4),(-108,1178,62),(-108,1206,94)),((-92,1170,0),(-52,1184,28),(-30,1196,44)))   # 外・中・内の指の芯
def f_foot(p):
    s=ell(p,(-105,1172,-20),(46,46,50))
    for a,m,b in TOES:
        s=smin(s,cap(p,a,m,26,22),14); s=smin(s,cap(p,m,b,22,22),8)
    s=smin(s,cap(p,(-107,1190,-20),(-109,1205,58),32,27),12)       # 足裏の厚み
    s=smin(s,cap(p,(-105,1176,-30),(-105,1200,-64),34,30),14)       # かかと
    if HIND: s=smin(s,cap(p,(-106,1184,-60),(-107,1189,-104),25,21),10)   # 後ろの指(三面図.png)
    s=smin(s,cap(p,(-108,1153,2),(-108,1179,64),24,22),10)          # 甲: 足首からつま先へ下る斜面(水平だと殻がのぞいて細い線になる)
    leg=loft(p,LEG,2.1,10); y=p[1]                                  # 付け根: すねと同じ断面の首で足環の中へ通す(足環の下端がきれいな1本の線になる)
    s=smin(s,np.maximum(leg,1127-y),10)
    s=smax(s,leg-2.2*np.maximum(y-1141,0),5)
    return smax(s,p[1]-1236,8)
HIND=True                                                        # 後ろの指と爪を付ける。軽量版(80番)は切っておき、111番で付ける
HINDCLAW=((-107,1192,-108),(-107,1207,-131),(-107,1226,-142),21,14,6)   # 後ろの爪: 根元・途中・先端の中心と、それぞれの半径
CLAWS=[((-197,1196,48),(-211,1219,62)),((-108,1208,100),(-108,1238,115)),((-27,1196,48),(-13,1219,62))]
def f_claws(p):
    s=None
    for a,b in CLAWS:
        c=cap(p,a,b,21,8); s=c if s is None else np.minimum(s,c)
    if HIND: a,m,b,ra,rm,rb=HINDCLAW; s=np.minimum(s,smin(cap(p,a,m,ra,rm),cap(p,m,b,rm,rb),4))
    return s
def f_head(p):
    ax=(np.abs(p[0]),p[1],p[2])
    s=ell(p,(0,190,2),(67,76,62))
    s=smin(s,cap(p,(0,230,0),(0,325,-8),61,54),20)
    s=smin(s,ell(ax,(62,210,24),(20,17,17)),6); s=smin(s,ell(ax,(57,237,27),(20,18,15)),5)  # 頬の房
    return smin(s,ell(p,(0,264,54),(28,34,25)),12)                 # あごの肉垂
def comb_side(y,z):
    """とさかを真横から見た輪郭(単冠)。後ろ・中央・前の3つの房が、1枚の根元から生える。元動画の真横のコマの実測"""
    def c(a,b,ra,rb):
        dy,dz=b[0]-a[0],b[1]-a[1]; t=np.clip(((y-a[0])*dy+(z-a[1])*dz)/(dy*dy+dz*dz),0,1); return np.hypot(y-a[0]-t*dy,z-a[1]-t*dz)-(ra+(rb-ra)*t)
    s=smin(c((64,-16),(108,-4),23.5,25),c((83,-45),(110,-16),19.5,23),5)     # 中央と後ろの房
    s=smin(s,c((83,31),(122,29),18.5,20),5)                            # 前の房
    s=smin(s,c((106,-26),(108,22),20,20),6); s=smin(s,c((122,-34),(126,20),16,20),6)   # 房をつなぐ土台と、頭に埋まる根元
    return smin(s,c((122,32),(150,43),18,10.5),6)                             # 額へのV字
def f_comb(p):
    """1枚の輪郭に丸みのある厚みを付けた板。根元ほど厚く、額の先は細い"""
    r=np.interp(p[1],[40,85,112,155],[17,19.5,21,9]); return np.hypot(np.maximum(comb_side(p[1],p[2])+r,0),p[0])-r
def f_beak1(p): return smax(smin(ell(p,(0,200,58),(29,31,34)),cap(p,(0,189,72),(0,204,99),23,9),10),p[1]-(203+np.maximum(p[2]-75,0)*.25),2)
def f_beak2(p): return smax(cap(p,(0,203,68),(0,219,79),26,10),199-p[1],2)
# 顔と頭巾の境目(yごとのd)。横から見たときの頬のもこもこはこの線で描く
FACE=P([105,112,119,127,136,150,172,190,200,211,221,226,237,244,250,330],[-14,-5,4,10,9,4,2,9,4,5,15,14,11,16,22,22])
FACE_OUT=P([105,130,150,172,200,240,250,330],[26,14,4,1,1,6,18,22])   # 外周側はなめらかにする
HEM=P([0,20,30,40,50,60,70,80,90,100,110,122,150],[352,351,350,348.5,346,342,333,322,313,309,306.5,305,303])   # 後ろの裾の高さ(中心からの距離ごと)。元動画の真後ろの実測
HEMW=6.5   # 裾の黒い縁取りの幅
def collar_top():
    """襟飾りの上面の高さを (x,奥行き) の表にする(式は build() の襟飾りと同じ)"""
    from scipy.interpolate import griddata,RegularGridInterpolator
    t,h=np.meshgrid(np.linspace(0,1,40),np.linspace(0,2*np.pi,240,endpoint=False)); c,s=np.cos(h),np.sin(h); a=np.abs(c); b=np.sin(np.pi*t)*7
    ix,iy,iz=60*s,299+3*c,np.where(c>0,76*c,68*c)-6; ox,oy,oz=149*s,324+76*a**1.7,np.where(c>0,100*a**3.2,139*c)-38*(1-a)*np.abs(s)
    x=ix+(ox-ix)*t+s*b*.5; y=iy+(oy-iy)*t-b*.6*(1-.6*a); z=iz+(oz-iz)*t+c*b*.7
    gx,gz=np.arange(-160,161,2.),np.arange(-170,111,2.); X,Z=np.meshgrid(gx,gz,indexing='ij'); q=np.c_[x.ravel(),z.ravel()]
    G=griddata(q,y.ravel(),(X,Z)); G=np.where(np.isnan(G),griddata(q,y.ravel(),(X,Z),'nearest'),G); G=(G+G[::-1])/2
    return RegularGridInterpolator((gx,gz),G,bounds_error=False,fill_value=None)
CTOP=None
def hood_hem(p):
    """見える布の下端(縁取りを含む)。後ろは中央が丸く垂れ、両脇は肩へS字に持ち上がる。襟に当たる所では襟の上に載る"""
    global CTOP
    if CTOP is None: CTOP=collar_top()
    t=np.clip((p[2]+80)/66,0,1); h=np.minimum(HEM(np.clip(np.abs(p[0]),0,150)),353-59*t*t*(3-2*t))+HEMW
    x,z=np.broadcast_arrays(p[0],p[2]); return smin(h,CTOP(np.stack([np.clip(x,-160,160),np.clip(z,-170,110)],-1))+1.5,4)
def hood_cloth(p):
    """頭巾の布の立体。後ろの下半分は、中央がゆるくふくらみ、裾の肩に当たる所が谷になってたわむ"""
    s=loft(p,[(y,a,b,60,c) for y,a,b,f,c in HOOD]+[(385,HOOD[-1][1],HOOD[-1][2],60,HOOD[-1][4])],2.2,10); x=np.abs(p[0])
    g=np.clip((p[1]-225)/105,0,1); g=g*g*(3-2*g)*np.clip((-45-p[2])/35,0,1)
    return s-g*(3*np.exp(-(x/52)**4)-6*np.exp(-((x-86)/15)**2))
def f_hood(p):
    yy=np.clip(p[1],105,330); t=np.clip((np.abs(p[0])-72)/18,0,1); cut=FACE(yy)*(1-t)+np.minimum(FACE_OUT(yy),FACE(yy)+20*(1-t))*t
    s=hood_cloth(p)
    s=smax(s,p[2]-cut-5,2)   # 5は輪郭線の内側ぶん
    return smax(s,p[1]-hood_hem(p)-LINE,4)   # 面は輪郭線の幅だけ内側にできるので、その分を足す
STRAP=None
def f_strap(p):
    d=STRAP(np.clip(p[1],230,410))
    q=[np.abs(p[0]+75)-(24-6),np.abs(p[1]-321)-(84-6),np.abs(p[2]-d+.4*(np.abs(p[0])-75))-(12-6)]
    return np.sqrt(sum(np.maximum(v,0)**2 for v in q))+np.minimum(np.maximum(np.maximum(q[0],q[1]),q[2]),0)-6
def strap_path():
    """垂れ布が頭巾・襟・胸の上に沿うよう、下地の表面を調べて経路を決める"""
    global STRAP
    from scipy.ndimage import gaussian_filter1d as gf
    sf=Surf(['collar','torso'],0); ys=np.arange(230,411,5.); z=[]
    for y in ys:
        v=[sf.at(np.array([u]),np.array([y]),0)[0,2]+.4*((360-u)-75) for u in (264,274,285,296,306)]; v=[a for a in v if np.isfinite(a)]; z.append(max(v+[0]))
    z=np.array(z); line=np.interp(ys,[230,245,300,410],[-4,0,30,z[ys<=400].max()+4]); d=np.maximum(line,np.where((ys>=300)&(ys<=400),z+6,0)); d=np.maximum.accumulate(d)
    STRAP=P(ys,gf(d,2,mode='nearest'))
def mesh(f, lo, hi, h=3.0, inset=LINE):
    g=[np.arange(lo[i],hi[i]+h,h,dtype=np.float32) for i in range(3)]
    v=f(np.meshgrid(*g,indexing='ij',sparse=False))
    V,F,_,_=measure.marching_cubes(v.astype(np.float32),-inset,spacing=(h,)*3); V=V+np.array(lo)
    return V,F[:, ::-1]
HULL={}; SKROWS=18
def sdf_part(name,f,lo,hi,h,mat,line=LINE,pair=False):
    """本体(内側)と輪郭殻(寸法表どおりの外形)を同じSDFから作る"""
    V,F=mesh(f,lo,hi,h,line); A,B=mesh(f,lo,hi,h*1.6,0)
    if pair:
        add2(name,V,F,mat,line); HULL[name+'_R']=(A,orient(A,B)); a,b=mirror(A,B); HULL[name+'_L']=(a,orient(a,b))
    else: add(name,V,F,mat,line); HULL[name]=(A,orient(A,B))
def orient(V,F):
    """面の向きを外向きに揃える(符号付き体積で判定)。x,y(下),dは左手系なので符号に注意"""
    V=V-V.mean(0); a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]
    return F if (np.cross(a,b)*c).sum()<0 else F[:,::-1]
def mirror(V,F): return V*np.array([-1,1,1]),F[:,::-1]
def normals(V,F):
    n=np.zeros_like(V); c=-np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for i in range(3): np.add.at(n,F[:,i],c)
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-9)
def grid(R, mats):
    """R[行,周]の点列から筒状メッシュを作る。matsは行間ごとの材質"""
    m,n,_=R.shape; F=[];M=[]
    for i in range(m-1):
        j=np.arange(n); k=(j+1)%n
        F+= [np.c_[i*n+j,i*n+k,(i+1)*n+k],np.c_[i*n+j,(i+1)*n+k,(i+1)*n+j]]; M+=[mats[i]]*(2*n)
    V=R.reshape(-1,3); F=np.concatenate(F); G=orient(V,F); return V,G,np.array(M)

parts={}  # 名前 -> (V,F,面ごとの材質名,輪郭線の太さ)
def add(name,V,F,mat,line=LINE):
    F=orient(V,F); parts[name]=(V,F,np.full(len(F),mat) if isinstance(mat,str) else mat,line)
def add2(name,V,F,mat,line=LINE):
    add(name+'_R',V,F,mat,line); add(name+'_L',*mirror(V,F),mat,line)

def paint(name,field,mat):
    """field<0 の範囲を指定材質で塗る。境界をまたぐ三角形は切り分けるのでギザギザにならない"""
    V,F,M,l=parts[name]; g=field((V[:,0],V[:,1],V[:,2])); g=np.where(np.abs(g)<1e-3,1e-3,g); neg=g[F]<0; k=neg.sum(1)
    V2=[V]; F2=[F[(k==0)|(k==3)]]; M2=[np.where(k==3,mat,M)[(k==0)|(k==3)]]; o=len(V)
    for want in (1,2):
        i=np.where(k==want)[0]
        if not len(i): continue
        odd=np.argmax(neg[i]==(want==1),axis=1); f=np.stack([F[i,(odd+q)%3] for q in range(3)],1); a,b,c=f.T
        ab=V[a]+(V[b]-V[a])*(g[a]/(g[a]-g[b]))[:,None]; ac=V[a]+(V[c]-V[a])*(g[a]/(g[a]-g[c]))[:,None]
        n=len(i); p=np.arange(n)+o; q=p+n; V2+=[ab,ac]; o+=2*n
        F2+=[np.c_[a,p,q],np.c_[p,b,c],np.c_[p,c,q]]; m=M[i]; w=np.full(n,mat); M2+=([w,m,m] if want==1 else [m,w,w])
    parts[name]=(np.concatenate(V2),np.concatenate(F2),np.concatenate(M2).astype(object),l)
TH=np.linspace(0,2*np.pi,96,endpoint=False)
def ring(cx,rx,cd,rd,y,n=2.2):
    c,s=np.cos(TH),np.sin(TH); e=2/n
    return np.c_[cx+rx*np.sign(s)*np.abs(s)**e, np.broadcast_to(y,TH.shape), cd+rd*np.sign(c)*np.abs(c)**e]
def bands(tab, spec, grow, tilt=0, n=2.1, back=0, tx=0):
    """腕輪・足輪。spec=[(y0,y1,材質)]。帯の境目に黒い線の行を挟む"""
    t=np.array(tab,float); f=[P(t[:,0],t[:,i]) for i in range(1,5)]
    def sec(y,g):
        yy=np.full(TH.shape,float(y))
        for _ in range(4):
            a,b,c,d=[q(yy) for q in f]; r=ring((a+b)/2,abs(b-a)/2+g,(c+d)/2,abs(c-d)/2+g,yy,n)
            v=r[:,2]-(c+d)/2; yy=y-tilt*v+tx*(r[:,0]-(a+b)/2)+back*(v/(abs(c-d)/2))**2
        r[:,1]=yy; return r
    rows=[sec(spec[0][0],-14)];m=['ink']
    for i,(a,b,c) in enumerate(spec):
        rows+=[sec(a,grow),sec(a+3,grow),sec(b-3,grow)]; m+=['ink',c,'ink']
    rows+=[sec(spec[-1][1],grow),sec(spec[-1][1],-14)]; m+=['ink']
    return grid(np.array(rows),m)

def fx(f): return lambda p:f((-np.abs(p[0]),p[1],p[2]))
def build():
    sdf_part('torso',f_torso,(-170,285,-150),(170,670,150),3.5,'skin',LINE,False)
    sdf_part('arm',f_arm,(-372,320,-126),(-98,690,84),3.5,'skin',LINE,True)
    sdf_part('hand',f_hand,(-426,606,-26),(-262,848,152),1.9,'skin',LINE,True)
    sdf_part('leg',f_leg,(-172,732,-98),(-4,1166,94),3.5,'skin',LINE,True)
    sdf_part('foot',f_foot,(-225,1130,-140),(0,1245,130),2.5,'skin',LINE,True)
    sdf_part('claws',f_claws,(-240,1160,-170),(14,1256,142),2,'claw',5,True)
    sdf_part('head',f_head,(-92,108,-68),(92,336,108),2,'skin',LINE,False)
    sdf_part('comb',f_comb,(-52,30,-68),(52,156,84),2,'skin',LINE,False)
    sdf_part('beak_upper',f_beak1,(-36,160,24),(36,226,128),1.5,'gold',4,False)
    sdf_part('beak_lower',f_beak2,(-32,190,30),(32,238,108),1.5,'gold',4,False)
    sdf_part('hood',f_hood,(-154,102,-140),(154,362,40),2.6,'cream',LINE,False)
    V,F,M=bands([(r[0],)+r[1:] for r in ARM],[(604,628,'gold'),(628,653,'teal')],-2,tilt=.33,tx=.5); add2('wristband',V,F,M,3)
    V,F,M=bands(LEG,[(1028,1057,'gold'),(1057,1084,'gold'),(1084,1110,'gold'),(1110,1138,'gold')],-2,back=-4); add2('ankleband',V,F,M)
    from spur import spur; V,F,M=spur(32,16); add2('spur',V,F,M,3)                       # 蹴爪
    # 襟飾り: 首元から肩へ垂れる円錐状の布
    c,s=np.cos(TH),np.sin(TH)
    outer=np.c_[149*s,324+76*np.abs(c)**1.7,np.where(c>0,100*np.abs(c)**3.2,139*c)-38*(1-np.abs(c))*np.abs(s)]; inner=np.c_[60*s,299+3*c,np.where(c>0,76*c,68*c)-6]
    def cr(t,l=0):
        r=inner+(outer-inner)*t; b=np.sin(np.pi*min(t,1))*7+l; r=r.copy(); r[:,1]-=b*.6*(1-.6*np.abs(c)); r[:,0]+=s*b*.5; r[:,2]+=c*b*.7; return r
    rows=[cr(0,-12)];m=['ink']; e=np.linspace(0,1,5)
    for i,k in enumerate(('teal','gold','teal','gold')):
        rows+=[cr(e[i]),cr(e[i]+.035)]; m+=['ink',k]
        for q in (.33,.66): rows.append(cr(e[i]+.035+q*.18)); m.append(k)
        rows.append(cr(e[i+1]-.035)); m.append('ink')
    m[-1]='ink'; rows+=[cr(1),cr(1,-14),cr(0,-12)]; m+=['ink','ink']
    add('collar',*grid(np.array(rows),m))
    strap_path(); sdf_part('strap',f_strap,(-106,228,0),(-46,412,170),2,'cream',LINE,True)
    # 腰布
    SK=[(630,107,91,-82),(660,120,93,-95),(700,138,95,-106),(750,152,97,-113),(790,160,98,-118)]
    t=np.array(SK,float); f=[P(t[:,0],t[:,i]) for i in (1,2,3)]; rows=[]
    for y in [630,630]+list(np.linspace(632,790,SKROWS))+[790]:
        w,a,b=[q(y) for q in f]; r=ring(0,w-LINE,(a+b)/2,(a-b)/2-LINE,y,2.3); u=(y-630)/160
        r[:,1]+=u*(14-24*(r[:,0]/w)**2); rows.append(r)
    top=rows[0].copy(); top[:,[0,2]]*=.05; rows[0]=top; bt=rows[-1].copy(); bt[:,[0,2]]*=.05; bt[:,1]=780; rows[-1]=bt
    m=['cream']*(len(rows)-1); m[-1]='ink'; rows.insert(-2,rows[-2]-np.array([0,6,0])); m.insert(-1,'ink'); add('skirt',*grid(np.array(rows),m))
    rows=[];
    for y,g in ((603,-14),(603,-3),(608,-2),(620,-1),(633,-2),(638,-3),(638,-16)):
        r=ring(0,109+g,6,91+g,y,2.3); r[:,1]+=5*np.cos(TH); rows.append(r)
    rows.append(rows[0]); add('belt',*grid(np.array(rows),['ink','ink','gold','gold','ink','ink','ink']))
    # 前垂れ: 薄い板を少し湾曲させる
    def apron(w0,w1,y0,y1,d0,th,mat,name,rnd,line):
        n=24;yy=np.linspace(y0,y1,30);G=[]
        for y in yy:
            u=(y-y0)/(y1-y0); w=w0+(w1-w0)*u
            sq=max(0,(y-(y1-rnd))/rnd); w-=rnd*(1-np.sqrt(max(0,1-sq**2)))*.8
            x=np.linspace(-1,1,n)*w; drop=7*(1-(x/w1)**2)*u
            G.append(np.c_[x,y+drop,d0+4*u-(x/60)**2*7])
        G=np.array(G); B=G.copy(); B[...,2]-=th
        loop=lambda A,Bk:np.concatenate([A,Bk[:, ::-1]],1)
        R=loop(G,B); cen=lambda r:np.repeat(r.mean(0,keepdims=True),r.shape[0],0)
        R=np.concatenate([cen(R[0])[None],R,cen(R[-1])[None]]); add(name,*grid(R,[mat]*(len(R)-1)),line)
    apron(43,56,640,861,110,14,'gold','apron',12,3)
    def edge(p):
        x,y=np.abs(p[0]),p[1]; w=43+13*(y-640)/221; rr=14
        q0,q1=x-(w-rr),y-(861+7*(1-(x/56)**2)-rr); front=110+4*(y-640)/221-(x/60)**2*7
        return np.where(p[2]<front-4,-10,np.sqrt(np.maximum(q0,0)**2+np.maximum(q1,0)**2)+np.minimum(np.maximum(q0,q1),0)-rr)
    paint('apron',lambda p:-edge(p)-5,'ink'); paint('apron',lambda p:edge(p)+20,'ink'); paint('apron',lambda p:edge(p)+26,'teal')
    # パーツ同士の交わり目に線を入れる
    paint('hood',f_comb,'ink'); paint('hood',f_head,'ink')
    paint('hood',lambda p:np.maximum.reduce([250-p[1],p[1]-318,np.abs(np.abs(p[0])-95)-np.clip((p[1]-250)/8,0,3.2),8-p[2]]),'ink')
    paint('comb',f_hood,'ink'); paint('head',lambda p:p[2]-FACE(np.clip(p[1],105,330))-4,'ink'); paint('head',lambda p:307-p[1],'ink')
    paint('collar',f_hood,'ink')
    for n in ('collar','torso'): paint(n,fx(f_strap),'ink')
    paint('head',f_beak1,'ink'); paint('head',f_beak2,'ink'); paint('head',f_comb,'ink'); paint('beak_lower',f_beak1,'ink')
    for q in 'RL':
        paint('leg_'+q,lambda p:p[1]-(805-24*(p[0]/160)**2),'ink')     # 腰布の裾の線
        paint('foot_'+q,fx(f_claws),'ink')
        for i in range(3): paint('hand_'+q,finger_gap(i),'ink')

# ---------- 筋肉の線・目など、表面に貼り付けるメッシュ ----------
class Surf:
    """ある向きから見た表面の位置を引けるようにする"""
    def __init__(s,names,yaw):
        s.c,s.s=np.cos(np.radians(yaw)),np.sin(np.radians(yaw)); V=[];F=[];o=0
        for n in names: V.append(parts[n][0]);F.append(parts[n][1]+o);o+=len(V[-1])
        V=np.concatenate(V);F=np.concatenate(F)
        q=np.c_[(V[:,0]*s.c-V[:,2]*s.s+450)*2,V[:,1]*2,V[:,0]*s.s+V[:,2]*s.c]
        s.z,_=raster(q.astype(np.float32),F.astype(np.int32),np.zeros(len(F),np.int32),1800,2560,False)
    def at(s,u,y,lift):
        i=np.clip((u+90)*2,0,1798.); j=np.clip(y*2,0,2558.); a=i.astype(int); b=j.astype(int); fa=i-a; fb=j-b
        q=[s.z[b,a],s.z[b,a+1],s.z[b+1,a],s.z[b+1,a+1]]; ok=np.min(q,0)>-1e8
        z=np.where(ok,(q[0]*(1-fa)+q[1]*fa)*(1-fb)+(q[2]*(1-fa)+q[3]*fa)*fb,np.nan)
        z=z+lift; w=u-360
        return np.stack([w*s.c+z*s.s,y,-w*s.s+z*s.c],-1)
ink=[]
def stroke(sf,pts,w=8,taper=(1,1),lift=1.6,sym=False,name='skin'):
    p=np.array(pts,float); t=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
    n=max(8,int(t[-1]/3)); q=np.linspace(0,t[-1],n)
    from scipy.interpolate import CubicSpline,interp1d
    c=(CubicSpline(t,p) if len(p)>2 else interp1d(t,p,axis=0))(q); g=np.gradient(c,axis=0); g/=np.linalg.norm(g,axis=1,keepdims=True)
    u=q/t[-1]; ww=np.full(n,w/2.)
    if taper[0]: ww*=np.clip(u/.4,.12,1)**.7
    if taper[1]: ww*=np.clip((1-u)/.4,.12,1)**.7
    k=np.linspace(-1,1,5)
    # 斜めの面では線が太く伸びるので、その分だけ細くする
    A=sf.at(c[:,0]-g[:,1]*2,c[:,1]+g[:,0]*2,0); B=sf.at(c[:,0]+g[:,1]*2,c[:,1]-g[:,0]*2,0); st=np.linalg.norm(A-B,axis=1)/4; ww=ww/np.clip(np.nan_to_num(st,nan=4.),1,4)**1.25
    X=c[:,None,0]-g[:,None,1]*k*ww[:,None]; Y=c[:,None,1]+g[:,None,0]*k*ww[:,None]
    for m in ((0,1) if sym else (0,)):
        r=sf.at(720-X if m else X,Y,lift)
        if r is None: continue
        i,j=np.meshgrid(np.arange(n-1),np.arange(4),indexing='ij'); a=(i*5+j).ravel()
        F=np.concatenate([np.c_[a,a+1,a+6],np.c_[a,a+6,a+5]]); v=r.reshape(-1,3); z=v@np.array([sf.s,0,sf.c])
        F=F[np.ptp(z[F],axis=1)<7]; v=np.nan_to_num(v)
        if len(F): face(sf,v,F,'ink')
def face(sf,V,F,mat):
    # 視線の方を向くように面を揃える
    N=-np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); 
    if (N@np.array([sf.s,0,sf.c])).sum()<0: F=F[:,::-1]
    ink.append((V,F,mat))
def disc(sf,u,y,a,b,mat,lift):
    R=[];n=40;th=np.linspace(0,2*np.pi,n,endpoint=False);rs=np.linspace(0,1,6)
    U=u+a*rs[:,None]*np.cos(th);Y=y+b*rs[:,None]*np.sin(th); V=sf.at(U,Y,lift).reshape(-1,3);F=[]
    for i in range(5):
        j=np.arange(n);k=(j+1)%n;F+=[np.c_[i*n+j,i*n+k,(i+1)*n+k],np.c_[i*n+j,(i+1)*n+k,(i+1)*n+j]]
    face(sf,V,np.concatenate(F),mat)

def lines():
    B=['torso','arm_R','arm_L']; L=['leg_R','leg_L']; f=Surf(B,0); b=Surf(B,180); lf=Surf(L,0); lb=Surf(L,180)
    # 正面(画面左半分を書き、左右対称に複製)
    stroke(f,[(361,405),(361,455),(360,472)],8,(0,0))
    stroke(f,[(228,385),(208,410),(206,440),(220,470),(255,488),(300,491),(338,482),(360,463)],9,(1,0),sym=True)
    stroke(f,[(361,488),(361,560),(361,616)],7,(1,0))
    for q in ([(360,508),(325,508),(302,518),(296,535),(304,551),(330,554),(360,553)],[(304,553),(299,572),(308,588),(332,592),(360,591)],[(308,592),(303,604),(309,616)]): stroke(f,q,7,(0,0),sym=True)
    for q in ([(240,500),(262,517),(294,526)],[(244,524),(262,540),(285,557)],[(175,407),(165,425),(164,446),(205,442)],[(156,453),(135,475),(122,508)],
              [(113,525),(117,545),(110,570),(99,585)],[(58,528),(54,558)],[(124,424),(130,437),(139,445)],[(97,497),(80,505),(68,520)],[(133,544),(143,554),(160,556)]): stroke(f,q,7,sym=True)
    # 背面(背面フレームの画面左半分を対称に)
    stroke(b,[(358,400),(358,500),(358,602)],7,(0,0))
    for q in ([(225,402),(207,425),(206,452),(225,474),(250,480),(280,470),(296,434)],[(296,434),(307,465),(326,490)],[(248,553),(275,560),(292,578),(300,602)],
              [(160,438),(205,436),(223,406)],[(150,455),(130,475),(116,508)],[(90,498),(68,520)],[(75,538),(62,560),(56,583)],[(110,555),(100,570),(88,584)],[(134,552),(148,556),(158,557)]): stroke(b,q,7,sym=True)
    for q in ([(264,852),(275,875),(295,889)],[(250,873),(242,895),(254,918)],[(284,897),(280,910),(271,921)],[(288,930),(270,965),(266,1000)],[(224,972),(219,995),(224,1022)]): stroke(lf,q,7,sym=True)
    for q in ([(265,846),(250,872),(253,890),(262,905)],[(227,940),(219,970),(225,1006)]): stroke(lb,q,7,sym=True)
    # 側面(腕)
    for yaw,m,n in ((90,0,'arm_L'),(270,1,'arm_R')):
        a=Surf([n],yaw); X=lambda q:[(720-x if m else x,y) for x,y in q]
        for q in ([(407,397),(392,405),(385,416)],[(355,380),(358,410),(363,440)],[(383,430),(395,455),(393,470)],[(400,508),(393,535),(377,560)]): stroke(a,X(q),7)
        g=Surf(['leg_L' if not m else 'leg_R'],yaw); stroke(g,X([(430,945),(432,970),(420,992)]),6); stroke(g,X([(300,862),(320,884),(338,893),(362,884)]),6)
    # 手
    h=Surf(['hand_R','hand_L'],0)
    stroke(h,[(37,700),(41,712),(43,724)],6,sym=True)
    for nm,yw,m in (('hand_L',218,0),('hand_R',142,1)):             # 手のひらのしわ
        pm=Surf([nm],yw)
        for q in ([(141,681),(139,703),(107,728)],[(139,703),(150,709),(164,713)]): stroke(pm,[(720-x if m else x,y) for x,y in q],6,(1,1))
    hd=Surf(['head'],0); stroke(hd,[(338,240),(332,262),(341,281),(360,288),(379,281),(388,262),(382,240)],7)
    sk=Surf(['skirt'],0); stroke(sk,[(295,670),(276,705),(246,740)],7,sym=True)
    # 目(斜め前を向けて貼る)と乳首
    for yaw,sx in ((32,1),(-32,-1)):
        e=Surf(['head'],yaw); c=np.cos(np.radians(yaw)); s=np.sin(np.radians(yaw)); dd=40
        u=360+sx*39*c-dd*s
        for r,mat,l in ((16.5,'gold',1.2),(12.5,'ink',2),(10,'teal',2.8)): disc(e,u,174,r*1.13,r,mat,l)
    for x in (253,467):
        disc(f,x,460,10.5,10,'ink',1.6); disc(f,x,460,6,5.5,'nip',2.4)

def main():
    build(); lines()
    V=[];F=[];M=[];o=0
    for v,f,m in ink: V.append(v);F.append(f+o);M+=[m]*len(f);o+=len(v)
    out={}; names=list(RGB)
    for k,(v,f,m,l) in parts.items():
        out[k+'|V']=v.astype(np.float32);out[k+'|F']=f.astype(np.int32);out[k+'|M']=np.array([names.index(x) for x in m],np.int32);out[k+'|L']=np.float32(l)
        n=normals(v,f); a,b=HULL.get(k,(v+n*l,f));
        if k.startswith('spur'): a=a.copy(); i=np.r_[0:128,len(v)-2]; a[i]=v[i]+(v[:128].mean(0)-v[i])*.25   # 蹴爪の根元の殻は内側へ縮めて、足環の表面に線くずを出さない
        out[k+'|N']=n.astype(np.float32); out[k+'|HV']=a.astype(np.float32); out[k+'|HF']=b[:,::-1].astype(np.int32)
    v=np.concatenate(V);f=np.concatenate(F);out['ink|V']=v.astype(np.float32);out['ink|F']=f.astype(np.int32);out['ink|M']=np.array([names.index(x) for x in M],np.int32);out['ink|L']=np.float32(0);out['ink|N']=normals(v,f).astype(np.float32)
    np.savez('work/model.npz',**out); print('parts',len(parts)+1,'tris',sum(len(p[1]) for p in parts.values())+len(f))
if __name__=='__main__': main()
