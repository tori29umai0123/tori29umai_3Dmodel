"""お部屋デートの背景(ピンクとミントの、落ち着いた一人暮らしの部屋)を作る: blender -b output_render/muscle_chicken_date_combined.blend -P scripts/113_room.py -- 出力.blend [背景の連番の出力先 コマ,コマ,…]
家具の位置は 間取り.svg の座標(1目盛り=9単位=約1.3cm、北=図の上)をそのまま使う。座面とベッドの高さだけは人物の動きに合わせてあるので変えない。
- 部屋は1つで、カットごとに部屋のほうを動かし、キャラクターをソファーやベッドの上に合わせる(キャラクターの動きとカメラは変えない)
- カメラと人物の間にある家具は、そのカットだけ隠す。壁は裏から見ると消える
- 色は材質色だけ。線は、角に沿わせた細い棒と、裏返した殻で引く(人物の線より細くする)"""
import bpy,bmesh,sys,math,numpy as np
from mathutils import Vector as V,Matrix
A=sys.argv[sys.argv.index('--')+1:]; OUT=A[0]; S=1.8/1210; K=9.; CUT=90; BED=330.; LW=2.1; sc=bpy.context.scene; cam=sc.camera
# カットごとの (人物の原点に来る図の位置x,y, 床からの高さ, 部屋の回転)。回転は 0=図の下が手前、-90=図の右が手前、90=図の左が手前
PUT=[(66.7,128,-12,-90),(66.7,128,-12,-90),(272.5,120,-BED-35,0),(277,110,-BED-50,90),(272.5,124,-BED-70,0)]
old=set(bpy.data.objects); col=bpy.data.collections.new('Room'); sc.collection.children.link(col); root=bpy.data.objects.new('RoomRoot',None); col.objects.link(root)
MT={}
def mat(c,cull=False):
    k=(c,cull)
    if k not in MT:
        m=bpy.data.materials.new('Room_'+c); m.use_nodes=True; n=m.node_tree; n.nodes.clear(); e=n.nodes.new('ShaderNodeEmission'); r=[int(c[i:i+2],16)/255 for i in (0,2,4)]; r=[x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in r]; e.inputs[0].default_value=(*r,1); n.links.new(e.outputs[0],n.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.use_backface_culling=cull; m.shadow_method='NONE'; m.diffuse_color=(*r,1); MT[k]=m
    return MT[k]
INK='4b332c'; OBJ={}
w=lambda x,y,z:V((x*K,-y*K,z))*S                                                            # 図の座標と高さ → 部屋の座標
class Part:
    """1つの家具。形を足していき、最後に線を付けて1つの物にする。ln: 3=外側の線だけ(丸い物) 2=角の線+外側の線 1=角の線だけ(薄い板) 0=線なし(模様)"""
    def __init__(s,name): s.n=name; s.f=[]
    def add(s,P,F,c,ln=2): s.f.append((P,F,c if isinstance(c,list) else [c]*len(F),ln)); return s
    def ext(s,fr,Q,w0,w1,c,side=None,ln=None,rot=0):
        """輪郭Qを、面frの上で w0 から w1 まで厚みを付ける"""
        ln=ln if ln is not None else 2 if w1-w0>60 else 1; Q=ccw(turn(Q,rot)); m=len(Q); P=[fr(u,v,w0) for u,v in Q]+[fr(u,v,w1) for u,v in Q]; return s.add(P,[tuple(range(m))[::-1],tuple(range(m,2*m))]+[(i,(i+1)%m,m+(i+1)%m,m+i) for i in range(m)],[c,c]+[side or c]*m,ln)
    def flat(s,fr,Q,z,c,ln=0,rot=0): Q=ccw(turn(Q,rot)); return s.add([fr(u,v,z) for u,v in Q],[tuple(range(len(Q)))],c,ln)
    def ball(s,fr,c,h,col,e=1.,e2=1.,n=24,m=12,rot=0,ln=3):
        """丸いかたまり。c=中心 h=半分の大きさ e,e2=1でだ円、小さいほど四角くふくらむ"""
        g=lambda v,e:math.copysign(abs(v)**e,v); P=[]; a_=math.radians(rot)
        for i in range(1,m):
            a=math.pi*(i/m-.5)
            for j in range(n): b=2*math.pi*j/n; k=g(math.cos(a),e2); x,y,q=h[0]*k*g(math.cos(b),e),h[1]*k*g(math.sin(b),e),h[2]*g(math.sin(a),e2); P.append(fr(c[0]+x*math.cos(a_)-y*math.sin(a_),c[1]+x*math.sin(a_)+y*math.cos(a_),c[2]+q))
        P+=[fr(c[0],c[1],c[2]-h[2]),fr(c[0],c[1],c[2]+h[2])]; k=(m-1)*n; F=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(m-2) for j in range(n)]+[(k,(j+1)%n,j) for j in range(n)]+[(k+1,(m-2)*n+j,(m-2)*n+(j+1)%n) for j in range(n)]; return s.add(P,F,col,ln)
    def lathe(s,x,y,R,c,n=24,ln=2):
        """R=[(半径,高さ)…] をぐるりと回した形"""
        m=len(R); P=[w(x+r*math.cos(2*math.pi*j/n)/K,y-r*math.sin(2*math.pi*j/n)/K,z) for r,z in R for j in range(n)]; return s.add(P,[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(m-1) for j in range(n)]+[tuple(range(n))[::-1],tuple(range((m-1)*n,m*n))],c,ln)
    def line(s,fr,Q,z,wd=3.,c=INK):
        """面に貼った細い線"""
        for (a,b),(d,e) in zip(Q,Q[1:]):
            l=math.hypot(d-a,e-b) or 1; x,y=-(e-b)/l*wd/2,(d-a)/l*wd/2; ex,ey=(d-a)/l*wd*.3,(e-b)/l*wd*.3; s.flat(fr,[(a+x-ex,b+y-ey),(a-x-ex,b-y-ey),(d-x+ex,e-y+ey),(d+x+ex,e+y+ey)],z,c)
        return s
    # ---- よく使う小物 ----
    def leaves(s,fr,n,L,wd,cs=('9cc79a','84b98a'),tl=(16,34,52),turn0=10):
        """根元 fr(0,0,0) から広がる葉。L=長さ"""
        O=fr(0,0,0)
        for i in range(n):
            k=i%len(tl); l=L*(1,.86,.7)[k%3]; M=Matrix.Translation(O)@Matrix.Rotation(math.radians(i*360/n*1.62+turn0),4,'Z')@Matrix.Rotation(math.radians(tl[k]),4,'Y'); s.ball(lambda u,v,q:M@(V((q,u,v))*S),(0,l*.62,0),(wd,l*.38,wd*.2),cs[i%len(cs)],n=16,m=10); s.ball(lambda u,v,q:M@(V((q,u,v))*S),(0,l*.15,0),(3.5,l*.18,3.5),cs[-1],n=8,m=6)
        return s
    def books(s,fr,u,B,d=110):
        """立てて並べた本。B=[(厚み,高さ,色)…]"""
        for a,h,c in B: s.ext(fr,at_(rr(a/2,h/2,3,2),u+a/2,h/2),-d/2,d/2,c); s.flat(fr,at_(rr(a/2-3,5,1,1),u+a/2,h*.8),d/2+1,'fffdf8'); u+=a+2
        return s
    def art(s,fr,u,v,a,b,kind,c='e6bd8a'):
        """額に入れた絵。kind: leaf=植物の版画 arch=重なるアーチ hill=丘と月"""
        o=lambda q:at_(q,u,v); s.ext(fr,o(rr(a,b,4,2)),2,16,c); s.flat(fr,o(rr(a-9,b-9,2,2)),17,'fffdf8',1); i,j=a*.66,b*.7
        if kind=='leaf':
            s.line(fr,o([(0,-j),(4,-j*.3),(0,j*.55)]),18,3,'6f9c78')
            for k in range(4):
                for d in (-1,1): s.flat(fr,o(at_(turn(oval(i*.36,i*.15),d*(38+k*4)),d*i*.36,-j*.55+k*j*.36)),18.5+k*.2,'9cc79a' if (k+d)%2 else '84b98a')
            s.flat(fr,o(at_(oval(i*.13,j*.2),0,j*.7)),19,'84b98a')
        elif kind=='arch':
            for k,(q,cc) in enumerate(((1,'f3a5b4'),(.74,'fff0b8'),(.48,'a9d8c8'),(.24,'f8c3cc'))): s.flat(fr,o([(-i*q,-j),(i*q,-j)]+[(i*q*math.cos(z),-j*.1+i*q*math.sin(z)) for z in np.linspace(0,math.pi,20)]),18+k*.5,cc)
        else:
            s.flat(fr,o(rr(i,j,2,1)),18,'fbe3dc'); s.flat(fr,o(at_(oval(i*.3),i*.25,j*.35)),18.5,'ffd98a'); s.flat(fr,o([(-i,-j),(i,-j),(i,-j*.35),(i*.3,-j*.05),(-i*.35,-j*.3),(-i,j*.02)]),19,'a9d8c8'); s.flat(fr,o([(-i,-j),(i,-j),(i,-j*.6),(0,-j*.42),(-i,-j*.7)]),19.5,'84b98a')
        return s
    def done(s,cull=False):
        me=bpy.data.meshes.new(s.n); bm=bmesh.new(); cs=[]; tg=bm.faces.layers.int.new('ln')
        for P,F,C,ln in s.f:
            vs=[bm.verts.new(p) for p in P]; new=[]
            for f,c in zip(F,C):
                if c not in cs: cs.append(c)
                q=bm.faces.new([vs[i] for i in f]); q.material_index=cs.index(c); q[tg]=ln; new.append(q)
            if ln>=2 and not cull: bmesh.ops.recalc_face_normals(bm,faces=new)
        for c in cs: me.materials.append(mat(c,cull))
        if not cull:
            bm.normal_update(); ink=len(cs); me.materials.append(mat(INK)); me.materials.append(mat(INK,True)); ed=[]
            for e in bm.edges:
                L=e.link_faces
                if L[0][tg] in (1,2) and (len(L)!=2 or e.calc_face_angle(0)>math.radians(38)): ed.append((e.verts[0].co.copy(),e.verts[1].co.copy()))
            src=[f for f in bm.faces if f[tg]>=2]; h={}
            for v in {v for f in src for v in f.verts}: h[v]=v.co+v.normal*min(v.calc_shell_factor(),1.6)*3.9*S
            h={v:bm.verts.new(p) for v,p in h.items()}
            for f in src: bm.faces.new([h[v] for v in f.verts][::-1]).material_index=ink+1
            for a,b in ed:
                d=b-a
                if d.length<1e-6: continue
                d.normalize(); u=d.orthogonal().normalized(); v=d.cross(u); R=[[bm.verts.new(p+(u*math.cos(t)+v*math.sin(t))*LW*S) for t in (0,1.571,3.142,4.712)] for p in (a-d*LW*S*.5,b+d*LW*S*.5)]
                for i in range(4): bm.faces.new((R[0][i],R[0][(i+1)%4],R[1][(i+1)%4],R[1][i])).material_index=ink
        bm.to_mesh(me); bm.free(); o=bpy.data.objects.new('Room_'+s.n,me); col.objects.link(o); o.parent=root; OBJ[s.n]=o; return o
# ---- 平らな形(u=見る人から右, v=上)。長さは寸法表と同じ単位(1=約1.5mm) ----
def turn(Q,d): c,q=math.cos(math.radians(d)),math.sin(math.radians(d)); return [(x*c-y*q,x*q+y*c) for x,y in Q] if d else Q
def at_(Q,u,v): return [(x+u,y+v) for x,y in Q]
def ccw(Q): return Q if sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(Q,Q[1:]+Q[:1]))>0 else Q[::-1]
def oval(a,b=None,n=28): b=b or a; return [(a*math.cos(2*math.pi*i/n),b*math.sin(2*math.pi*i/n)) for i in range(n)]
def curve(f,n,h,k=9):
    """線 f(t) に沿って、外側(進む向きの左)へ n 個のもこもこを並べる"""
    Q=[]
    for i in range(n):
        for j in range(k): t=(i+(1-math.cos(math.pi*j/k))/2)/n; a,b=f(max(t-1e-3,0)),f(min(t+1e-3,1)); l=math.hypot(b[0]-a[0],b[1]-a[1]); p=f(t); o=h*math.sin(math.pi*j/k); Q.append((p[0]-(b[1]-a[1])/l*o,p[1]+(b[0]-a[0])/l*o))
    return Q+[f(1)]
def scal(a,b,n,h): return curve(lambda t:(a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t),n,h)
def wavy2(a,b,n,h): return curve(lambda t:(a*math.sin(2*math.pi*t),b*math.cos(2*math.pi*t)),n,h)[:-1]            # もこもこのふちの丸
def rr(a,b,r,n=6): return [(sx*(a-r)+r*math.cos(q),sy*(b-r)+r*math.sin(q)) for sx,sy,q0 in ((1,1,0),(-1,1,90),(-1,-1,180),(1,-1,270)) for q in (math.radians(q0+90*i/n) for i in range(n+1))]
def RC(a,b,r,t):
    """角の丸い四角のふちを、時計回りに t=0〜1 で進む"""
    q=rr(a,b,r,8)[::-1]; q=q+q[:1]; l=np.r_[0,np.cumsum([math.dist(x,y) for x,y in zip(q,q[1:])])]; l/=l[-1]; return float(np.interp(t%1 if t<1 else 1,l,[x for x,_ in q])),float(np.interp(t%1 if t<1 else 1,l,[y for _,y in q]))
# 面: 図の点(x,y)と高さzを原点に、見る人から右=u, 上=v, 手前=w。E=東を向いた面(西の壁や、ソファーの正面)
def E(x,y,z): return lambda u,v,k:w(x+k/K,y-u/K,z+v)
def Wf(x,y,z): return lambda u,v,k:w(x-k/K,y+u/K,z+v)
def So(x,y,z): return lambda u,v,k:w(x+u/K,y+k/K,z+v)
def No(x,y,z): return lambda u,v,k:w(x-u/K,y-k/K,z+v)
def Up(x,y,z): return lambda u,v,k:w(x+u/K,y-v/K,z+k)
X0,Y0,X1,Y1=20,15,340,305; H=2700                                                        # 壁は、上から見下ろすカットで上の端が写らない高さ
MINT,CREAM,HONEY,PINK,ROSE,CORAL,YEL,WHITE='d3ebe1','fff4df','e6bd8a','f8c3cc','f3a5b4','f0897c','ffe08a','fffdf8'
# ---- 床と壁(壁は内向きの1枚板。外から見ると消える) ----
q=160; p=Part('Floor'); p.add([w(X0-q,Y0-q,0),w(X0-q,Y1+q,0),w(X1+q,Y1+q,0),w(X1+q,Y0-q,0)],[(0,1,2,3)],'f3d5ab',0); p.done(True)
p=Part('FloorLines'); u=Up(0,0,0)
for i,y in enumerate(range(Y0-148,Y1+160,22)):
    p.line(u,[((X0-q)*K,-y*K),((X1+q)*K,-y*K)],.8,3,'d9b07f')
    for x in range(X0-q+(i%2)*45,X1+q,90): p.line(u,[(x*K,-y*K),(x*K,-(y+22)*K)],.8,3,'d9b07f')
p.done(True)
for n,(fr,L) in dict(N=(So(180,Y0,0),2880),S=(No(180,Y1,0),2880),W=(E(X0,160,0),2610),E=(Wf(X1,160,0),2610)).items():
    p=Part('Wall_'+n); h=L/2; p.flat(fr,[(-h,0),(h,0),(h,H),(-h,H)],0,MINT); p.flat(fr,[(-h,0),(h,0),(h,330),(-h,330)],2,CREAM); p.flat(fr,[(-h,312),(h,312),(h,336),(-h,336)],2.6,WHITE)
    m=int(L/330)
    for i in range(m): q=at_(rr(L/m/2-32,92,3,1),-h+(i+.5)*L/m,192); p.line(fr,q+q[:1],3,3.2,'dfc9a4')                  # 腰壁の枠
    p.flat(fr,[(-h,0),(h,0),(h,70),(-h,70)],3,WHITE)
    for z in (2,70,312,336): p.line(fr,[(-h,z),(h,z)],3.6,3.4)
    p.line(fr,[(-h+2,0),(-h+2,H)],3.5,4); p.line(fr,[(h-2,0),(h-2,H)],3.5,4); p.done(True)
# ---- 窓(北)とカーテン ----
p=Part('Window'); f=So(119.5,Y0,0); p.ext(f,at_(rr(650,450,8,2),0,960),0,22,WHITE)
for d in (-1,1):
    p.flat(f,at_(rr(285,395,4,1),d*312,960),24,'c9e8f3',1); g=lambda Q,z,c:p.flat(f,[(min(max(x,d*312-283),d*312+283),min(max(y,567),1353)) for x,y in Q],z,c)
    g(at_(wavy2(230,90,7,40),d*312-90,650),25,'bfe0b6'); g(at_(wavy2(190,60,6,34),d*312+150,610),26,'abd3a2'); p.ext(f,at_(rr(9,393,2,1),d*312,960),25,33,WHITE); p.ext(f,at_(rr(283,9,2,1),d*312,1010),25,33,WHITE)
p.ext(f,at_(rr(690,18,5,2),0,505),0,95,HONEY)
b=lambda u,v,k:f(-400+u,523+v,50+k); p.lathe(119.5-400/K,Y0+50/K,[(30,523),(42,590),(42,598)],'e2a48c',18); p.leaves(lambda u,v,k:f(-400+u,590+v,50+k),7,150,20)
p.lathe(119.5-110/K,Y0+50/K,[(26,523),(38,560),(30,600),(15,628),(19,642)],WHITE,18)                                  # 一輪挿し
for d,l in ((-1,95),(1,130),(.2,165)): p.line(lambda u,v,k:f(-110+u,635+v,50+k),[(0,0),(d*14,l*.5),(d*30,l)],0,4,'84b98a'); p.ball(lambda u,v,k:f(-110+u,635+v,50+k),(d*31,l+8,0),(15,19,15),ROSE,n=14,m=8)
p.lathe(119.5+330/K,Y0+50/K,[(34,523),(34,580)],CREAM,18); p.leaves(lambda u,v,k:f(330+u,578+v,50+k),6,120,24)
p.done(); p=Part('Curtains'); f=So(119.5,Y0+3,0)
for d in (-1,1):                                                                           # 共布で軽く束ねたカーテン
    R=[(1470,150),(1250,146),(1000,130),(800,104),(700,80),(655,74),(600,82),(480,100),(300,112),(100,118)]; c=d*700; p.ext(f,[(c-r_,z) for z,r_ in R]+[(c+r_,z) for z,r_ in R[::-1]],14,52,'fff0b8')
    for q in (-.62,-.3,.05,.34,.66): p.line(f,[(c+r_*q,z) for z,r_ in R],54,3,'d8b96a')
    p.ext(f,at_(rr(80,13,6,3),c,655),10,58,'f6dc93')
p.ext(f,at_(rr(890,11,10),0,1500),20,42,HONEY); p.done()
# ---- ソファー: 木の脚の、すっきりした布張り ----
p=Part('Sofa'); f=E(33,128,0); p.ext(f,at_(rr(520,235,60),0,330),0,120,PINK); p.ext(f,at_(rr(470,40,8,2),0,108),20,470,PINK)
for d in (-1,1):
    p.ext(f,at_(rr(208,160,46),d*211,372),118,196,'fbd9de'); p.ext(Up(33+325/K,128-d*211/K,0),rr(172,209,30),146,215,'fbd9de')
    p.ext(f,at_(rr(62,155,44),d*484,232),10,490,PINK)
    for z in (50,440): p.lathe(33+z/K,128-d*484/K,[(12,8),(20,78)],HONEY,14)
f=E(33,128-484/K,0); R=lambda e:[(-62-e,170),(-62-e,343)]+[(-18+(-44-e)*math.cos(q),343+(44+e)*math.sin(q)) for q in np.linspace(0,math.pi/2,7)]+[(18+(44+e)*math.sin(q),343+(44+e)*math.cos(q)) for q in np.linspace(0,math.pi/2,7)]+[(62+e,343),(62+e,150)]
p.ext(f,R(9)+R(2)[::-1],190,350,'fff4df')                                                  # ひじ掛けに掛けたブランケット
for z in (215,232,308,325): p.line(lambda u,v,k:f(k,v,u),[(z,155),(z,350)],72.5,4,'e6bd8a')
for z in range(196,350,14): p.line(lambda u,v,k:f(k,v,u),[(z,150),(z,132)],70,3.4,'d9b98c')
p.done()
p=Part('SofaCushions')
for y,c,a_ in ((160,'ffe08a',6),(95,'fff4df',-7)):
    f0=E(66,y,214); b=lambda u,v,k,f0=f0:f0(u,v*.97,k-v*.24); p.ball(b,(0,106,0),(108,106,40),c,.42,.8,n=32,rot=a_)
p.done()
# ---- ラグ ----
p=Part('Rug'); f=Up(133,130.5,0); p.ext(f,rr(640,600,14,3),1,9,'fffaf0')
p.done(); p=Part('RugInner')
for a,c,z in ((585,ROSE,10),(573,'fffaf0',10.6),(555,ROSE,11.2),(549,'fffaf0',11.8)): p.flat(f,rr(a,a-40,10,3),z,c)
p.done()
# ---- ローテーブル: だ円の天板に、マグ・本・花瓶 ----
p=Part('Table'); f=Up(149,131,0); p.ext(f,oval(250,330,44),240,262,HONEY)
for x,y in ((-130,-200),(130,-200),(-130,200),(130,200)): p.lathe(149+x/K,131-y/K,[(12,10),(22,240)],HONEY,14)
for x,y,c in ((137,118,WHITE),(161,147,'a9d8c8')): p.lathe(x,y,[(30,262),(36,270),(36,335)],c,20); p.flat(Up(x,y,0),oval(31),336.5,'a8734d',1); p.ball(Up(x,y,0),(44,0,300),(16,7,20),c,n=12,m=8)
p.ext(Up(141,146,0),rr(62,84,3,1),262,280,ROSE,rot=14); p.ext(Up(141,146,0),rr(54,76,3,1),280,294,CREAM,rot=6)
p.lathe(158,113,[(28,262),(44,300),(34,350),(17,376),(21,388)],WHITE,20); p.leaves(lambda u,v,k:Up(158,113,380)(u,-k,v),7,150,15,('b9d3b0','9cc79a')); p.done()
# ---- ベッド: 木の枠と、縦の縫い目が入った布張りのヘッドボード ----
p=Part('Bed'); f=So(272.5,33,0); p.ext(f,at_(rr(482,330,60),0,330),0,24,HONEY); p.ext(f,at_(rr(452,225,46),0,405),24,58,CREAM)
for x in (-301,-151,0,151,301): p.line(f,[(x,190),(x,628)],59.5,3.4)
p.ext(Up(272.5,120,0),rr(472,750,10,2),75,190,HONEY); p.ext(Up(272.5,117.5,0),rr(436,695,40),190,BED-8,WHITE)
for x in (-440,440): p.lathe(272.5+x/K,196,[(16,4),(26,75)],HONEY,14)
p.done()
# ---- 掛け布団(細い格子のキルト)と、足もとのブランケット ----
p=Part('Quilt'); f=Up(272.5,142,0); p.ext(f,rr(464,486,40),205,BED,PINK); p.ext(f,[(-467,488),(-467,395),(467,395),(467,488)],BED-60,BED+4,WHITE,ln=1); p.ext(f,[(-469,-250),(-469,-400),(469,-400),(469,-250)],232,BED+4,'fff0b8',ln=1)
for d,fr in ((-1,Wf(272.5-469/K,142,0)),(1,E(272.5+469/K,142,0))):
    for y in range(255,400,14): p.line(fr,[(d*y if d<0 else -y,232),(d*y if d<0 else -y,214)],1.5,3.4,'d8b96a')
p.done(); p=Part('QuiltPattern')
for i in range(1,8): x=-464+i*116; p.line(f,[(x,-484),(x,394)],BED+1.4,4,'fbdde2')
for j in range(8): y=-454+j*116; p.line(f,[(-462,y),(462,y)],BED+1.6,4,'fbdde2')
for y in (-268,-284,-366,-382): p.line(f,[(-468,y),(468,y)],BED+5.4,4.5,'e9c873')
p.line(f,[(-466,410),(466,410)],BED+5.4,3,ROSE); p.done()
# ---- 枕 ----
p=Part('Pillows')
for x,c in ((248.5,WHITE),(296.5,'fff0b8')): b=Up(x,64,0); p.ball(b,(0,0,BED+26),(202,158,46),c,.42,.7,n=36,m=14)
p.done()
# ---- ナイトテーブル・ランプ・本とグラス ----
p=Part('NightTable'); f=So(202,34,0); p.ext(f,at_(rr(108,95,8,2),0,215),0,250,HONEY); p.ext(f,at_(rr(92,52,4,2),0,232),250,258,'f0cf9f'); p.ball(f,(0,232,264),(10,10,9),'b98a55',n=12,m=8)
for x in (-88,88):
    for z in (25,225): p.lathe(202+x/K,34+z/K,[(9,4),(15,120)],HONEY,12)
p.ext(Up(209,56,0),rr(38,50,2,1),310,324,'a9d8c8',rot=12); p.ext(Up(209,56,0),rr(34,46,2,1),324,335,ROSE,rot=4); p.done()
p=Part('Lamp'); p.lathe(200,46,[(34,310),(56,350),(52,395),(20,440),(13,475)],'a9d8c8',22); p.lathe(200,46,[(100,470),(66,620)],'ffefc4',28); p.done()
# ---- 木の本棚 ----
p=Part('Shelf'); f=E(22,260.5,0); p.ext(f,[(-275,30),(275,30),(275,905),(-275,905)],0,12,'f0cf9f')
for d in (-1,1): p.ext(f,at_(rr(13,460,3,1),d*281,460),0,300,HONEY)
for z in (45,325,605,892): p.ext(f,[(-268,z),(268,z),(268,z+22),(-268,z+22)],0,296,HONEY)
b=lambda z,u=0:(lambda x,v,k:f(u+x,v+z,k+190)); G,Bk='a9d8c8','c98f7f'
p.books(b(627),-255,((26,190,ROSE),(34,205,CREAM),(22,176,G),(30,198,Bk),(26,184,YEL),(20,196,WHITE)),130); p.art(lambda u,v,k:f(150+u,627+92+v,120+k),0,0,74,92,'hill')
p.lathe(22+190/K,260.5+190/K,[(30,347),(50,390),(38,450),(18,480),(23,494)],WHITE,20)                               # 花瓶とドライフラワー
for d,l in ((-1,70),(-.4,92),(.3,100),(1,76)): p.line(b(490,-190),[(0,0),(d*20,l)],0,3.6,'c9a878'); p.ball(b(490,-190),(d*21,l,0),(9,22,9),'f0d6b0',n=10,m=8,rot=-d*14)
for i,(a,c) in enumerate(((92,G),(84,CREAM),(76,ROSE))): p.ext(Up(22+190/K,260.5,0),rr(56,a,3,1),347+i*22,367+i*22,c)
p.lathe(22+190/K,260.5,[(26,413),(26,455)],'fff4df',16); p.ball(b(347,175),(0,66,0),(62,66,60),HONEY,.8,.8); p.leaves(b(400,175),7,130,20)
for d in (-1,1):                                                                           # 編みかご
    p.ext(b(67),at_([(-108,0),(108,0),(120,170),(-120,170)],d*133,0),-105,95,'ecd0a2')
    for z in (40,80,120): p.line(b(67),[(d*133-110,z),(d*133+110,z)],96.5,3,'c9a068')
    p.flat(b(67),at_(rr(32,10,9),d*133,146),97,'b98a55',1)
p.done()
# ---- 壁の飾り: 額と丸い鏡 ----
p=Part('Deco_W'); f=E(X0,128,0); p.art(f,-600,830,98,128,'leaf'); p.art(f,-385,800,78,98,'arch'); p.ext(f,at_(oval(132,n=44),760,800),2,20,HONEY); p.flat(f,at_(oval(114,n=44),760,800),21,'e4f3f4',1)
for a,l in ((-28,60),(2,84)): p.line(f,[(760+a-l*.5,800-l*.5+20),(760+a+l*.5,800+l*.5+20)],22,8,WHITE)
p.done()
p=Part('Deco_E'); f=Wf(X1,118,0); p.art(f,-40,800,112,142,'leaf'); p.art(f,205,835,84,106,'arch'); p.art(f,205,640,84,64,'hill'); p.ext(f,at_(rr(255,11,3,1),650,650),0,130,HONEY)
for d in (-170,170): p.ext(f,[(650+d-5,639),(650+d+5,639),(650+d+5,570),(650+d-5,570)],0,14,'b98a55')
b=lambda u,v,k:f(650+u,661+v,70+k); O=b(-165,0,0)
def lat(u,R,c,n=20):                                                                       # 棚の上の丸い器
    m=len(R); p.add([b(u+a*math.cos(2*math.pi*j/n),z,a*math.sin(2*math.pi*j/n)) for a,z in R for j in range(n)],[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(m-1) for j in range(n)]+[tuple(range(n)),tuple(range((m-1)*n,m*n))],c)
lat(-165,[(34,0),(48,72),(48,82)],'e2a48c'); p.leaves(lambda u,v,k:b(-165+u,78+v,k),9,150,22); lat(-55,[(26,0),(26,50)],'fff4df'); p.line(b,[(-55,50),(-55,62)],0,4); lat(10,[(20,0),(34,30),(26,66),(11,92),(15,102)],WHITE)
p.books(b,80,((22,124,G),(28,136,CREAM),(20,116,ROSE),(26,130,YEL)),84); p.done()
# ---- 部屋のすみの背の高い観葉植物(編みかごの鉢) ----
p=Part('CornerPlant'); p.lathe(46,52,[(92,4),(118,110),(108,210),(112,222)],'ecd0a2',28); p.lathe(46,52,[(100,220),(100,223)],'8d6248',24)
for z,q in ((60,108),(110,119),(160,115)): p.lathe(46,52,[(q,z),(q+.5,z+3)],'c9a068',28,0)
p.lathe(46,52,[(13,220),(10,560),(6,950)],'b98a55',12)
for i,(z,l) in enumerate(((590,205),(670,225),(750,215),(830,195),(905,170))): p.leaves(Up(46,52,z),6,l,46,tl=(66,48,80),turn0=25+i*37)
p.leaves(Up(46,52,935),3,150,36,tl=(8,24,30)); p.done()
# ---- 植物・キャビネット・ドア ----
p=Part('Plant'); p.lathe(311,234,[(80,0),(108,150),(114,185)],WHITE,24); p.lathe(311,234,[(102,184),(102,187)],'8d6248',24); p.leaves(Up(311,234,183),11,470,58,tl=(16,34,52)); p.done()
p=Part('Cabinet'); f=No(282,300,0); p.ext(f,at_(rr(396,190,6,2),0,295),0,330,CREAM); p.ext(f,at_(rr(408,12,4,2),0,497),0,338,HONEY)
for d in (-1,1): p.flat(f,at_(rr(180,160,4,2),d*194,290),332,'ffeed0',1); p.ball(f,(d*36,300,338),(9,9,8),'b98a55',n=12,m=8); [p.lathe(282-d*370/K,300-z/K,[(12,4),(20,106)],HONEY,12) for z in (30,300)]
p.done(); p=Part('Door'); f=No(122,Y1,0); p.ext(f,at_(rr(285,700,3,1),0,700),2,14,HONEY); p.ext(f,at_(rr(258,688,2,1),0,686),14,24,CREAM)
for v_,h_ in ((340,240),(960,310)): p.flat(f,at_(rr(180,h_,4,2),0,v_),26,'ffeed0',1)
p.ext(f,at_(rr(38,7,6),190,650),26,44,'b98a55'); p.done()
# ---- カットごとに部屋を置き、手前の家具を隠す ----
ATT=dict(Window='N',Curtains='N',Deco_W='W',Deco_E='E',Door='S',Shelf='W')                # 壁に付いた物。その壁が消えるカットでは一緒に隠し、見えるカットでは隠さない
WP=dict(N=((0,Y0),(0,1)),S=((0,Y1),(0,-1)),W=((X0,0),(1,0)),E=((X1,0),(-1,0)))
SOLID=('Floor','FloorLines','Rug','RugInner','Wall_N','Wall_S','Wall_W','Wall_E'); USE=[('Sofa','SofaCushions')]*2+[('Bed','Quilt','QuiltPattern','Pillows')]*3
for si,(x,y,z,a) in enumerate(PUT):
    f=si*CUT+1; R=Matrix.Rotation(math.radians(a),4,'Z'); root.rotation_euler=(0,0,math.radians(a)); root.location=-(R@w(x,y,0))+V((0,0,z*S)); root.keyframe_insert('location',frame=f); root.keyframe_insert('rotation_euler',frame=f); hid={'Deco_W','Deco_E'} if si==4 else set(); T=Matrix.Translation(root.location)@R
    for fr in (f,f+45,f+89):
        sc.frame_set(fr); I=cam.matrix_world.normalized().inverted(); t=sc.camera.data; hx=18/t.lens; D=-(I@V((0,0,(300 if si<2 else 60)*S))).z
        for n,o in OBJ.items():
            if n in SOLID+USE[si]: continue
            Q=[I@(T@v.co) for v in o.data.vertices]; d=np.array([-q.z for q in Q])
            if n in ATT:
                (x_,y_),(i,j)=WP[ATT[n]]; ins=(T.inverted()@I.inverted().translation-w(x_,y_,0)).dot(V((i,-j,0)))>0
                if not ins or d.min()<.45*D and any(k>0 and abs(q.x)<hx*k for q,k in zip(Q,d)): hid.add(n)
                continue
            if d.min()<D-420*S and any(k>0 and abs(q.x)<hx*k*1.05 and abs(q.y)<hx*.5625*k*1.05 for q,k in zip(Q,d)) or d.min()<.3: hid.add(n)
    for g in (('Bed','Quilt','QuiltPattern','Pillows'),('NightTable','Lamp'),('Sofa','SofaCushions')):                    # 組になっている家具は一緒に隠す
        if set(g)&hid: hid|=set(g)
    for n,o in OBJ.items(): o.hide_render=o.hide_viewport=n in hid; o.keyframe_insert('hide_render',frame=f); o.keyframe_insert('hide_viewport',frame=f)
    print('カット',si+1,'隠した家具',sorted(hid))
for o in [root,*OBJ.values()]:
    for c in o.animation_data.action.fcurves:
        for k in c.keyframe_points: k.interpolation='CONSTANT'
# 体は布団やソファーに少し沈んでいる。そのまま描くと沈んだ所が家具に隠れて線だけ残るので、カメラを中心に部屋全体を大きくして、見え方を変えずに人物より奥へ下げる
push=bpy.data.objects.new('RoomPush',None); col.objects.link(push); root.parent=push; PK=1.3; push.scale=(PK,)*3       # 部屋を実寸で見たいときは、RoomPush の動きを消して位置0・拡大1にする
for f in range(sc.frame_start,sc.frame_end+1): sc.frame_set(f); push.location=cam.matrix_world.translation*(1-PK); push.keyframe_insert('location',frame=f)
sc.view_layers['Line'].layer_collection.children['Room'].exclude=True                       # 部屋は色のレイヤーだけに写す(線画と重ねたときに、部屋の色が線の濃さとして混ざらないように)
sc.frame_set(1); bpy.context.preferences.filepaths.save_version=0
if OUT!='-': bpy.ops.wm.save_as_mainfile(filepath=OUT)
print('ROOM OK 面',sum(len(o.data.polygons) for o in OBJ.values()))
if len(A)>1:
    for v in sc.view_layers: v.use=v.name=='Color'
    sc.use_nodes=False
    for o in old:
        if o.type!='CAMERA': o.animation_data_clear() if o.type=='MESH' and o.animation_data else None; o.hide_render=True
    for c in bpy.data.collections:
        if c!=col and cam.name not in c.objects: c.hide_render=True
    b=bpy.data.worlds.new('RoomWorld'); b.use_nodes=True; r=[int(MINT[i:i+2],16)/255 for i in (0,2,4)]; b.node_tree.nodes['Background'].inputs[0].default_value=(*[((x+.055)/1.055)**2.4 for x in r],1); sc.world=b
    r=sc.render; r.engine='BLENDER_EEVEE'; r.film_transparent=False; r.resolution_x,r.resolution_y,r.resolution_percentage=1920,1080,100; sc.eevee.taa_render_samples=32; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGB'; sc.view_settings.view_transform='Standard'
    for f in map(int,A[2].split(',')): sc.frame_set(f); r.filepath=f'{A[1]}/b{f:03d}.png'; bpy.ops.render.render(write_still=True)
    print('ROOM RENDER OK')
