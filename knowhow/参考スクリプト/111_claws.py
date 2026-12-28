"""軽量版の足に、かかと側の指と爪を作り、前の3本の爪も先をとがらせて、.blend/.fbx/.glb を書き直す(形は 三面図.png に合わせる)。110_lite_update.py のあとに実行する(2回目以降は何もしない)。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/111_claws.py [-- 出力(拡張子なし)]
今ある頂点の番号は変えず、足りない分だけ末尾に足す(骨・シェイプ・線の設定をそのまま使えるように)。80_lite.py で張り直して面の並びが変わったら、LOOP と HEEL を選び直す"""
import bpy,bmesh,os,sys,math,numpy as np
from mathutils import Vector as Ve
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=1.8/1210; A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R+'/output_game/muscle_chicken_lite'
OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}; arm=bpy.data.objects['Armature']; o=OB['Body']; me=o.data
B=lambda p:Ve((p[0]*S,-p[2]*S,(1246-p[1])*S)); U=lambda v:np.array([v.x/S,1246-v.z/S,-v.y/S])      # 寸法表の座標(x, 上からの高さ, 前)
HEEL=799; LOOP=[800,665,666,667,668,669,670,671,672]                                      # 右足のかかとの先の頂点と、それを囲む輪(上から順)
# 後ろの指と爪の輪: (中心, 進む向き, 横の半径, 縦の半径, 材質, Footの重み)。最後に先端
HIND=[((-106.5,1186,-97),(0,.25,-1),22,22,'skin',.85),((-107,1193,-113),(0,.6,-.85),19.5,20,'skin',1.),((-107,1207,-133),(0,1,-.6),12.5,13,'claw',1.)]; HTIP=(-107,1231,-147)     # 先端の高さは、お披露目の床(1232)に合わせる
# 前の爪: (根元に近い目安の点, 途中の輪の中心, 進む向き, 半径, 先端)
FRONT=[((-197,1196,48),(-208,1207,62),(-.45,1,.35),12.5,(-219,1226,70)),((-108,1208,100),(-108,1214,114),(0,1,.35),13,(-108,1231,125)),((-27,1196,48),(-16,1207,62),(.45,1,.35),12.5,(-11,1227,70))]
if me.get('claws'): print('爪はもう入っています')
else:
    me['claws']=1; names=[m.name for m in me.materials]; CL=names.index('claw'); bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table(); n0,f0=len(bm.verts),len(bm.faces)
    dl=bm.verts.layers.deform.active; sh=list(bm.verts.layers.shape.values()); gi={g.name:g.index for g in o.vertex_groups}; P={i:U(v.co) for i,v in enumerate(bm.verts)}
    mir={tuple(np.round(p,1)+0.):i for i,p in P.items()}; other=lambda i:mir[tuple(np.round(P[i]*(-1,1,1),1)+0.)]
    def put(v,p):
        v.co=B(p)
        for l in sh: v[l]=v.co
    def ring(c,d,a,b,n,ph,sg):
        """中心cで向きdに垂直な、上から始まる輪。ph=それぞれの点の角度"""
        c=np.array(c,float); d=np.array(d,float); d/=np.linalg.norm(d); x=np.array([1.,0,0]); x-=d*(x@d); x/=np.linalg.norm(x); y=np.cross(d,x); y*=-np.sign(y[1]) if abs(y[1])>.05 else np.sign(-y[2]); return [(c+x*a*math.sin(t)+y*b*math.cos(t))*(sg,1,1) for t in ph]
    def face(v,mat,sg):
        f=bm.faces.new(v if sg>0 else v[::-1]); f.material_index=mat; f.smooth=False; return f
    def zipper(a,b,mat,sg):
        """点の数がちがう2つの輪を、近い点どうしで三角につなぐ(どちらも同じ向きに一周する)"""
        i=j=0; n,m=len(a),len(b)
        while i<n or j<m:
            p,q=a[i%n],b[j%m]; pa,qa=a[(i+1)%n],b[(j+1)%m]
            if j>=m or (i<n and (pa.co-q.co).length<=(qa.co-p.co).length): face([p,pa,q],mat,sg); i+=1
            else: face([p,qa,q],mat,sg); j+=1
    def around(vs,c,d):
        """輪の点の角度(上=0、x+の側へ増える)"""
        c=np.array(c,float); d=np.array(d,float); d/=np.linalg.norm(d); x=np.array([1.,0,0]); x-=d*(x@d); x/=np.linalg.norm(x); y=np.cross(d,x); y*=-np.sign(y[1]) if abs(y[1])>.05 else np.sign(-y[2]); return [math.atan2((q-c)@x,(q-c)@y) for q in vs]
    new=[]
    old={frozenset(v.index for v in f.verts):f for f in bm.faces}; src_v=list(bm.verts)
    for sg in (1,):                                                                        # 右足(xが負)だけ作り、左足は最後に鏡写しにする
        T=(lambda i:i) if sg>0 else other; s_='_R' if sg>0 else '_L'; W=lambda v,k:(v[dl].clear(),v[dl].__setitem__(gi['Foot'+s_],k),k<1 and v[dl].__setitem__(gi['LowerLeg'+s_],1-k))
        # ---- 後ろの指と爪 ----
        lp=[bm.verts[T(i)] for i in LOOP]; tip=bm.verts[T(HEEL)]; ls=set(lp)|{tip}; dead=[f for f in bm.faces if set(f.verts)<=ls]; assert len(dead)==9,(len(dead),'かかとの面の並びが想定と違う'); bmesh.ops.delete(bm,geom=dead,context='FACES_ONLY')
        for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
        put(lp[0],np.array((-106.5,1161,-74))*(sg,1,1))                                          # 足首から後ろの指へ、くぼまずにつなぐ
        q=[P[T(i)]*(sg,1,1) for i in LOOP]; ph=around(q,np.mean(q,0),(0,.1,-1)); ph=np.unwrap(ph); n=len(lp); ph=.35*ph+.65*(ph[0]+np.sign(ph[-1]-ph[0])*2*math.pi*np.arange(n)/n); prev=lp
        for c,d,a,b,mat,k in HIND:
            r=[]
            for p in ring(c,d,a,b,n,ph,sg): v=bm.verts.new((0,0,0)); put(v,p); W(v,k); r.append(v)
            for i in range(n):
                j=(i+1)%n; m=names.index(mat); new+=[face([prev[i],prev[j],r[j]],m,sg),face([prev[i],r[j],r[i]],m,sg)]
            prev=r
        put(tip,np.array(HTIP)*(sg,1,1)); W(tip,1.); new+=[face([prev[i],prev[(i+1)%n],tip],CL,sg) for i in range(n)]
        # ---- 前の爪: 縁の輪は動かさず、中の頂点だけで とがった形に組み直す ----
        for at,c,d,r_,t in FRONT:
            fs=[f for f in bm.faces if f.material_index==CL and f not in new and f.calc_center_median().x*sg<0 and np.linalg.norm(U(f.calc_center_median())*(sg,1,1)-np.array(at))<45]; vs={v for f in fs for v in f.verts}; inner=[v for v in vs if all(f in fs for f in v.link_faces)]
            nx={}
            for f in fs:
                for l in f.loops:
                    if sum(g in fs for g in l.edge.link_faces)==1: nx[l.vert]=l.link_loop_next.vert
            rim=[next(iter(nx))]
            while nx[rim[-1]] is not rim[0]: rim.append(nx[rim[-1]])
            assert len(rim)==len(nx) and len(inner)>=2,(len(rim),len(inner)); bmesh.ops.delete(bm,geom=fs,context='FACES_ONLY')
            for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
            inner.sort(key=lambda v:v.index)
            while len(inner)<7:                                                             # 途中の輪(6点)と先端に足りない分
                v=bm.verts.new((0,0,0)); inner.append(v)
                for k_,x_ in inner[0][dl].items(): v[dl][k_]=x_
            tipv,mid=inner[0],inner[1:]; m=len(mid); q=[U(v.co)*(sg,1,1) for v in rim]; a=np.unwrap(around(q,np.mean(q,0),d)); w=np.sign(a[-1]-a[0]); ph=a[0]+w*2*math.pi*np.arange(m)/m
            for v,p in zip(mid,ring(c,d,r_,r_,m,ph,sg)): put(v,p)
            put(tipv,np.array(t)*(sg,1,1)); g=[f for f in bm.faces]; zipper(rim,mid,CL,1); [face([mid[i],mid[(i+1)%m],tipv],CL,1) for i in range(m)]
            print('前の爪','縁',len(rim),'途中の輪',m)
        bm.verts.index_update(); bm.verts.ensure_lookup_table()
    # ---- 左足: 右足で外した面・動かした頂点・足した頂点と面を、そのまま鏡に写す ----
    gone=[k for k,f in old.items() if not f.is_valid]; M={i:src_v[other(i)] for i in {i for k in gone for i in k}}; add=list(bm.verts)[n0:]; made=[f for f in bm.faces if f not in set(old.values())]
    swap={g.index:gi.get(g.name[:-2]+{'_R':'_L','_L':'_R'}[g.name[-2:]],g.index) if g.name[-2:] in ('_R','_L') else g.index for g in o.vertex_groups}
    bmesh.ops.delete(bm,geom=[old[frozenset(other(i) for i in k)] for k in gone],context='FACES_ONLY')
    for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)
    pair={src_v[i]:v for i,v in M.items()}
    for v in add: pair[v]=bm.verts.new((0,0,0))
    for v in {v for f in made for v in f.verts}: pair.setdefault(v,None)
    for a,b in list(pair.items()):
        if b is None: b=pair[a]=src_v[other(a.index)]
        b.co=Ve((-a.co.x,a.co.y,a.co.z)); w={swap[k]:x for k,x in a[dl].items()}; b[dl].clear()
        for l in sh: q=a[l]; b[l]=Ve((-q.x,q.y,q.z))
        for k,x in w.items(): b[dl][k]=x
    for f in made: g=bm.faces.new([pair[v] for v in f.verts][::-1]); g.material_index=f.material_index; g.smooth=False
    bm.verts.index_update(); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); op=sum(len(e.link_faces)!=2 for e in bm.edges); lo=sum(not v.link_faces for v in bm.verts); bm.to_mesh(me); bm.free(); me.update(); print('頂点',n0,'→',len(me.vertices),'面',f0,'→',len(me.polygons),'開いた辺',op,'はぐれた頂点',lo); assert op==0 and lo==0
    v=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',v); v=v.reshape(-1,3); vol=sum(np.dot(v[p.vertices[0]],np.cross(v[p.vertices[1]],v[p.vertices[2]])) for p in me.polygons)/6; assert vol>0,'面が裏返っている'
# ---------- 保存・書き出し(84番と同じ) ----------
def select(*obs):
    for q in bpy.data.objects: q.select_set(q in obs)
    bpy.context.view_layer.objects.active=obs[-1]
src=open(R+'/scripts/84_rig.py').read(); exec(src[src.index('# ---------- 保存・書き出し ----------'):]); print('CLAWS OK')
