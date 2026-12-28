"""お部屋デート風アニメーション(30fps・450コマ、5カット)を、リグ付きの軽量版に付ける。元の .blend は開くだけで、別名で保存する。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/88_date_anim.py [-- 出力.blend]
下の SCENES に、カットごとの姿勢の要所だけを書く。毎コマ、腰→背骨→脚→頭→腕の順に解いて全ボーンのキーにする。手足や肘は「見えない家具の面」「ひざ」「頬」などに固定するので滑らない。
座標は (x, 前, 高さ)。x=キャラクターの左、長さは造形の単位(身長約1200、1=約1.5mm)。部位を基準に書いた位置は、直立したときの体の座標"""
import bpy, numpy as np, math, sys, os
from mathutils import Vector as Ve, Matrix, Quaternion as Qu, Euler
from mathutils.bvhtree import BVHTree
R_=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R_+'/output_game/muscle_chicken_date.blend'
S=1.8/1210; CUT=90; END=450; sc=bpy.context.scene; arm=bpy.data.objects['Armature']; PB=arm.pose.bones; OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}
rad=math.radians; deg=math.degrees; v3=lambda p:Ve((p[0],-p[1],p[2])); I3=Matrix.Identity(3)
sc.render.fps=30; sc.frame_start,sc.frame_end=1,END
RM={b.name:b.matrix_local.copy() for b in arm.data.bones}; RR={k:m.to_3x3() for k,m in RM.items()}; HD={k:m.translation/S for k,m in RM.items()}; PAR={b.name:b.parent.name if b.parent else None for b in arm.data.bones}
SEAT=215.; BACK=-150.                                                                # ソファーの座面の高さ・背もたれの面(前後)。ベッドの面は高さ0とする
sm=lambda t:(lambda q:q*q*(3-2*q))(min(1.,max(0.,t)))
def at(keys,f):
    """(コマ, 値) の列をなめらかにつなぐ"""
    if f<=keys[0][0]: return np.array(keys[0][1],float)
    for (a,x),(b,y) in zip(keys,keys[1:]):
        if f<=b: return np.array(x,float)+(np.array(y,float)-np.array(x,float))*sm((f-a)/(b-a))
    return np.array(keys[-1][1],float)
def rx(a): return Matrix.Rotation(rad(a),3,'X')
def ry(a): return Matrix.Rotation(rad(a),3,'Y')
def rz(a): return Matrix.Rotation(rad(a),3,'Z')
def bend(x,y=0,z=0): return rz(y)@ry(z)@rx(x)                                        # 前へ倒す・左へひねる・左へ倒す
def fromto(a,b): return a.normalized().rotation_difference(b.normalized()).to_matrix()
def ortho(a,n): a=a.normalized(); n=(n-a*n.dot(a)).normalized(); return a,n
wave=lambda f,per,ph=0:math.sin(2*math.pi*(f/per+ph))
env=lambda f,a,b,c,d:sm((f-a)/(b-a))*(1-sm((f-c)/(d-c)))                             # a〜bで始まりc〜dで終わる
exec(open(R_+'/scripts/88_date_poses.py').read())
ELB={}
# ==================== 1コマを解く ====================
FING=('Index','Middle','Ring','Little'); WARN={}
TWP={}
def solve(si,f):
    """カットsi の f コマ目(0〜89)の全ボーンの「直立からの動き」を求める"""
    c=SCENES[si]; D={'Root':Matrix.Identity(4)}; Q={}; g=lambda k,d=(0,0,0):at(c[k],f) if k in c else np.array(d,float); br=wave(f,c.get('breath',72))
    def put(b,R):
        """親に付いたまま、向き R(直立からの回転) にする"""
        G=D[PAR[b]]; h=HD[b]; Q[b]=(G.to_3x3()@RR[b]).inverted()@(R@RR[b]); D[b]=Matrix.Translation(G@h)@R.to_4x4()@Matrix.Translation(-h)
    rel=lambda b,R:put(b,D[PAR[b]].to_3x3()@R)
    P=lambda ref,p:v3(p) if ref=='W' else D[ref]@v3(p); V=lambda ref,p:v3(p) if ref=='W' else D[ref].to_3x3()@v3(p)
    hip0=(HD['UpperLeg_L']+HD['UpperLeg_R'])/2; h=g('hip'); R=bend(*g('hrot')) if 'base' not in c else bend(*g('hrot'))@c['base']
    D['Hips']=Matrix.Translation(v3(h))@R.to_4x4()@Matrix.Translation(-hip0); Q['Hips']=RR['Hips'].inverted()@(R@RR['Hips']); loc=RR['Hips'].inverted()@(D['Hips']@HD['Hips']-HD['Hips'])
    t=g('spine'); t=t+np.array((br*c.get('bramp',1.),0,0))
    for b,w in (('Spine',.36),('Chest',.34),('UpperChest',.30)): rel(b,bend(*(t*w)))
    # 脚: 足首の位置と、ひざを向ける点
    for s in 'LR':
        n=lambda b:b+'_'+s; k=c['leg'+s](f); H=D['Hips']@HD[n('UpperLeg')]; l1=(HD[n('LowerLeg')]-HD[n('UpperLeg')]).length; l2=(HD[n('Foot')]-HD[n('LowerLeg')]).length
        K0=v3(k['knee']); A_=v3(k['ankle']) if 'ankle' in k else None
        if A_ is None: K=H+(K0-H).normalized()*l1; A_=K+v3(k['shin']).normalized()*l2; pole=(K-H).normalized()-v3(k['shin']).normalized()
        else:
            e=A_-H; d=min(e.length,(l1+l2)*.998)
            if e.length>d: WARN.setdefault(('脚が届かない',si,s),[]).append((f,round(e.length-d)))
            e.normalize(); a=(l1*l1-l2*l2+d*d)/(2*d); hh=math.sqrt(max(l1*l1-a*a,0)); pole=ortho(e,K0-H)[1]; K=H+e*a+pole*hh; A_=H+e*d
        def fr(b,d): y,z=ortho(d,pole); y0,z0=ortho(HD[n('LowerLeg' if b=='UpperLeg' else 'Foot')]-HD[n(b)],Ve((0,-1,0))); return Matrix((y.cross(z),y,z)).transposed()@Matrix((y0.cross(z0),y0,z0))
        put(n('UpperLeg'),fr('UpperLeg',K-H)); put(n('LowerLeg'),fr('LowerLeg',A_-K))
        if 'toe' in k: d,u=ortho(v3(k['toe']),v3(k.get('up',(0,0,1)))); put(n('Foot'),Matrix((u.cross(d),-d,u)).transposed())
        else: rel(n('Foot'),bend(*k.get('foot',(0,0,0))))
        rel(n('Toes'),rx(k.get('toes',0)))
    # 頭: カメラを見る向き + 首のかしげ。首4割・頭6割に分ける。lookf=何コマ目のカメラを見続けるか(頭を手で支える場面で、頭だけ回って手とずれないように)
    U=D['UpperChest'].to_3x3(); hp=D['UpperChest']@HD['Head']; look=g('look'); cam=v3(campos(si,c.get('lookf',f))); d=(cam-hp).normalized(); up=v3(c.get('hup',(0,0,1)))
    d,u=ortho(d,up); H_=Matrix((u.cross(d),-d,u)).transposed()@bend(look[0],look[1],look[2]); r=(U.inverted()@H_).to_quaternion(); r=Qu().slerp(r,float(g('lookw',(1,))[0])); an=deg(r.angle if r.angle<math.pi else 2*math.pi-r.angle); WARN.setdefault(('首の角度',si),[]).append(an)
    rel('Neck',Qu().slerp(r,.42).to_matrix()); put('Head',U@r.to_matrix())
    # 腕
    def near(key,a):
        """ひねりの角度(度)を、同じ場面の前のコマに近い方へ360度ずらす。±180度の境目で腕が一瞬で裏返るのを防ぐ"""
        q=TWP.get((si,key)); a=a if q is None or q[0]!=f-1 else a-360*round((a-q[1])/360); TWP[si,key]=(f,a); return a
    for s in 'LR':
        n=lambda b:b+'_'+s; m=1 if s=='L' else -1; k=c['arm'+s]; sh=g('sh'+s,(0,0))+np.array((0,br*.8)); l1=(HD[n('LowerArm')]-HD[n('UpperArm')]).length; l2=(HD[n('Hand')]-HD[n('LowerArm')]).length
        def auto(q,H,l1,l2,W):
            """肘を面(高さ q['E'][1])のどこに置けば、上腕と前腕の長さがちょうど合うか。カットごとに一度だけ決めて動かさない"""
            key=(si,s)
            if key not in ELB:
                z=q['E'][1]; g_=np.arange(-420,421,2.); Xg,Yg=np.meshgrid(H.x+g_,H.y+g_); e=(np.sqrt((Xg-H.x)**2+(Yg-H.y)**2+(z-H.z)**2)-l1)**2*q.get('ew',1)+(np.sqrt((Xg-W.x)**2+(Yg-W.y)**2+(z-W.z)**2)-l2)**2+np.where((Xg-H.x)*q['E'][2][0]-(Yg-H.y)*q['E'][2][1]<0,900,0)
                i=np.unravel_index(e.argmin(),e.shape); ELB[key]=Ve((Xg[i],Yg[i],z)); print('確認 肘の置き場所',key,[round(v) for v in ELB[key]],'誤差',round(math.sqrt(e.min()),1))
            return ELB[key]
        def res(q):
            F_=V(*q['fd']).normalized(); N_=V(*q['pn']).normalized(); F_,N_=ortho(F_,N_); W=P(*q['C'])-N_*q.get('thick',24)-F_*q.get('along',45) if 'C' in q else P(*q['W'])
            return [W,V(*q.get('pole',('UpperChest',(m,-.4,-.5)))).normalized(),F_,N_,q.get('E'),Ve((*q.get('curl',(12,14)),q.get('thumb',q.get('curl',(12,14))[0]*.42)))]
        i=max([j for j,(a,_) in enumerate(k) if a<=f],default=0); X=res(k[i][1])
        if i+1<len(k) and f>k[i][0]:
            t_=sm((f-k[i][0])/(k[i+1][0]-k[i][0])); Y=res(k[i+1][1]); X=[None if a is None or b is None else (a if j==4 else a.lerp(b,t_) if j not in (1,2,3) else a.slerp(b,t_,a)) for j,(a,b) in enumerate(zip(X,Y))]
        W,pole,F_,N_,E,cu=X; mv=k[i][1].get('move')
        if mv: W,F_,N_=mv(f,W,F_,N_)
        setsh=lambda a:rel(n('Shoulder'),rz(-m*sh[0])@ry(-m*a))
        if E is not None:
            if (si,s) not in ELB and f!=45: solve(si,45)
            setsh(sh[1]); E=auto(k[i][1],D[n('Shoulder')]@HD[n('UpperArm')],l1,l2,W)
        if E is not None:                                                                # 肘を面に固定: 肩の上げ下げで、上腕の長さをぴったり合わせる
            gs=np.arange(-26,30.01,.25); er=lambda q:(setsh(sh[1]+q),(D[n('Shoulder')]@HD[n('UpperArm')]-E).length-l1)[1]; ev=[er(q) for q in gs]; ro=[a+.25*x/(x-y) for a,x,y in zip(gs,ev,ev[1:]) if x*y<=0 and x!=y]; pv=ELB.get(('肩',si,s),0); best=min(ro,key=lambda q:abs(q-pv)) if ro else gs[int(np.argmin(np.abs(ev)))]
            if ro:                                                                       # 割線法で詰めて、コマごとの段差をなくす
                a_,b_=best-.1,best+.1
                for _ in range(4):
                    x_,y_=er(a_),er(b_)
                    if abs(y_-x_)<1e-6: break
                    a_,b_=b_,b_-y_*(b_-a_)/(y_-x_)
                best=b_
            ELB['肩',si,s]=best
            setsh(sh[1]+best); H=D[n('Shoulder')]@HD[n('UpperArm')]; WARN.setdefault(('肘のずれ',si,s),[]).append(abs((H-E).length-l1)); K=H+(E-H).normalized()*l1; l=(W-K).normalized(); WARN.setdefault(('肘付き腕の手首のずれ',si,s),[]).append(abs((W-K).length-l2))
        else:
            setsh(sh[1]); H=D[n('Shoulder')]@HD[n('UpperArm')]; e=W-H; d=min(e.length,(l1+l2)*.997)
            if e.length>d+1: WARN.setdefault(('腕が届かない',si,s),[]).append((f,round(e.length-d)))
            e.normalize(); a=(l1*l1-l2*l2+d*d)/(2*d); hh=math.sqrt(max(l1*l1-a*a,0)); K=H+e*a+ortho(e,pole)[1]*hh; l=(H+e*d-K).normalized()
        u_=(K-H).normalized(); P_=D[n('Shoulder')].to_3x3(); M=fromto(P_@(HD[n('LowerArm')]-HD[n('UpperArm')]),u_)@P_; hz=l-u_*l.dot(u_)
        if hz.length>.05: hz.normalize(); z=(M@RR[n('UpperArm')]).col[2]; M=Matrix.Rotation(rad(near('上腕'+s,deg(math.atan2(u_.dot(z.cross(hz)),z.dot(hz)))))*k[i][1].get('tw',.5),3,u_)@M
        put(n('UpperArm'),M); M=fromto(M@(HD[n('Hand')]-HD[n('LowerArm')]),l)@M
        F_,N_=ortho(F_,N_); Hm=Matrix((F_.cross(N_),F_,N_)).transposed(); y=(M@RR[n('Hand')]).col[1]; Mh=fromto(y,F_)@M@RR[n('Hand')]; tw=near('前腕'+s,deg(math.atan2(F_.dot(Mh.col[2].cross(N_)),Mh.col[2].dot(N_))))
        WARN.setdefault(('手首の曲げ',si,s),[]).append(deg(y.angle(F_))); WARN.setdefault(('前腕のひねり',si,s),[]).append(abs(tw))
        put(n('LowerArm'),Matrix.Rotation(rad(tw*.5),3,l)@M); put(n('Hand'),Hm@RR[n('Hand')].inverted())
        fa=k[i][1].get('fan',1.)
        if i+1<len(k) and f>k[i][0]: fa+=(k[i+1][1].get('fan',1.)-fa)*t_
        for j,b in enumerate(FING): Q[n(b+'1')]=Euler((rad(cu[0]+j*3*fa),0,0)); Q[n(b+'2')]=Euler((rad(cu[1]+j*4*fa),0,0))
        if 'cf' in k[i][1]:                                                              # cf=指ごとの曲げ[(付け根,先)×4]。頭などの丸い面に、1本ずつ沿わせたいとき
            for b,(c1,c2) in zip(FING,k[i][1]['cf']): Q[n(b+'1')]=Euler((rad(c1),0,0)); Q[n(b+'2')]=Euler((rad(c2),0,0))
        to=k[i][1].get('tho',(0,0)); Q[n('Thumb1')]=Euler((rad(to[0]),rad(to[1]*m),rad(-cu[2]*m))); Q[n('Thumb2')]=Euler((0,0,rad(-cu[1]*.5*m)))
    return D,Q,loc
def campos(si,f):
    k=CAM[si]; t=(f/89.)
    if 'keys' in k: az,el,ds,_,*T=at(k['keys'],f); c,n=math.cos(rad(el)),math.sin(rad(el)); return (T[0]+ds*c*math.sin(rad(az)),T[1]+ds*c*math.cos(rad(az)),T[2]+ds*n)      # keys=(コマ,(横の角度,見下ろす角度,距離,画面の傾き,見る点x,前,高さ))。寄りながら回り込む場面用
    az,el,ds=[a+(b-a)*t for a,b in zip(k['a'],k['b'])]; c,n=math.cos(rad(el)),math.sin(rad(el)); T=k['at']; return (T[0]+ds*c*math.sin(rad(az)),T[1]+ds*c*math.cos(rad(az)),T[2]+ds*n)
# ==================== 全コマをキーにする ====================
act=bpy.data.actions.new('Date'); arm.animation_data_create().action=act; TR={}
SW=('Comb','HoodStrap','Apron')
for b in PB: b.rotation_mode='QUATERNION'
def write(b,path,rows):
    rows=np.array(rows,float)
    for i in range(rows.shape[1]):
        c=act.fcurves.new(f'pose.bones["{b}"].{path}',index=i,action_group=b); c.keyframe_points.add(END); c.keyframe_points.foreach_set('co',np.c_[np.arange(1,END+1),rows[:,i]].ravel()); c.keyframe_points.foreach_set('interpolation',[0 if (f+1)%CUT==0 else 1 for f in range(END)]); c.update()
DD=[]; hl=[]; TWP.clear()
for f in range(END):
    D,Q,loc=solve(f//CUT,f%CUT); DD.append(D); hl.append(loc*S)
    for b,q in Q.items(): q=q.to_quaternion() if not isinstance(q,Qu) else q; TR.setdefault(b,[]).append(q)
def cont(l):
    for a,b in zip(l,l[1:]):
        if a.dot(b)<0: b.negate()
    return l
for b,l in TR.items(): write(b,'rotation_quaternion',cont(l))
write('Hips','location',hl)
for k,v in WARN.items(): print('確認',k,'最大',round(max(v),1) if not isinstance(v[0],tuple) else (len(v),max(v,key=lambda t:t[1])))
# 腰布に隠れるお尻と太ももだけを芯へ寄せる形(このファイルだけに足す)。深く曲げたとき腰布から突き抜けないようにする
# 軽量版に入っている形(110番)は、作り直す
o=OB['Body']; q=o.data.shape_keys.key_blocks.get('UnderSkirt'); q and o.shape_key_remove(q); k=o.shape_key_add(name='UnderSkirt',from_mix=False); st_=lambda x,a,b:sm((x-a)/(b-a))
for i,v in enumerate(o.data.vertices):
    x,y,z=v.co.x/S,1246-v.co.z/S,-v.co.y/S
    if 645<y<800 and abs(x)<150:
        w=st_(y,645,680)*(1-st_(y,772,800)); d=Ve((x-math.copysign(min(abs(x),70),x),z+4)); q=d.length; m=w*UNDER*min(1,q/40)
        if q>1: d*=(q-m)/q; k.data[i].co=((math.copysign(min(abs(x),70),x)+d.x)*S,-(d.y-4)*S,v.co.z)
k.value=1
# ==================== 表情と筋肉 ====================
def shapes(o,name,tab):
    sk=o.data.shape_keys; sk.animation_data_create().action=bpy.data.actions.new(name)
    for n,l in tab.items():
        kb=sk.key_blocks[n]
        for f,v in l: kb.value=v; kb.keyframe_insert('value',frame=f)
    for c in sk.animation_data.action.fcurves:
        for k in c.keyframe_points: k.interpolation='CONSTANT' if int(k.co.x)%CUT==0 else 'BEZIER'; k.handle_left_type=k.handle_right_type='AUTO_CLAMPED'
        c.update()
def scenekeys(l,rest=0.):
    """(カット, コマ, 値) → 各カットの頭と尻にも値を置き、切り替わりをまたいで混ざらないようにする"""
    o=[]
    for s in range(5):
        q=[(f,v) for a,f,v in l if a==s]; a=q[0][1] if q else rest; b=q[-1][1] if q else rest
        if not q or q[0][0]>0: q=[(0,a)]+q
        if q[-1][0]<89: q.append((89,b))
        o+=[(s*CUT+f+1,v) for f,v in q]
    return o
shapes(OB['Head'],'DateFace',{n:scenekeys(FACE.get('shut',[])+[(s,f+d,v) for s,f in FACE['blink'] for d,v in ((-3,0),(0,1),(1,1),(4,0))] if n=='Blink' else l) for n,l in dict(FACE,Blink=[]).items() if n not in ('blink','shut')})
kb2=OB['Body'].data.shape_keys
shapes(OB['Body'],'DateFlex',{k.name:[(1+90*s+j*(89 if j else 0),FLEX.get(k.name[5:].replace('_L','').replace('_R',''),[.12]*5)[s]) for s in range(5) for j in (0,1)] for k in kb2.key_blocks if k.name[:5]=='Flex_'})
# ==================== 揺れ物(慣性と減衰) ====================
dg=bpy.context.evaluated_depsgraph_get(); SWAY=dict(Comb=dict(par='Head',n=2,hz=4.6,z=.36,lim=(9,8)),HoodStrap_L=dict(par='Head',n=3,hz=2.5,z=.42,lim=(14,9,8)),HoodStrap_R=dict(par='Head',n=3,hz=2.5,z=.42,lim=(14,9,8)),Apron=dict(par='Hips',n=4,hz=1.9,z=.46,lim=(8,8,9,10)))
def bones(c): b,e=(c[:-2],c[-2:]) if c[-2]=='_' else (c,''); return [f'{b}{i+1}{e}' for i in range(SWAY[c]['n'])]
acc=OB['Accessories']; sway_names={b for c in SWAY for b in bones(c)}; gi={g.index:g.name for g in acc.vertex_groups}; isw=np.array([sum(g.weight for g in v.groups if gi[g.group] in sway_names)>.02 for v in acc.data.vertices]); afc=[tuple(p.vertices) for p in acc.data.polygons if not isw[list(p.vertices)].any()]; bfc=[tuple(p.vertices) for p in OB['Body'].data.polygons]
# 襟や腰布の裏側(体のすぐ上で、体の方を向いた面)は衝突の相手にしない。相手にすると、少し沈んだ垂れが裏側へ引き込まれる
_b=BVHTree.FromPolygons([v.co.copy() for v in OB['Body'].data.vertices],bfc); _v=acc.data.vertices
def inner(q):
    a,b,c=[_v[i].co for i in q]; n=(b-a).cross(c-a).normalized(); m=(a+b+c)/3; h=_b.ray_cast(m+n*.1*S,n,45*S); return h[0] is not None or (_b.find_nearest(m)[0]-m).dot(_b.find_nearest(m)[1])>0
afc=[q for q in afc if not inner(q)]; print('衝突に使う装飾品の面',len(afc))
def noarm(o,q):
    G=[g.name for g in o.vertex_groups]; a=[sum(g.weight for g in v.groups if G[g.group][:8] in ('LowerArm','Hand_L','Hand_R') or G[g.group][:-3] in FING+('Thumb',))>.3 for v in o.data.vertices]; return [p for p in q if not any(a[i] for i in p)]
bfn,afn=noarm(OB['Body'],bfc),noarm(acc,afc)
def collider(arms=True):
    v=[];fc=[]
    for o,q in ((OB['Body'],bfc if arms else bfn),(acc,afc if arms else afn)):
        e=o.evaluated_get(dg); m=e.to_mesh(); n=len(v); v+=[x.co.copy() for x in m.vertices][:len(o.data.vertices)]; fc+=[tuple(i+n for i in t) for t in q]; e.to_mesh_clear()
    return BVHTree.FromPolygons(v,fc)
for o in OB.values():
    for m in o.modifiers:
        if m.type=='SOLIDIFY': m.show_viewport=False
def sd(bv,p,floor):
    l,n,_,d=bv.find_nearest(p,.12); q=(99,None) if l is None else ((p-l).dot(n),n)
    return (p.z-floor,Ve((0,0,1))) if floor is not None and p.z-floor<q[0] else q
WID={'Apron':44,'HoodStrap_L':14,'HoodStrap_R':14}
arm.data.pose_position='REST'; bpy.context.view_layer.update(); rb=collider(); CLR={}
for c in WID:
    for b in bones(c):
        t=arm.data.bones[b].tail_local; CLR[b]=[min(14*S,sd(rb,t+Ve((w*WID[c]*S,0,0)),None)[0]) for w in (-1,0,1)]
arm.data.pose_position='POSE'; BV=[]; PIN=[]
def pinch(h): p=arm.pose.bones; return (p['Index2_'+h].tail+p['Thumb2_'+h].tail)/2     # 人差し指と親指の先の間
for f in range(END): sc.frame_set(f+1); PIN.append({h:pinch(h) for h in 'LR'}); BV.append(collider(SCENES[f//CUT].get('straparm',True)))
met=lambda M:Matrix.Translation(M.translation*S)@M.to_3x3().to_4x4()
def reach(hd,LL,p,out,log=True):
    """手でつまんだ垂れ: 根元 hd から、長さ LL の骨の並びの先が p に届く向き。余った長さは out の側へたるむ"""
    m=len(LL); J=[hd]+[hd.lerp(p,a)+out*(sum(LL)*b) for a,b in {2:((.62,.2),),3:((.4,.22),(.75,.16))}[m]]+[p.copy()]
    for _ in range(24):
        J[m]=p.copy()
        for i in range(m-1,-1,-1): J[i]=J[i+1]+(J[i]-J[i+1]).normalized()*LL[i]
        J[0]=hd.copy()
        for i in range(m): J[i+1]=J[i]+(J[i+1]-J[i]).normalized()*LL[i]
    if log: WARN.setdefault('つまんだ布と指のずれ',[]).append((J[m]-p).length/S)
    return [(b-a).normalized() for a,b in zip(J,J[1:])]
SUB=6; dt=1/30/SUB; amp={}; hit=0
for c,k in SWAY.items():
    B=bones(c); w=2*math.pi*k['hz']; par=k['par']; out={b:[] for b in B}
    for f in list(range(-24,END)):
        si=max(f,0)//CUT; sc_=SCENES[si]; new=f==-24 or (f>0 and f%CUT==0)
        for rep in range(25 if new and f>=0 else 1):                                         # カットの頭では、その姿勢で落ち着くまで先に揺らしておく
            F=max(f,0); G1=met(DD[F][par]); G0=G1 if new or f<=0 else met(DD[F-1][par]); first=new and rep==0
            if first: x=[None]*len(B); v=[Ve() for _ in B]; T0=[None]*len(B); pq=[None]*len(B)
            for u in range(1 if first else SUB):
                t=(u+1)/SUB if not first else 1; l0,q0,_=G0.decompose(); l1,q1,_=G1.decompose(); G=q0.slerp(q1,t).to_matrix(); PR=G.copy(); hd=l0.lerp(l1,t)+G@(HD[B[0]]*S); res=[]
                hk=sc_.get('hold',{}).get(c); hw=0                                             # hold=dict(垂れの名前=(手, コマ→つまむ強さ0〜1, たるむ向き, 揺れ幅の倍率, (何本目の骨の, どこをつまむか)))。つまんだ所より先は自然に垂れる
                if hk:
                    F0=F if new or f<=0 else F-1; hw=hk[1](F0%CUT)*(1-t)+hk[1](F%CUT)*t; hn,hr=hk[4] if len(hk)>4 else (3,.85); rs=reach(hd,[arm.data.bones[b].length*(hr if i_==hn-1 else 1) for i_,b in enumerate(B[:hn])],PIN[F0][hk[0]].lerp(PIN[F][hk[0]],t),v3(hk[2]).normalized(),hw>=1) if hw>0 else None
                hn=3 if not hk or len(hk)<5 else hk[4][0]
                for i,b in enumerate(B):
                    P=G@RR[b]; L=arm.data.bones[b].length; r=P.col[1].copy(); gr=sc_['strapg'] if c[0]=='H' else 0
                    if c[0]=='H': sd_=sc_.get('strapd',(0,0,-1)); sd_=sd_[c[-1]] if isinstance(sd_,dict) else sd_; r=(r*(1-gr)+v3((sd_[0]*(-1 if c[-1]=='L' else 1),sd_[1],sd_[2])).normalized()*gr).normalized()   # strapd=(内側へ, 前へ, 上へ)。左右で変えるときは dict(L=…,R=…)
                    if c=='Apron' and sc_.get('apron'): ap=sc_['apron']; r=v3((ap(F%CUT) if callable(ap) else ap)[i]).normalized()      # 寝返りのように体の向きが変わる場面は、コマの関数で渡す
                    hw_=hw if hk and i<hn else 0
                    if hw_>0: r=Qu().slerp(r.rotation_difference(rs[i]),hw_)@r
                    T=hd+r*L
                    if x[i] is None: x[i]=T.copy(); T0[i]=T.copy()
                    vt=(T-T0[i])/dt if not first else Ve(); a=(T-x[i])*w*w-(v[i]-vt)*2*k['z']*w; v[i]+=a*dt; x[i]+=v[i]*dt; T0[i]=T.copy(); d=(x[i]-hd).normalized(); an=r.angle(d); lm=rad(k['lim'][i]*(hk[3] if hk else 1))
                    if an>1e-5: d=Qu(r.cross(d).normalized(),lm*math.tanh(an/lm)*(1-hw_))@r
                    if c in WID and u==(0 if first else SUB-1) and not (c=='Apron' and sc_.get('apronfree')):                            # 体・衣装・ベッドの外へ押し出す向き。急に反転しないよう、少しずつ変える(apronfree=体の下に隠れる前垂れは押し出さない。横へ逃げて腰布の外にのぞくため)
                        X=(PR@Ve((1,0,0)))*WID[c]*S; Fd=(PR@Ve((0,-1,0))).normalized(); d0=d.copy(); fl=None if si<2 else 3*S; pf=sc_.get('pushf',.4)
                        for _ in range(12):
                            mx=0;nn=None
                            for o_,cl in zip((-1,0,1),CLR[b]):
                                for at_ in (1.,.5):
                                    s_,n_=sd(BV[F],hd+d*L*at_+X*o_,fl)
                                    if n_ is not None and (cl-s_)/at_>mx+1e-4: mx=(cl-s_)/at_; nn=n_
                            if nn is None: break
                            d=(d+(nn*(1-pf)+Fd*pf).normalized()*min(mx,.03)/L).normalized(); hit+=1
                        an=d0.angle(d); w_=Qu(d0.cross(d).normalized(),min(an,rad(40))) if an>1e-4 else Qu(); pq[i]=w_ if pq[i] is None else pq[i].slerp(w_,.12); d=d0
                    if c in WID and pq[i] is not None: d=Qu().slerp(pq[i],1-hw_)@d
                    M=fromto(P.col[1],d)@P; res.append((b,(P.inverted()@M).to_quaternion())); G=M@RR[b].inverted(); hd=hd+d*L
        if f>=0:
            for b,q in res: out[b].append(q); amp[b]=max(amp.get(b,0),deg(2*math.acos(min(1,abs(q.w)))))
    for b,l in out.items():                                                                # 仕上げに、カットの中だけで軽くならす
        q=np.array([list(a) for a in cont(l)]); g_=np.exp(-.5*(np.arange(-4,5)/1.4)**2); g_/=g_.sum(); o_=[]
        for s in range(5):
            z=q[s*CUT:s*CUT+CUT]; z=np.pad(z,((4,4),(0,0)),'edge'); z=sum(z[j:j+CUT]*g_[j] for j in range(9)); o_.append(z/np.linalg.norm(z,axis=1)[:,None])
        write(b,'rotation_quaternion',np.concatenate(o_))
print('つまんだ布と指のずれ 最大',round(max(WARN.get('つまんだ布と指のずれ',[0])),1)); print('揺れの最大角',{b:round(v) for b,v in amp.items()},'押し出し',hit)
# ==================== 頭巾のすそ(首をかしげたとき、襟と肩に刺さらないよう持ち上げる) ====================
def hem():
    """場面の hem=('L',…) の側のすそを、襟と肩の上に乗る高さまで持ち上げるシェイプ。高さは首のかしげに合わせてコマごとに決める"""
    use={s for c in SCENES for s in c.get('hem',())}
    if acc.data.shape_keys: acc.shape_key_clear()                                          # 軽量版に入っている形(110番)は、この動きに合わせて作り直す
    if not use: return
    me=acc.data; hg=acc.vertex_groups['Head'].index; co=np.array([v.co[:] for v in me.vertices])/S; hw=np.array([sum(g.weight for g in v.groups if g.group==hg) for v in me.vertices]); own=hw+isw>.3
    oth=[tuple(p.vertices) for p in me.polygons if not own[list(p.vertices)].any()]; acc.shape_key_add(name='Basis',from_mix=False); tab={}
    ss=lambda x,a,b:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
    for s in sorted(use):
        X=co[:,0]*(1 if s=='L' else -1); w=hw*(X>0)*ss(X,82,100)*(1-ss(co[:,2],945,1060)); ix=np.flatnonzero((w>.6)&(co[:,2]<956)&(-co[:,1]>-62)); need=np.zeros(END)
        for f in range(END):
            if s not in SCENES[f//CUT].get('hem',()): continue
            sc.frame_set(f+1); ea,eb=acc.evaluated_get(dg),OB['Body'].evaluated_get(dg); ma,mb=ea.to_mesh(),eb.to_mesh(); n=len(me.vertices); va=[v.co.copy() for v in ma.vertices][:n]; T=[BVHTree.FromPolygons(va,oth),BVHTree.FromPolygons([v.co.copy() for v in mb.vertices][:len(OB['Body'].data.vertices)],bfc)]; ea.to_mesh_clear(); eb.to_mesh_clear()
            u=(DD[f]['Head'].to_3x3()@Ve((0,0,1))).normalized()
            for i in ix:
                for t_ in T:
                    h=t_.ray_cast(va[i]+u*90*S,-u,90*S)
                    if h[0] is not None: need[f]=max(need[f],(90-h[3]/S+4)/w[i])
        for c in range(5):                                                               # カットの中だけでならす。足りなくならないよう、前後の最大を取ってから
            z=np.pad(need[c*CUT:c*CUT+CUT],6,'edge'); z=np.array([z[k:k+7].max() for k in range(CUT+6)]); need[c*CUT:c*CUT+CUT]=[z[k:k+7].mean() for k in range(CUT)]
        top=max(need.max(),1e-6); k=acc.shape_key_add(name='HoodHem_'+s,from_mix=False); d=co.copy(); d[:,2]+=w*top; d[:,0]+=np.sign(co[:,0])*w*top*.12; k.data.foreach_set('co',(d*S).astype('f').ravel()); k.value=0; tab['HoodHem_'+s]=need/top; print('すそを持ち上げる量',s,'最大',round(top,1),'最小',round(need[need>0].min(),1) if (need>0).any() else 0)
    sk=me.shape_keys; sk.animation_data_create().action=bpy.data.actions.new('DateHem')
    for n,v in tab.items():
        c=sk.animation_data.action.fcurves.new(f'key_blocks["{n}"].value'); c.keyframe_points.add(END); c.keyframe_points.foreach_set('co',np.c_[np.arange(1,END+1),v].ravel()); c.keyframe_points.foreach_set('interpolation',[0 if (f+1)%CUT==0 else 1 for f in range(END)]); c.update()
hem()
# ==================== 画面 ====================
BLUE=(0,.003,.95); st=bpy.data.collections.new('Stage'); sc.collection.children.link(st); w=bpy.data.worlds.new('BlueWorld'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(*BLUE,1)
cd=bpy.data.cameras.new('Camera'); cam=bpy.data.objects.new('Camera',cd); st.objects.link(cam); sc.camera=cam; cd.sensor_width=36; cd.clip_end=200; cam.rotation_mode='QUATERNION'
for f in range(END):
    si=f//CUT; p=v3(campos(si,f%CUT))*S; kk=at(CAM[si]['keys'],f%CUT) if 'keys' in CAM[si] else None; tg,ro=(kk[4:],kk[3]) if kk is not None else (CAM[si]['at'],CAM[si].get('roll',0)); cd.lens=CAM[si].get('lens',62); cd.keyframe_insert('lens',frame=f+1); cam.location=p; cam.rotation_quaternion=(v3(tg)*S-p).to_track_quat('-Z','Y')@Qu((0,0,1),rad(ro)); cam.keyframe_insert('location',frame=f+1); cam.keyframe_insert('rotation_quaternion',frame=f+1)
for c in list(cam.animation_data.action.fcurves)+list(cd.animation_data.action.fcurves):
    for k in c.keyframe_points: k.interpolation='CONSTANT' if int(k.co.x)%CUT==0 else 'LINEAR'
# 見えない家具の目印(ビューポートで枠だけ見える。レンダリングには映らない)
gd=bpy.data.collections.new('Guide'); sc.collection.children.link(gd); gd.hide_render=True
def box(n,a,b):
    V=[v3((x,y,z))*S for x in (a[0],b[0]) for y in (a[1],b[1]) for z in (a[2],b[2])]; me=bpy.data.meshes.new(n); me.from_pydata(V,[],[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]); o=bpy.data.objects.new(n,me); gd.objects.link(o); o.display_type='WIRE'; o.hide_render=True; return o
for o,ss in ((box('Guide_SofaSeat',(-420,BACK,0),(420,190,SEAT)),(0,1)),(box('Guide_SofaBack',(-420,BACK-90,0),(420,BACK,620)),(0,1)),(box('Guide_Bed',(-900,-900,-160),(900,900,0)),(2,3,4))):
    for s in range(5): o.hide_viewport=s not in ss; o.keyframe_insert('hide_viewport',frame=s*CUT+1)
sys.path.insert(0,R_+'/scripts'); src=open(R_+'/scripts/85_debut_anim.py').read(); a=src.index('# 輪郭線(ふだんはオフの既存の設定)'); b=src.index('r=sc.render; r.resolution_x'); exec(src[a:b])   # 輪郭線は前作と同じ仕組みを使う
r=sc.render; r.resolution_x,r.resolution_y,r.resolution_percentage=1920,1080,100; sc.eevee.taa_render_samples=32; r.use_motion_blur=False; r.image_settings.file_format='PNG'; r.filepath='//date_frames/'; sc.view_settings.view_transform='Standard'
for i,n in enumerate(('ソファーでお出迎え','隣をポンポン','うつ伏せ','横向き','仰向けでおねだり')): sc.timeline_markers.new(n,frame=i*CUT+1)
sc.frame_set(1); bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT); print('DATE OK','キー数',sum(len(c.keyframe_points) for c in act.fcurves))
