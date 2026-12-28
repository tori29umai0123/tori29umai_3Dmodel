"""お披露目アニメーション(30fps・1〜300コマ)を、リグ付きの軽量版に付ける。元の .blend は開くだけで、別名で保存する。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/85_debut_anim.py [-- 出力.blend]
体・腕・頭は要所のキーだけを打つ(タイムラインで直せる)。脚は足の置き場所から、揺れ物は親の動きから計算して毎コマのキーにする。
長さは造形と同じ単位(身長約1200)。L側で書いた値はR側では鏡写しになる"""
import bpy, numpy as np, math, sys, os
from mathutils import Vector as Ve, Matrix, Quaternion as Qu, Euler
from mathutils.bvhtree import BVHTree
R_=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R_+'/output_game/muscle_chicken_debut.blend'
S=1.8/1210; END=300; PRE=-11; sc=bpy.context.scene; arm=bpy.data.objects['Armature']; PB=arm.pose.bones; OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}
co=lambda p:Ve((p[0]*S,-p[2]*S,(1246-p[1])*S)); rad=math.radians
sc.render.fps=30; sc.frame_start,sc.frame_end=1,END
act=bpy.data.actions.new('Debut'); arm.animation_data_create().action=act
REST={b.name:b.matrix_local.copy() for b in arm.data.bones}; RR={k:m.to_3x3() for k,m in REST.items()}
for b in PB: b.rotation_mode='XYZ' if b.name in ('Root','Hips','Spine','Chest','UpperChest','Neck','Head','Shoulder_L','Shoulder_R') or b.name[:-3] in ('Index','Middle','Ring','Little','Thumb') else 'QUATERNION'
last={}
def key(b,f,rot=None,loc=None,scale=None):
    b=PB[b]
    if rot is not None:
        if b.rotation_mode=='QUATERNION':
            q=rot.copy(); p=last.get(b.name)
            if p is not None and p.dot(q)<0: q.negate()
            last[b.name]=q; b.rotation_quaternion=q; b.keyframe_insert('rotation_quaternion',frame=f,group=b.name)
        else: b.rotation_euler=rot if isinstance(rot,Euler) else [rad(x) for x in rot]; b.keyframe_insert('rotation_euler',frame=f,group=b.name)
    if loc is not None: b.location=[x*S for x in loc]; b.keyframe_insert('location',frame=f,group=b.name)
    if scale is not None: b.scale=scale; b.keyframe_insert('scale',frame=f,group=b.name)
# ==================== 1. 場所と向き ====================
V0=20.; TOT=26*V0+17*V0/2; YAW0=50.                                 # 歩く速さ(1コマあたり)、歩く距離、入ってくる向き
walk=lambda f:(f-1)*V0 if f<=27 else TOT-V0*max(0,44-f)**2/34
def root(f):
    s=walk(f)-TOT; return s*math.sin(rad(YAW0)),-s*math.cos(rad(YAW0))
YAW=[(PRE,YAW0),(27,YAW0),(43,0),(103,-6),(122,74),(127,72),(161,68),(182,184),(187,180),(221,176),(242,364),(247,360),(END,360)]
def ease(keys,f):
    """なめらかな加減速で値を求める(足の置き場所の計算用)"""
    if f<=keys[0][0]: return keys[0][1]
    for (a,x),(b,y) in zip(keys,keys[1:]):
        if f<=b: t=(f-a)/(b-a); return x+(y-x)*t*t*(3-2*t)
    return keys[-1][1]
for f in list(range(PRE,45,4))+[44]: x,y=root(f); key('Root',f,loc=(x,y,0))
for f,y in YAW: key('Root',f,rot=(0,0,y))
# ==================== 2. 体の要所のポーズ ====================
# 胴: (コマ, 前へ倒す, 左へひねる, 横へ倒す) を背骨3本に分ける
def torso(f,x,y=0,z=0):
    for i,(b,w,d) in enumerate((('Spine',.3,0),('Chest',.35,1),('UpperChest',.35,2))): key(b,f+d if 1<f<END-3 else f,(x*w,y*w,z*w))
def hips(f,x,up,fr,rx=0,ry=0,rz=0): key('Hips',f,(rx,ry,rz),(x,up,fr))
def neck(f,nx,hx,y=0,z=0,st=1.):
    """首を倒す・頭を倒す・向き・かしげ・伸び。首と頭に分ける"""
    key('Neck',f,(nx,y*.35,z*.3),scale=(1,st,1)); key('Head',f,(hx,y*.65,z*.7),scale=(1,1/st,1))
def mirror(v): return (v[0],-v[1],-v[2])
sh_now={}
def shoulder(f,x,z,side='LR'):
    for s in side: v=(x,0,z); v=v if s=='L' else mirror(v); key('Shoulder_'+s,f,v); sh_now[s]=v
L1=(REST['LowerArm_L'].translation-REST['UpperArm_L'].translation).length; L2=(REST['Hand_L'].translation-REST['LowerArm_L'].translation).length
def fromto(a,b): return a.normalized().rotation_difference(b.normalized()).to_matrix()
def armpose(f,side,up=None,low=None,wrist=None,pole=(1,-.3,-.2),tw=.5,hand=(0,0,0),palm=(-1,0,0),curl=(75,85)):
    """腕。胸から見た向き(外,前,上)を up=上腕 low=前腕 で書くか、wrist=手首の位置(造形の座標)と pole=肘を張る向きで書く。
    tw=肘の曲がる向きへ上腕をひねる割合 palm=手のひらを向ける先 hand=手の曲げ curl=指の曲げ"""
    for s in side:
        g=1 if s=='L' else -1; ax=lambda d:Ve((d[0]*g,-d[1],d[2])).normalized(); n=lambda b:b+'_'+s
        Msh=RR[n('Shoulder')]@Euler([rad(v) for v in sh_now[s]]).to_matrix()                      # 胸を基準にした肩の向き
        H=REST[n('Shoulder')].translation+Msh@(RR[n('Shoulder')].inverted()@(REST[n('UpperArm')].translation-REST[n('Shoulder')].translation))
        if wrist is not None:
            W=co((wrist[0]*g,)+tuple(wrist[1:])); d=W-H; D=min(d.length,(L1+L2)*.995); e=d.normalized(); a=(L1**2-L2**2+D*D)/(2*D); h=math.sqrt(max(L1**2-a*a,0)); p=ax(pole); p=(p-e*p.dot(e)).normalized(); K=H+e*a+p*h; u=(K-H).normalized(); l=(H+e*D-K).normalized()
        else: u,l=ax(up),ax(low)
        P=Msh@RR[n('Shoulder')].inverted()@RR[n('UpperArm')]; M=fromto(P.col[1],u)@P; hz=(l-u*l.dot(u))
        if hz.length>.05: hz.normalize(); z=M.col[2]; an=math.atan2(u.dot(z.cross(hz)),z.dot(hz)); M=Matrix.Rotation(an*tw,3,u)@M
        key(n('UpperArm'),f,(P.inverted()@M).to_quaternion())
        P=M@RR[n('UpperArm')].inverted()@RR[n('LowerArm')]; N=fromto(P.col[1],l)@P; z=N@RR[n('LowerArm')].inverted()@RR[n('Hand')].col[2]; z=(z-l*z.dot(l)).normalized(); pz=ax(palm); pz=(pz-l*pz.dot(l)).normalized()
        sup=max(-125,min(125,math.degrees(math.atan2(l.dot(z.cross(pz)),z.dot(pz))))); N=Matrix.Rotation(rad(sup*.3),3,l)@N; key(n('LowerArm'),f,(P.inverted()@N).to_quaternion())
        hx,hy,hz_=hand; q=Euler((rad(hx),0,rad(hz_*g))).to_matrix(); q=Matrix.Rotation(rad(sup*.7+hy*g),3,'Y')@q; key(n('Hand'),f,q.to_quaternion())
        for i,b in enumerate(('Index','Middle','Ring','Little')): key(n(b+'1'),f,(curl[0]+i*2,0,0)); key(n(b+'2'),f,(curl[1],0,0))
        key(n('Thumb1'),f,(0,0,-curl[0]*.42*g)); key(n('Thumb2'),f,(0,0,-curl[1]*.52*g))
# ---- 入場(1〜45): 胸を張った大股の歩き。右左の着地に合わせて腰が上下・左右に動く ----
STEP=[(-14,'L'),(-2,'R'),(10,'L'),(22,'R'),(34,'L')]                    # 着地のコマ
for f,s in STEP:
    g=1 if s=='L' else -1
    if f>PRE-4:
        f=max(f,PRE); hips(f,g*4,-30,0,2,-g*9,g*2)
        torso(f,-7,g*13,-g*2); shoulder(f,-8,6)
        for q,c in (('L',-g),('R',g)): armpose(f,q,up=(.72,.12+.30*c,-.66),low=(.36,.45+.32*c,-.80),tw=.2,curl=(55,60))
    if f+6<38: hips(f+6,g*17,-15,0,1,0,-g*3)                          # 片足に乗った時がいちばん高い
# 首の前後: 着地で頭を残し、片足に乗る間にすばやく前へ突き出す
for f in (-8,4,16,28): neck(f-5,-20,17); neck(f+1,-24,20); neck(f+4,36,-30); 
neck(37,-10,8); neck(41,16,-16); neck(46,-4,2)
hips(44,0,-14,0); torso(44,-9); shoulder(44,-8,8); armpose(44,'LR',up=(.75,.0,-.62),low=(.40,.30,-.84),tw=.2,curl=(60,65))
# ---- フロントダブルバイセップス(46〜103) ----
hips(54,6,-44,-6,8); torso(54,20); neck(55,8,6); shoulder(54,18,-4)     # 予備動作: 沈んで腕を前で交差させる
armpose(54,'L',wrist=(114,572,222),pole=(1,-.2,-.1),tw=.4,curl=(75,85)); armpose(54,'R',wrist=(114,584,222),pole=(1,-.2,-.1),tw=.4,curl=(75,85))
armpose(59,'LR',up=(.93,.32,-.05),low=(.55,.75,.35),tw=.5,curl=(75,85))
hips(63,12,-7,4,-4); torso(62,-16); neck(63,-8,2); shoulder(63,-6,17)
DB=dict(low=(.16,.16,.97),palm=(-.8,-.1,-.6),tw=.85,hand=(14,0,0),curl=(85,95))
armpose(64,'LR',up=(.94,.02,.33),**DB); hips(67,12,-12,2,-3); torso(66,-11); shoulder(67,-6,13); armpose(68,'LR',up=(.97,.05,.17),**DB); neck(68,-4,0)
neck(74,-4,0); neck(77,-4,-4,31,8); neck(84,-4,-4,31,8); neck(87,-4,-4,-31,-8); neck(94,-4,-4,-31,-8); neck(97,-4,0)   # 自分の力こぶを左右とも、鳥らしくカクッと確認
torso(80,-11); hips(80,12,-12,2,-3); shoulder(80,-6,13); armpose(80,'LR',up=(.97,.05,.17),**DB)
shoulder(83,-4,9); armpose(83,'LR',up=(.97,.09,.08),**dict(DB,low=(.22,.20,.95))); shoulder(87,-8,16); armpose(87,'LR',up=(.96,.04,.24),**dict(DB,low=(.08,.16,.98))); torso(83,-8); torso(87,-13)
armpose(100,'LR',up=(.96,.04,.21),**DB); torso(100,-12); hips(101,12,-12,2,-3); shoulder(100,-7,14)
# ---- サイドチェスト(104〜161) ----
hips(108,-14,-32,0,5); torso(108,10,-10); shoulder(109,8,2); neck(108,4,2)
armpose(110,'LR',up=(.80,.42,-.42),low=(.10,.96,.05),tw=.4,curl=(40,45))
hips(116,16,-20,0,3); torso(117,8,10); neck(117,4,0,-45)
CL=dict(L=dict(wrist=(80,470,290),palm=(-.3,-.8,-.5),pole=(1,.4,-.2),tw=.35,hand=(34,0,0),curl=(45,50)),R=dict(wrist=(150,515,280),palm=(-.2,-.6,.8),pole=(1,.2,-.3),tw=.5,hand=(10,0,0),curl=(80,90)))
def clasp(f,dy=0,dz=0):
    for s,k in CL.items(): w=k['wrist']; armpose(f,s,**dict(k,wrist=(w[0],w[1]+dy,w[2]+dz)))
shoulder(121,10,-2); clasp(122,34,10); hips(123,18,-40,0,5); torso(123,12,-6); neck(124,6,0,-60)
hips(130,16,-20,0,-5); torso(129,-16,-26,3); shoulder(130,14,9); clasp(131,-8,-4); neck(131,-5,0,-52)
hips(134,16,-24,0,-4); torso(133,-12,-24,3); shoulder(134,14,9); clasp(135); neck(135,-3,0,-50)
hips(146,16,-24,0,-4); torso(144,-12,-24,3); shoulder(144,14,9); clasp(144); neck(144,-3,0,-50); neck(147,-3,-2,-46,-13); neck(154,-3,-2,-46,-13); neck(157,-3,0,-50)
shoulder(147,14,4); clasp(147,6,3); torso(147,-7,-21,3); shoulder(151,14,9); clasp(151,-6,-2); torso(150,-15,-26,3)
hips(158,16,-24,0,-4); torso(158,-14,-25,3); shoulder(158,14,9); clasp(158,-4,-2)
# ---- 華麗なターン → バックダブルバイセップス(162〜221) ----
hips(165,4,-30,0,2); torso(165,10,-20); shoulder(166,8,0); neck(165,3,2,-40)
armpose(166,'LR',up=(.62,.55,-.56),low=(-.25,.95,.10),tw=.4,curl=(60,65))
torso(175,2,16); hips(174,0,-14,0); neck(171,0,0,-50); neck(179,0,0,40)                                     # 顔は最後まで客席に残し、あとから追いつく
armpose(176,'LR',up=(.86,.40,-.32),low=(.30,.92,.10),tw=.45,curl=(60,65))
hips(184,0,-18,0,0); torso(184,18); shoulder(184,16,-2); neck(185,8,4); armpose(184,'LR',up=(.88,.45,-.18),low=(.20,.96,.12),tw=.5,curl=(75,85))
BB=dict(low=(.16,-.06,.98),palm=(-.8,.1,-.6),tw=.85,hand=(14,0,0),curl=(85,95))
hips(191,-10,-10,0,-2); torso(190,-9); shoulder(191,-14,17); armpose(192,'LR',up=(.94,-.16,.30),**BB); neck(191,-3,0)
hips(195,-10,-14,0,-2); torso(194,-5); shoulder(195,-13,13); armpose(196,'LR',up=(.97,-.13,.16),**BB); neck(195,0,0); neck(198,0,-3,58)            # 肩ごしにちらっと振り返る
for i,(f,g) in enumerate(((201,1),(205,-1),(209,1),(213,-1))): hips(f,-10+g*20,-18,0,3,g*5,-g*8.5); torso(f,-6,-g*4,g*8)
hips(217,-10,-14,0,-2); torso(217,-5); neck(214,0,-3,58); neck(217,0,0); armpose(217,'LR',up=(.97,-.13,.16),**BB); shoulder(217,-13,13)
# ---- 正面へ → モストマスキュラー → 鳴く(222〜300) ----
hips(224,-6,-18,0,0); torso(224,8,-14); neck(224,2,2,30); shoulder(225,6,2); armpose(226,'LR',up=(.80,.45,-.38),low=(.10,.98,.05),tw=.4,curl=(60,65))
hips(233,0,-16,0); torso(233,0,14); neck(231,0,0,55); neck(238,0,0,10); armpose(235,'LR',up=(.92,.25,-.28),low=(.55,.80,.05),tw=.4,curl=(60,65))
hips(243,0,-10,0,-4); torso(242,-14); shoulder(243,-14,10); neck(243,-6,-4); armpose(243,'LR',up=(.97,-.05,.12),low=(.55,.62,.55),tw=.45,curl=(70,80))   # 予備動作: 大きく開く
DX0,DX1,DX2,DZ=20,36,45,40
MM=dict(L=dict(wrist=(116,526,226),pole=(1,-.25,.40),palm=(-.2,-1,-.2),tw=.45,hand=(22,0,0),curl=(85,95)),R=dict(wrist=(116,526,226),pole=(1,-.25,.40),palm=(-.2,-1,-.2),tw=.45,hand=(22,0,0),curl=(85,95)))
def crab(f,dy=0,dz=0,dx=0):
    for s,k in MM.items(): w=k['wrist']; armpose(f,s,**dict(k,wrist=(w[0]+dx,w[1]+dy,w[2]+dz)))
hips(249,0,-46,-6,10); torso(249,24); shoulder(249,20,15); crab(250,4,16,DX0); neck(250,6,-26)
hips(253,0,-38,-6,9); torso(252,19); shoulder(253,17,18); crab(254); neck(254,3,-20)
for i,f in enumerate((255,257,259)): torso(f-1,19+(1.2 if i%2 else -.6)); crab(f,3 if i%2 else -2,0,DX0)                       # 力んで小さく震える
hips(260,0,-38,-6,9); hips(264,0,-50,-10,13); torso(263,27); neck(260,3,-20); neck(264,24,8,st=.96); crab(263,0,26,DX1); shoulder(263,20,12)       # 息を吸って沈む
hips(269,0,-12,2,-2); torso(268,-4,8); shoulder(269,4,12); crab(269,14,40+DZ,DX2); neck(270,4,-20,36,st=1.16)
neck(273,9,-12,38,st=1.08); neck(276,5,-22,42,st=1.19); neck(284,6,-21,42,st=1.18); hips(284,0,-13,2,-2); torso(283,-5,8); crab(283,14,40+DZ,DX2); shoulder(283,4,12)
hips(290,0,-44,-6,10); torso(289,22); shoulder(290,19,16); crab(290,2,16,DX0); neck(291,5,-24)
hips(294,0,-38,-6,9); torso(293,19); shoulder(294,17,18); crab(294); neck(295,3,-20); hips(END,0,-38,-6,9); torso(END,19); shoulder(END,17,18); crab(END); neck(END,3,-20)
# ==================== 3. 表情 ====================
sk=OB['Head'].data.shape_keys; kb=sk.key_blocks; sk.animation_data_create().action=bpy.data.actions.new('DebutFace')
def face(n,l):
    for f,v in l: kb[n].value=v; kb[n].keyframe_insert('value',frame=f)
bl=[]
for f in (20,46,74,104,126,152,170,222,246,262): bl+=[(f-2,0),(f,1),(f+1,1),(f+4,0)]
bl+=[(268,0),(271,.75),(284,.75),(288,0)]; face('Blink',bl)                                                         # 鳴く間は目を細める
face('Blink_R',[(1,0),(136,0),(138,1),(142,1),(145,0)])                                                                  # 決めポーズでウインク
face('MouthOpen',[(1,0),(61,0),(64,.55),(69,0),(127,0),(130,.45),(135,0),(188,0),(191,.5),(196,0),(246,0),(249,.7),(258,.45),(262,.1),(266,.1),(269,.8),(271,.35),(273,.85),(274,.4),(277,1),(280,.85),(283,1),(286,.6),(289,0),(END,0)])
face('LookLeft',[(1,0),(76,0),(78,.8),(84,.8),(86,0),(196,0),(199,.8),(213,.8),(216,0)]); face('LookRight',[(1,0),(86,0),(88,.8),(94,.8),(96,0),(110,0),(118,.6),(124,0)]); face('LookUp',[(1,0),(268,0),(271,.6),(284,.6),(288,0)])
# 筋肉の収縮(元モデルのシェイプキー Flex_*)を動かす: 一気に力む→硬く止まる→ゆっくり緩む(弾ませるとゴムに見えるので揺れ戻さない)
kb2=OB['Body'].data.shape_keys.key_blocks; OB['Body'].data.shape_keys.animation_data_create().action=bpy.data.actions.new('DebutFlex')
for k in kb2:
    if k.name[:5]=='Flex_': k.slider_min,k.slider_max=-.5,1.5
def flex(n,l):
    for k in ([n+'_L',n+'_R'] if 'Flex_'+n+'_L' in kb2 else [n]):
        for f,v in l: kb2['Flex_'+k].value=v; kb2['Flex_'+k].keyframe_insert('value',frame=f)
def pop(f,v=1,lo=.1,over=.06):
    """fコマ目に「ギュッ」: 4コマで一気に締まり、揺れ戻さずにそのまま固まる"""
    return [(f-4,lo),(f,v*(1+over)),(f+4,v)]
def again(f,v=1): return [(f-4,v*.7),(f,v*1.15),(f+5,v*1.08)]                       # 決めたあと、さらに絞り込んで止める
def seq(*l):
    """(コマ, 値) を並べる。近すぎるキーは後のものを優先する"""
    o=[]
    for p in l:
        for f,v in (p if isinstance(p,list) else [p]):
            while o and o[-1][0]>=f-1: o.pop()
            o.append((f,max(-.45,min(1.45,v))))
    return o
# 決めの瞬間から筋肉ごとに少しずつ遅らせ、前腕→力こぶ→肩→胸→背中→腹→脚と連鎖させる
LAG=dict(Forearms=0,Biceps=1,Triceps=1,Delts=1,Pecs=2,Traps=2,Lats=2,Obliques=3,Abs=3,Quads=2,Hamstrings=2,Calves=3)
#          歩き  フロント サイド バック モスト 鳴く  最後
POSE=dict(Forearms=(.3,.9,1,.9,1,.7,1),Triceps=(.3,.85,.8,.85,.9,.6,1),Delts=(.25,.8,.9,.9,1,.6,1),Traps=(.2,.5,.3,1,1,.5,1),Lats=(.3,.9,.2,1,.5,.4,.6),
          Obliques=(.2,.8,.7,.3,1,.6,1),Abs=(.3,.9,.7,.2,1,.6,1),Quads=(.25,.8,1,.5,1,.7,1),Hamstrings=(.2,.4,1,.9,.5,.4,.5),Calves=(.25,.7,1,1,.9,.7,.9))
def body(n):
    w,a,b_,c_,d_,e_,g_=POSE[n]; q=LAG[n]
    return seq((1,w),(46,w),pop(62+q,a),(101,a),(111,.1),(121,.1),pop(130+q,b_),again(150+q,b_),(158+q//2,b_),(169,.1),(182,.1),pop(191+q,c_),(217,c_),(228,.1),(241,.1),pop(249+q,d_),(262,.3),pop(271+q//2,e_,.3),(283,e_),pop(290+q//2,g_,.55),(END,g_))
for n in POSE: flex(n,body(n))
TAIL=[(217,.9),(228,.1),(241,.1),pop(250),(262,.25),pop(271,.7,.25),(283,.7),pop(291,1.1,.55),(END,1.1)]
flex('Biceps_L',seq((1,.15),(46,.15),pop(63,.85),(74,.7),again(79),(87,1.05),(94,.75),again(99,.95),(103,.95),(112,0),(122,0),pop(131,.5),(158,.5),(169,0),(182,0),pop(192,.85),(198,.7),again(203),(217,.9),*TAIL[1:]))
flex('Biceps_R',seq((1,.15),(46,.15),pop(63,.85),(74,.7),(85,.7),again(89),again(99,.95),(103,.95),(112,0),(122,0),pop(131,.8),again(151),(158,.9),(169,0),(182,0),pop(192,.85),(205,.7),again(210),(217,.95),*TAIL[1:]))
for s_,u in (('_L',1),('_R',0)):   # 胸筋は左右交互にギュッ・ギュッと締める
    bo=lambda a,n: [k for i in range(n) for k in ([(a+6*i,1.1),(a+6*i+3,1.1)] if (i+u)%2 else [(a+6*i,.35),(a+6*i+3,.35)])]   # 締めて止める・緩めて止める
    flex('Pecs'+s_,seq((1,.3),(46,.3),pop(66,.6),(80,.5),(86,.5),bo(88,3),(110,.1),(121,.1),pop(133,.55),again(152,.6),(159,.55),(169,0),(241,0),pop(251),bo(256,2),(265,.3),pop(273,.7,.3),(283,.7),pop(291,1.05,.55),(END,1.05)))
def curves(a): return list(a.fcurves)
for a in (act,sk.animation_data.action,OB['Body'].data.shape_keys.animation_data.action):
    for c in curves(a):
        for k in c.keyframe_points: k.interpolation='BEZIER'; k.handle_left_type=k.handle_right_type='AUTO' if 'Root' in c.data_path and 'location' in c.data_path else 'AUTO_CLAMPED'
        c.update()
# ==================== 4. 足の接地(置き場所 → 脚の回転) ====================
def spot(s,f,dx=112,fr=0,toe=12,yaw=None,heel=0,at=None):
    """fコマ目の体の位置を基準にした足の置き場所 (x,y,向き,かかとの上がり)"""
    g=1 if s=='L' else -1; x,y=root(min(f,44)) if at is None else at; w=ease(YAW,f) if yaw is None else yaw; c,n=math.cos(rad(w)),math.sin(rad(w)); a,b=g*dx,22-fr; return (x+a*c-b*n,y+a*n+b*c,w+g*toe,heel)
# (離れるコマ, 着くコマ, 置き場所, 上げる高さ)
FEET=dict(L=[(None,PRE-9,spot('L',-7,92,0,8)),(0,10,spot('L',17,92,0,8),46),(24,34,spot('L',44,124,0,16,0),40),(105,113,spot('L',44,112,-25,14,58),34),(165,173,spot('L',44,112,0,12,150),26),(182,189,spot('L',44,100,-62,6,180,34),20),(223,230,spot('L',44,110,0,10,286),24),(237,243,spot('L',44,142,0,22,360),34)],
          R=[(None,PRE-4,spot('R',5,92,0,8)),(12,22,spot('R',29,92,0,8),46),(35,43,spot('R',44,124,0,16,0),34),(49,56,spot('R',44,132,62,24,0),24),(112,121,spot('R',44,92,84,2,72,30),34),(172,181,spot('R',44,122,10,16,180),36),(229,238,spot('R',44,142,0,22,360),24)])
BALL=20.
def foot(s,f):
    """(足首の位置, 足の向き, かかとの上がり, 接地しているか)"""
    l=FEET[s]; cur=l[0][2]
    for a,b,p,h in l[1:]:
        if f>=b: cur=p
        elif f>a:
            t=(f-a)/(b-a); e=t*t*(3-2*t); d=(p[2]-cur[2]+180)%360-180; m=math.sin(math.pi*t)
            return cur[0]+(p[0]-cur[0])*e,cur[1]+(p[1]-cur[1])*e,cur[2]+d*e,cur[3]*(1-e)+p[3]*e+30*math.sin(math.pi*min(1,t*1.6))*(t<.625)-14*max(0,math.sin(math.pi*(t-.55)/.45))*(t>.55),h*m**.8,False
        else: break
    return cur+(0.,True)
def footmat(s,x,y,yaw,pitch,h):
    g=1 if s=='L' else -1; Z=Matrix.Rotation(rad(yaw),3,'Z'); a0=co((g*100,1146,-22)); o=Ve((g*100*S,22*S,0)); ball=Ve((g*108*S,-46*S,BALL*S)); Rx=Matrix.Rotation(rad(pitch),3,'X')
    pos=lambda p:Ve((x*S,y*S,h*S))+Z@(ball-o+Rx@(p-ball)); return pos(a0),Z@Rx,Z
def setq(b,M,P): return (P.inverted()@M).to_quaternion()
dg=bpy.context.evaluated_depsgraph_get(); legs={}; over=[]; T1=(REST['LowerLeg_L'].translation-REST['UpperLeg_L'].translation).length; T2=(REST['Foot_L'].translation-REST['LowerLeg_L'].translation).length; LOG={}
for f in range(PRE,END+1):
    sc.frame_set(f); HM=PB['Hips'].matrix.copy(); HR=HM.to_3x3()
    for s in 'LR':
        x,y,yaw,pi_,h,on=foot(s,f); H=HM@(REST['Hips'].inverted()@REST['UpperLeg_'+s].translation); lim=(T1+T2)*.9985; p0=pi_
        while True:                                                     # 届かないときは、つま先を支点にかかとを上げる
            An,F_,Tz=footmat(s,x,y,yaw,pi_,h); D=(An-H).length
            if D<=lim or pi_>p0+48: break
            pi_+=.5
        if D>lim: over.append((f,s,round((D-lim)/S,1)))
        fw=(Matrix.Rotation(rad(yaw),3,'Z')@Ve((0,-1,0)))+(HR@RR['Hips'].inverted()@Ve((0,-1,0))); e=(An-H).normalized(); D=min(D,lim); a=(T1**2-T2**2+D*D)/(2*D); hh=math.sqrt(max(T1**2-a*a,0)); p=(fw-e*fw.dot(e)).normalized(); K=H+e*a+p*hh
        def frame(d): d=d.normalized(); z=(fw-d*fw.dot(d)).normalized(); return Matrix((d.cross(z),d,z)).transposed()
        n=lambda b:b+'_'+s; P=HR@RR['Hips'].inverted()@RR[n('UpperLeg')]; U=frame(K-H); q1=setq(0,U,P); P=U@RR[n('UpperLeg')].inverted()@RR[n('LowerLeg')]; W=frame(An-K); q2=setq(0,W,P)
        P=W@RR[n('LowerLeg')].inverted()@RR[n('Foot')]; Fm=F_@RR[n('Foot')]; q3=setq(0,Fm,P); P=Fm@RR[n('Foot')].inverted()@RR[n('Toes')]; q4=setq(0,(Tz if pi_>0 else F_)@RR[n('Toes')],P)
        legs[f,s]=(q1,q2,q3,q4); LOG[f,s]=(x,y,yaw,pi_,h,on)
for s in 'LR':
    for f in range(PRE,END+1):
        for b,q in zip(('UpperLeg','LowerLeg','Foot','Toes'),legs[f,s]): key(b+'_'+s,f,q)
print('脚が届かないコマ',over)
# 腰布に隠れるお尻と太ももだけを芯へ寄せる形(このファイルだけに足す)。大きく動いたとき腰布から突き抜けないようにする
# 軽量版に入っている形(110番)は、作り直す
o=OB['Body']; q=o.data.shape_keys.key_blocks.get('UnderSkirt'); q and o.shape_key_remove(q); k=o.shape_key_add(name='UnderSkirt',from_mix=False); st_=lambda x,a,b:(lambda t:t*t*(3-2*t))(min(1,max(0,(x-a)/(b-a))))
for i,v in enumerate(o.data.vertices):
    x,y,z=v.co.x/S,1246-v.co.z/S,-v.co.y/S
    if 645<y<790 and abs(x)<150:
        w=st_(y,645,680)*(1-st_(y,765,790)); d=Ve((x-math.copysign(min(abs(x),70),x),z+4)); q=d.length; m=w*14*min(1,q/40)
        if q>1: d*=(q-m)/q; k.data[i].co=((math.copysign(min(abs(x),70),x)+d.x)*S,-(d.y-4)*S,v.co.z)
k.value=1
# ==================== 5. 揺れ物(慣性と減衰) ====================
# 先端を質点とみなし、親が連れて行こうとする位置へ ばね+減衰 で追わせる。等速では遅れず、加速すると逆へ、止まると前へ振れて収まる。下のボーンは上の揺れを受けるので、先へ行くほど遅れる
SWAY=dict(Comb=dict(par='Head',n=2,hz=4.6,z=.36,lim=(9,8),g=0),HoodStrap_L=dict(par='Head',n=3,hz=2.5,z=.42,lim=(12,7,6),g=.6),HoodStrap_R=dict(par='Head',n=3,hz=2.5,z=.42,lim=(12,7,6),g=.6),Apron=dict(par='Hips',n=4,hz=1.9,z=.46,lim=(13,7,6,5),g=.5))
def bones(c): b,e=(c[:-2],c[-2:]) if c[-2]=='_' else (c,''); return [f'{b}{i+1}{e}' for i in range(SWAY[c]['n'])]
acc=OB['Accessories']; sway_names={b for c in SWAY for b in bones(c)}; gi={g.index:g.name for g in acc.vertex_groups}; isw=np.array([sum(g.weight for g in v.groups if gi[g.group] in sway_names)>.02 for v in acc.data.vertices]); afc=[tuple(p.vertices) for p in acc.data.polygons if not isw[list(p.vertices)].any()]; bfc=[tuple(p.vertices) for p in OB['Body'].data.polygons]
# 襟や腰布の裏側(体のすぐ上で、体の方を向いた面)は衝突の相手にしない。相手にすると、少し沈んだ垂れが裏側へ引き込まれる
_b=BVHTree.FromPolygons([v.co.copy() for v in OB['Body'].data.vertices],bfc); _v=acc.data.vertices
def inner(q):
    a,b,c=[_v[i].co for i in q]; n=(b-a).cross(c-a).normalized(); m=(a+b+c)/3; h=_b.ray_cast(m+n*.1*S,n,45*S); return h[0] is not None or (_b.find_nearest(m)[0]-m).dot(_b.find_nearest(m)[1])>0
afc=[q for q in afc if not inner(q)]; print('衝突に使う装飾品の面',len(afc))
def collider():
    v=[];fc=[]
    for o,q in ((OB['Body'],bfc),(acc,afc)):
        e=o.evaluated_get(dg); m=e.to_mesh(); n=len(v); v+=[x.co.copy() for x in m.vertices][:len(o.data.vertices)]; fc+=[tuple(i+n for i in t) for t in q]; e.to_mesh_clear()
    return BVHTree.FromPolygons(v,fc)
for o in OB.values():
    for m in o.modifiers:
        if m.type=='SOLIDIFY': m.show_viewport=False
def sd(bv,p):
    l,n,_,d=bv.find_nearest(p,.12); return (99,None) if l is None else ((p-l).dot(n),n)
WID={'Apron':44,'HoodStrap_L':14,'HoodStrap_R':14}
arm.data.pose_position='REST'; bpy.context.view_layer.update(); rb=collider(); CLR={}
for c in WID:
    for b in bones(c):
        t=arm.data.bones[b].tail_local; CLR[b]=[min(14*S,sd(rb,t+Ve((w*WID[c]*S,0,0)))[0]) for w in (-1,0,1)]
arm.data.pose_position='POSE'; PM={}; CH={}; BV={}
for f in range(PRE,END+1): sc.frame_set(f); CH[f]=PB['UpperChest'].matrix.to_3x3()@RR['UpperChest'].inverted(); PM[f]={p:PB[p].matrix.copy() for p in ('Head','Hips')}; BV[f]=collider()
SUB=6; dt=1/30/SUB; hit=0; worst={}; amp={}; SQ={}
for c,k in SWAY.items():
    B=bones(c); w=2*math.pi*k['hz']; x=[None]*len(B); v=[Ve() for _ in B]; T0=[None]*len(B); par=k['par']
    for f in range(PRE,END+1):
        for u in range(SUB if f>PRE else 1):
            t=(u+1)/SUB if f>PRE else 1; m1=PM[f][par]; m0=PM[max(f-1,PRE)][par]; l0,q0,_=m0.decompose(); l1,q1,_=m1.decompose(); Q=q0.slerp(q1,t).to_matrix(); Lc=l0.lerp(l1,t); G=Q@RR[par].inverted(); PR=G.copy(); hd=Lc+G@(REST[B[0]].translation-REST[par].translation); out=[]
            for i,b in enumerate(B):
                P=G@RR[b]; L=arm.data.bones[b].length; r=P.col[1].copy(); r=(r*(1-k['g'])+Ve((0,0,-1))*k['g']).normalized() if k['g'] and (i==0 or c!='Apron') else r; T=hd+r*L
                if x[i] is None: x[i]=T.copy(); T0[i]=T.copy()
                vt=(T-T0[i])/dt if f>PRE else Ve(); a=(T-x[i])*w*w-(v[i]-vt)*2*k['z']*w; v[i]+=a*dt; x[i]+=v[i]*dt; T0[i]=T.copy()
                d=(x[i]-hd).normalized(); an=r.angle(d); lm=rad(k['lim'][i])
                if an>1e-5: d=Qu(r.cross(d).normalized(),lm*math.tanh(an/lm))@r
                if c in WID:                                             # 体と衣装の外へ押し出す
                    X=(PR@Ve((1,0,0)))*WID[c]*S; Fd=((PR if c=='Apron' else CH[f])@Ve((0,-1,0))+(PR@Ve((0,-1,0)))).normalized(); d0=d.copy()
                    for _ in range(12):
                        mx=0
                        for o_,cl in zip((-1,0,1),CLR[b]):
                            for at in (1.,.5):
                                s_,n_=sd(BV[f],hd+d*L*at+X*o_)
                                if n_ is not None and cl-s_>1e-4: mx=max(mx,(cl-s_)/at/max(n_.dot(Fd),.45))
                        if mx<=0: break
                        d=(d+Fd*min(mx,.03)/L).normalized(); hit+=1
                    an=d0.angle(d)
                    if an>1e-4: d=Qu(d0.cross(d).normalized(),min(an,rad((32,20,18,16)[i] if c=='Apron' else (42,28,20)[i])))@d0; x[i]=x[i].lerp(hd+d*L,.35)
                M=fromto(P.col[1],d)@P; out.append((b,setq(0,M,P))); G=M@RR[b].inverted(); hd=hd+d*L
        for b,q in out: SQ.setdefault(b,[]).append(q); amp.setdefault(b,[]).append(math.degrees(2*math.acos(min(1,abs(q.w)))))
for b,l in SQ.items():                                                   # 仕上げ: 衝突計算の拍子で1〜2コマだけ跳ねる所を中央値で除き、軽くならす
    for i in range(1,len(l)):
        if l[i-1].dot(l[i])<0: l[i].negate()
    q=np.array([list(a) for a in l]); z=np.pad(q,((2,2),(0,0)),'edge'); q=np.median([z[j:j+len(q)] for j in range(5)],axis=0); g=np.exp(-.5*(np.arange(-4,5)/1.2)**2); g/=g.sum(); z=np.pad(q,((4,4),(0,0)),'edge'); q=sum(z[j:j+len(q)]*g[j] for j in range(9))
    for i,a in enumerate(q): key(b,PRE+i,Qu(a/np.linalg.norm(a)))
print('揺れの最大角',{b:round(max(v)) for b,v in amp.items()},'押し出し',hit)
for c in act.fcurves:
    if any(f'"{b}"' in c.data_path for b in sway_names) or 'Leg_' in c.data_path or 'Foot_' in c.data_path or 'Toes_' in c.data_path:
        for k in c.keyframe_points: k.interpolation='LINEAR'
# ==================== 6. 画面(色は元のまま。陰影は付けない) ====================
def emit(n,c):
    m=bpy.data.materials.new(n); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); e=t.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value=(*c,1); t.links.new(e.outputs[0],t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); m.diffuse_color=(*c,1); return m
BLUE=(0,.003,.95); st=bpy.data.collections.new('Stage'); sc.collection.children.link(st); FLOOR=14*S
def add(n,V,F,m): me=bpy.data.meshes.new(n); me.from_pydata(V,[],F); me.materials.append(m); o=bpy.data.objects.new(n,me); st.objects.link(o); return o
add('Floor',[(-60,-20,0),(60,-20,0),(60,90,0),(-60,90,0)],[(0,1,2,3)],emit('FloorBlue',BLUE)).location.z=FLOOR-.004
sh=add('ContactShadow',[(math.cos(a),math.sin(a),0) for a in np.linspace(0,2*math.pi,49)[:-1]],[tuple(range(48))],emit('ShadowBlue',(0,.002,.5))); sh.location.z=FLOOR-.002
for f in range(1,END+1,3):
    P=[LOG[f,s][:2] for s in 'LR']; d=math.hypot(P[0][0]-P[1][0],P[0][1]-P[1][1])/2; sh.location=((P[0][0]+P[1][0])/2*S,((P[0][1]+P[1][1])/2-22)*S,FLOOR-.002); sh.scale=((d+125)*S,150*S,1); sh.rotation_euler=(0,0,0)
    a_=math.atan2(P[0][1]-P[1][1],P[0][0]-P[1][0]); sh.scale=((abs(math.cos(a_))*d+130)*S,(abs(math.sin(a_))*d+130)*S,1); sh.keyframe_insert('location',frame=f); sh.keyframe_insert('scale',frame=f)
w=bpy.data.worlds.new('BlueWorld'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(*BLUE,1)
# 縦長(1080x1920)。レンズは、腕を広げたポーズが左右に40pxほどの余白で収まる大きさ。横長に戻すなら 1920x1080・レンズ56・見る点の高さ.97
cd=bpy.data.cameras.new('Camera'); cam=bpy.data.objects.new('Camera',cd); st.objects.link(cam); sc.camera=cam; cd.sensor_fit='HORIZONTAL'; cd.lens=128; cd.sensor_width=36; cam.location=(0,-6.05,.42); cam.rotation_euler=(Ve((0,0,.922))-cam.location).to_track_quat('-Z','Y').to_euler(); cd.clip_end=200
# 輪郭線(ふだんはオフの既存の設定)をオンにする。目・まぶた・口の中には付けない
o=OB['Head']; me=o.data; p=list(range(len(me.vertices)))
def rt(i):
    while p[i]!=i: p[i]=p[p[i]]; i=p[i]
    return i
for e in me.edges: p[rt(e.vertices[0])]=rt(e.vertices[1])
G={};Mt={}
for i in range(len(p)): G.setdefault(rt(i),[]).append(i)
for q in me.polygons: Mt.setdefault(rt(q.vertices[0]),set()).add(me.materials[q.material_index].name)
q=o.vertex_groups.get('NoLine'); q and o.vertex_groups.remove(q); g=o.vertex_groups.new(name='NoLine')
for k,vv in G.items():
    if abs(sum(me.vertices[i].co.x for i in vv)/len(vv))/S>10 or Mt[k]<={'mouth','tongue'}: g.add(vv,1.,'REPLACE')
m=o.modifiers['Outline']; m.vertex_group='NoLine'; m.invert_vertex_group=True; m.thickness_vertex_group=0
for o in OB.values(): m=o.modifiers['Outline']; m.show_viewport=m.show_render=True
# ==================== 部位が重なる所の輪郭線 ====================
# 太らせた裏返しの殻(Outline)は、部位どうしが線の太さより近いと相手の体に埋もれて消える。そこで殻だけを、描く時にカメラへ向けて少し寄せる
# (寄せる量=頂点グループ LineFront x PUSH)。奥行きがそれ以上離れた奥の線は、今までどおり手前の体に隠れる。左右で量を変えるのは、触れ合う所で線が二重にならないようにするため
PUSH=7.                                                                                                                       # 造形の単位(1=約1.5mm)
FRONT=dict(FArm_L=1.,FArm_R=.4,UArm_L=1.,UArm_R=1.,Leg_L=1.,Leg_R=.5)
def front(o):
    G=[g.name for g in o.vertex_groups]; W=[]
    for v in o.data.vertices:
        a=0
        for g in v.groups:
            n=G[g.group]; e=n[-2:] if n[-2:] in ('_L','_R') else ''; b=n[:-2] if e else n
            k='FArm'+e if b in ('LowerArm','Hand') or b[:-1] in ('Index','Middle','Ring','Little','Thumb') else 'UArm'+e if b=='UpperArm' else 'Leg'+e if b in ('UpperLeg','LowerLeg','Foot','Toes') else ''
            a+=FRONT.get(k,0)*g.weight
        W.append(a)
    return W
# 装飾品は逆に、殻をカメラから少し遠ざける。布のたるみや縁のすぐ脇に出る細い線が表の面に隠れ、縁の線と二重にならない(外側の輪郭は、後ろに何もないのでそのまま残る)
BMAX=200.                                                            # 頂点グループ LineBack=1 のときに遠ざける量
BACK=dict(skirt=120.,ankle=25.,wrist=0.,belt=25.,collar=25.,beak=20.)                  # 腰布は前の側だけ(お尻の側は、殻が裾の線になっている)。襟は肩の側だけ(胸の側は、殻が下のふちの線になっている)
def pieces(o):
    """装飾品を、つながった部品ごとに分ける。戻り値: [(種類, 頂点番号の並び)]"""
    n=len(o.data.vertices); q=list(range(n)); G=[g.name for g in o.vertex_groups]; R={}; K=[]
    def root(i):
        while q[i]!=i: q[i]=q[q[i]]; i=q[i]
        return i
    for e in o.data.edges: q[root(e.vertices[0])]=root(e.vertices[1])
    for i in range(n): R.setdefault(root(i),[]).append(i)
    for v in R.values():
        s={G[g.group] for i in v for g in o.data.vertices[i].groups if g.weight>.3}
        K.append(('skirt' if any(x.startswith('UpperLeg') for x in s) else 'ankle' if any(x.startswith('LowerLeg') for x in s) else 'wrist' if any(x.startswith('LowerArm') for x in s) else 'collar' if 'UpperChest' in s else 'belt' if s=={'Hips'} else '',v))
    return K
PC=pieces(OB['Accessories']); print('部品',[(k,len(v)) for k,v in PC])
ng=bpy.data.node_groups.new('OutlineToCamera','GeometryNodeTree'); ng.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); ng.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
def nd(k,**a):
    q=ng.nodes.new(k)
    for x,y in a.items(): setattr(q,x,y)
    return q
gi,go,ci,ps,sb,nm,at_,mu,sl,sp,ms=nd('NodeGroupInput'),nd('NodeGroupOutput'),nd('GeometryNodeObjectInfo',transform_space='RELATIVE'),nd('GeometryNodeInputPosition'),nd('ShaderNodeVectorMath',operation='SUBTRACT'),nd('ShaderNodeVectorMath',operation='NORMALIZE'),nd('GeometryNodeInputNamedAttribute',data_type='FLOAT'),nd('ShaderNodeMath',operation='MULTIPLY'),nd('ShaderNodeVectorMath',operation='SCALE'),nd('GeometryNodeSetPosition'),nd('GeometryNodeMaterialSelection')
at2,mu2,sb2=nd('GeometryNodeInputNamedAttribute',data_type='FLOAT'),nd('ShaderNodeMath',operation='MULTIPLY'),nd('ShaderNodeMath',operation='SUBTRACT'); at2.inputs['Name'].default_value='LineBack'; mu2.inputs[1].default_value=BMAX*S
ci.inputs['Object'].default_value=cam; at_.inputs['Name'].default_value='LineFront'; ms.inputs['Material'].default_value=bpy.data.materials['Outline']; mu.inputs[1].default_value=PUSH*S
for a,b in ((ci.outputs['Location'],sb.inputs[0]),(ps.outputs[0],sb.inputs[1]),(sb.outputs[0],nm.inputs[0]),(nm.outputs[0],sl.inputs[0]),(at_.outputs['Attribute'],mu.inputs[0]),(mu.outputs[0],sb2.inputs[0]),(at2.outputs['Attribute'],mu2.inputs[0]),(mu2.outputs[0],sb2.inputs[1]),(sb2.outputs[0],sl.inputs['Scale']),(gi.outputs[0],sp.inputs['Geometry']),(ms.outputs[0],sp.inputs['Selection']),(sl.outputs[0],sp.inputs['Offset']),(sp.outputs[0],go.inputs[0])): ng.links.new(a,b)
for n in ('Body',):                                                                                                               # 装飾品は薄く、寄せると表へ突き抜けるので体だけ
    o=OB[n]; g=o.vertex_groups.new(name='LineFront')
    for i,w in enumerate(front(o)):
        if w>.01: g.add([i],min(w,1),'REPLACE')
    m=o.modifiers.new('OutlineToCamera','NODES'); m.node_group=ng
o=OB['Head']; g=o.vertex_groups.new(name='LineBack'); big=max(G.values(),key=len)
mz=lambda vv:sum(o.data.vertices[i].co.z for i in vv)/len(vv); bk=[vv for k,vv in G.items() if vv is not big and abs(sum(o.data.vertices[i].co.x for i in vv)/len(vv))/S<10 and not Mt[k]<={'mouth','tongue'}]
for vv in sorted(bk,key=mz)[1:]:                                      # 上のくちばし: 顔に描いた縁の線と並ばないように(下のくちばしの先には縁の線がないので、そのまま)
    g.add(vv,BACK['beak']/BMAX,'REPLACE')
m=o.modifiers.new('OutlineToCamera','NODES'); m.node_group=ng
o=OB['Accessories']; g=o.vertex_groups.new(name='LineBack')
for k,v in PC:
    for i in v if k else ():
        c=o.data.vertices[i].co; w=BACK[k]/BMAX*(min(max((abs(c.x)/S-55)/35,0),1) if k=='collar' and c.y<0 else min(max((-12-c.y/S)/40,0),1) if k=='skirt' else 1); g.add([i],w,'REPLACE')
m=o.modifiers.new('OutlineToCamera','NODES'); m.node_group=ng
# 腰布の中に入る太ももは、輪郭線を奥へ引っ込めて布の内側に隠す。裾の線と並んで二重になるのを防ぐ(背景との境の線はそのまま残る)
o=OB['Body']; g=o.vertex_groups.new(name='LineBack'); gf=o.vertex_groups['LineFront']; hem=min(OB['Accessories'].data.vertices[i].co.z for k,v in PC if k=='skirt' for i in v); TB,TL=120.,110.
for v_ in o.data.vertices:
    u=1-min(max((hem-v_.co.z)/S/TL,0),1)
    if u<=0 or v_.co.z>hem+190*S or not any(o.vertex_groups[q.group].name.startswith(('UpperLeg','Hips')) and q.weight>.2 for q in v_.groups): continue
    g.add([v_.index],u*TB/BMAX,'REPLACE'); fw=[q.weight for q in v_.groups if q.group==gf.index]
    if fw: gf.add([v_.index],fw[0]*(1-u),'REPLACE')
# 足環と腕輪に隠れる体には線を付けない(体の線が輪を突き抜けて、輪の縁の線と並ぶのを防ぐ)
o=OB['Body']; q=o.vertex_groups.get('NoLine'); q and o.vertex_groups.remove(q); g=o.vertex_groups.new(name='NoLine'); bv=o.data.vertices; av=OB['Accessories'].data.vertices; hid=0
for k,v in PC:
    if k not in ('ankle','wrist'): continue
    c=sum((av[i].co for i in v),Ve())/len(v); q=np.array([list(av[i].co-c) for i in v]); _,_,ax=np.linalg.svd(q,full_matrices=False)
    ax=Ve(ax[0]) if k=='ankle' else Ve((.5 if c.x>0 else -.5,-.33,-1)).normalized(); s=[(av[i].co-c).dot(ax) for i in v]; lo,hi=min(s)+5*S,max(s)-5*S; rr=max(((av[i].co-c)-ax*(av[i].co-c).dot(ax)).length for i in v)
    for w_ in bv:
        d=w_.co-c; h=d.dot(ax)
        if lo<h<hi and (d-ax*h).length<rr: g.add([w_.index],1.,'REPLACE'); hid+=1
m=o.modifiers['Outline']; m.vertex_group='NoLine'; m.invert_vertex_group=True; m.thickness_vertex_group=0; print('線を付けない体の頂点',hid)
r=sc.render; r.resolution_x,r.resolution_y,r.resolution_percentage=1080,1920,100; sc.eevee.taa_render_samples=32; r.use_motion_blur=False; sc.eevee.use_motion_blur=False if hasattr(sc.eevee,'use_motion_blur') else None
r.image_settings.file_format='PNG'; r.filepath='//debut_frames/'; sc.view_settings.view_transform='Standard'
for f,n in ((1,'入場'),(46,'フロントダブルバイセップス'),(105,'サイドチェスト'),(163,'ターン'),(188,'バックダブルバイセップス'),(222,'正面へ'),(247,'モストマスキュラー'),(264,'コケコッコー'),(290,'決め')): sc.timeline_markers.new(n,frame=f)
sc.frame_set(1); bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT)
print('DEBUT OK','キー数',sum(len(c.keyframe_points) for c in act.fcurves))
