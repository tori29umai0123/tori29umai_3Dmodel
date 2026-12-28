"""軽量版にボーンとウェイトを入れる。81_lite_blender.py で書き出した .blend を開いて足し、.blend/.fbx/.glb を書き直す(何度実行してもよい)。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/84_rig.py [-- 出力(拡張子なし)]
座標は造形と同じ x右 y下 z手前(身長約1200)。_L=キャラクターの左=+x。左だけ書き、右は鏡写し"""
import bpy, numpy as np, sys, os
from mathutils import Vector
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=1.8/1210; A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R+'/output_game/muscle_chicken_lite'
OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}; sc=bpy.context.scene
FW,UP=(0,-1,0),(0,0,1); INW=(-1,0,0)                                # ボーンのZ軸を向ける先(X軸まわりが曲げ伸ばしになる)
# (名前, 親, 根元, 先, Z軸の向き)。先がNoneなら次の行の根元
BONES=[('Root',None,(0,1246,0),(0,1246,-90),UP),
 ('Hips','Root',(0,690,-4),(0,600,-4),FW),('Spine','Hips',(0,600,-4),(0,530,-10),FW),('Chest','Spine',(0,530,-10),(0,440,-20),FW),('UpperChest','Chest',(0,440,-20),(0,332,-26),FW),
 ('Neck','UpperChest',(0,332,-26),(0,262,-10),FW),('Head','Neck',(0,262,-10),(0,114,-4),FW),
 ('Shoulder_L','UpperChest',(28,362,-28),(166,386,-34),FW),('UpperArm_L','Shoulder_L',(166,386,-34),(230,518,-24),FW),('LowerArm_L','UpperArm_L',(230,518,-24),(321,655,32),FW),('Hand_L','LowerArm_L',(321,655,32),(368,728,62),INW),
 ('Thumb1_L','Hand_L',(322,684,50),(303,720,86),INW),('Thumb2_L','Thumb1_L',(303,720,86),(303,768,106),INW),
 ('UpperLeg_L','Hips',(72,742,-4),(88,896,0),FW),('LowerLeg_L','UpperLeg_L',(88,896,0),(100,1146,-22),FW),('Foot_L','LowerLeg_L',(100,1146,-22),(108,1196,42),UP),('Toes_L','Foot_L',(108,1196,42),(109,1212,104),UP)]
for n,a,b,c in (('Index',(368,726,96),(388,768,109),(387,820,115)),('Middle',(377,731,71),(395,776,83),(391,832,89)),('Ring',(374,731,46),(391,775,56),(388,829,63)),('Little',(361,724,23),(377,762,31),(376,811,38))):
    BONES+=[(n+'1_L','Hand_L',a,b,INW),(n+'2_L',n+'1_L',b,c,INW)]
# 揺れ物。根元のボーンから順につながる
CHAIN=dict(Comb=('Head',[(0,122,-8),(0,86,-9),(0,46,-14)]),
           HoodStrap_L=('Head',[(75,278,22),(75,320,58),(75,360,76),(75,402,93)]),
           Apron=('Hips',[(0,640,94),(0,697,94),(0,754,93),(0,811,92),(0,868,90)]))
SWAY=[]
for k,(par,P) in CHAIN.items():
    b,s=(k[:-2],'_L') if k.endswith('_L') else (k,'')
    for i in range(len(P)-1): n=f'{b}{i+1}{s}'; BONES.append((n,par,P[i],P[i+1],FW)); par=n; SWAY.append(n)
flip=lambda n:n[:-2]+'_R' if n.endswith('_L') else (n[:-2]+'_L' if n.endswith('_R') else n)
mx=lambda v:(-v[0],)+tuple(v[1:])
BONES+=[(flip(n),flip(p),mx(a),mx(b),mx(z)) for n,p,a,b,z in BONES if n.endswith('_L')]; SWAY+=[flip(n) for n in SWAY if n.endswith('_L')]
NAMES=[b[0] for b in BONES]; IX={n:i for i,n in enumerate(NAMES)}
co=lambda p:Vector((p[0]*S,-p[2]*S,(1246-p[1])*S))
# ---------- 前に入れたリグを外す ----------
for o in OB.values():
    o.parent=None; o.vertex_groups.clear()
    for m in [m for m in o.modifiers if m.type=='ARMATURE']: o.modifiers.remove(m)
for o in [o for o in bpy.data.objects if o.type=='ARMATURE']: d=o.data; bpy.data.objects.remove(o); bpy.data.armatures.remove(d)
# ---------- 筋肉を収縮させるシェイプキー ----------
# 解剖図の筋肉(頭ごと)で体の表面を塗り分け、筋肉ごとに繊維の向きへ縮ませる。腹(中央)が太り、両端は腹へ寄り、隣の筋肉との境目は溝として残る
# キー名: [(筋肉, 起始, 腹, 停止, 幅, 太る量, 縮む割合)]。左(+x)だけ書き、右は鏡写し。点は近くの表面へ自動で吸い付く
MUSCLE=dict(
 Biceps=[('二頭筋長頭',(188,396,18),(208,446,26),(238,516,30),36,34,.13),('二頭筋短頭',(160,400,30),(182,446,36),(220,516,34),36,34,.13),('上腕筋',(238,452,-14),(254,490,-6),(256,528,8),20,12,.08)],
 Triceps=[('三頭筋外側頭',(214,400,-80),(248,446,-72),(246,512,-52),32,24,.11),('三頭筋長頭',(164,406,-96),(196,452,-104),(226,512,-66),32,24,.11),('三頭筋内側頭',(160,440,-50),(180,480,-50),(212,522,-40),24,12,.08)],
 Forearms=[('腕橈骨筋',(250,508,16),(268,544,26),(292,600,24),24,12,.09),('手首の屈筋',(222,528,6),(236,560,12),(276,606,6),26,12,.09),('手首の伸筋',(256,514,-36),(280,556,-36),(300,602,-16),28,12,.09)],
 Delts=[('三角筋前部',(128,352,24),(172,386,20),(214,440,2),30,13,.10),('三角筋中部',(162,336,-36),(222,384,-36),(236,440,-34),32,15,.10),('三角筋後部',(132,352,-94),(194,386,-88),(228,434,-62),30,13,.10)],
 Pecs=[('大胸筋鎖骨部',(18,396,70),(84,404,72),(160,404,28),30,14,.09),('大胸筋胸肋部',(6,436,84),(78,442,88),(160,414,28),32,19,.09),('大胸筋腹部',(14,474,80),(78,474,84),(156,426,24),26,15,.09)],
 Traps=[('僧帽筋中部',(6,408,-100),(56,404,-104),(118,372,-84),32,11,.08),('僧帽筋下部',(6,520,-84),(34,456,-98),(92,404,-104),28,11,.08)],
 Lats=[('広背筋上部',(34,520,-84),(92,474,-92),(150,430,-64),32,17,.09),('広背筋下部',(32,588,-66),(88,516,-70),(152,440,-52),34,19,.09),('大円筋・棘下筋',(66,436,-108),(112,428,-104),(164,404,-88),26,13,.08),('脊柱起立筋',(14,596,-68),(17,560,-74),(15,500,-86),18,9,.05)],
 Abs=[('腹直筋上段',(24,506,72),(24,530,74),(24,553,72),23,8,.07),('腹直筋下段',(24,556,72),(24,578,72),(24,600,68),23,8,.07)],
 Obliques=[('前鋸筋上',(56,522,62),(74,512,54),(100,492,20),14,7,.07),('前鋸筋下',(54,546,60),(70,537,52),(94,520,18),14,7,.07),('外腹斜筋',(54,592,58),(72,568,42),(90,544,0),22,8,.07)],
 Quads=[('大腿直筋',(88,730,46),(90,806,54),(88,886,42),30,15,.07),('外側広筋',(126,730,0),(136,812,8),(112,884,28),32,17,.07),('内側広筋',(48,770,30),(54,846,36),(72,888,38),28,17,.07)],
 Hamstrings=[('大腿二頭筋',(108,740,-60),(116,812,-58),(116,888,-44),32,14,.07),('半腱様筋',(58,740,-60),(58,812,-58),(64,888,-44),32,14,.07)],
 Calves=[('腓腹筋内側頭',(74,894,-42),(62,936,-62),(88,1012,-40),32,20,.10),('腓腹筋外側頭',(108,894,-42),(126,932,-54),(104,1012,-40),32,20,.10),('前脛骨筋',(104,896,18),(114,940,22),(98,1012,10),28,9,.06)])
# 膨らむ高さ(いちばん高い所)と、なだらかさ(大きいほど筋肉全体が風船のように丸く膨らむ)。全体の強さは PUMP
PUMP=1.
CUT=(.12,.55,.45)   # 筋肉の硬さ: 別の筋肉との溝(0で深い), 同じ筋肉の頭どうしの溝, なだらかさに掛ける倍率(小さいほど区切りが立つ)
COMIC=dict(Biceps=(52,7),Triceps=(26,9),Forearms=(20,5),Delts=(32,9),Pecs=(34,9),Traps=(18,7),Lats=(34,10),Abs=(12,3),Obliques=(12,4),Quads=(34,9),Hamstrings=(28,9),Calves=(34,9))
TRI=(105,165,50,140)   # 三頭筋の山: 脇側の裾が始まるx, 高さが出そろうx, ひじ側で下がり始める所と終わる所(腕に沿った位置)
PEAK=(56,78,0,72,95)   # 力こぶの山: 腕に沿った中心, その半径, 横の中心, 横の半径, 高さ
o=OB['Body']
if o.data.shape_keys: o.shape_key_clear()
me=o.data; X=np.array([v.co for v in me.vertices])/S; X=np.c_[X[:,0],1246-X[:,2],-X[:,1]]; E_=np.array([e.vertices for e in me.edges]); F_=np.array([p.vertices for p in me.polygons]); ax_=np.abs(X[:,0]); deg=np.bincount(E_.ravel(),minlength=len(X))[:,None]
def spread(q,n):
    for _ in range(n): a=np.zeros_like(q); np.add.at(a,E_[:,0],q[E_[:,1]]); np.add.at(a,E_[:,1],q[E_[:,0]]); q=.5*q+.5*a/deg
    return q
s_=lambda x,a,b:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
fn=np.array([p.normal for p in me.polygons])*np.array([p.area for p in me.polygons])[:,None]; fn=np.c_[fn[:,0],-fn[:,2],-fn[:,1]]; Nn=np.zeros_like(X)
for k in range(3): np.add.at(Nn,F_[:,k],fn)
Nn/=np.maximum(np.linalg.norm(Nn,axis=1),1e-12)[:,None]; Ns=spread(Nn,3); Ns/=np.maximum(np.linalg.norm(Ns,axis=1),1e-9)[:,None]
# 襟・ベルト・腰布・腕輪・足環に触れる所は動かさない
free=np.where(ax_<150,s_(X[:,1],398,424)*np.where(X[:,1]<700,1-s_(X[:,1],578,598),s_(X[:,1],798,826)*(1-s_(X[:,1],986,1014))),(1-s_(X[:,1]-.33*X[:,2]+.5*(ax_-265),548,580))*np.maximum(s_(ax_,150,174),s_(X[:,1],398,424)))
free*=np.where((X[:,2]<-40)&(ax_<175)&(X[:,1]<700),s_(X[:,1]+.35*np.maximum(ax_-90,0),425,455),1)   # 背中側は襟が低い所まで来る
# 1. 右半身は鏡写しにして左で計算: 各点から、それぞれの筋肉の通り道(起始→腹→停止)までの距離と、通り道の上の位置
M_=np.c_[ax_,X[:,1:]]; sg_=np.where(X[:,0]<0,-1.,1.); MN=np.c_[Ns[:,0]*sg_,Ns[:,1:]]; HEAD=[(k,)+h for k,l in MUSCLE.items() for h in l]
dn=[];tt=[];tan=[]
for k,nm,A_,C_,B_,wd,fat,sh in HEAD:
    P=np.array([M_[np.argmin(((M_-np.array(q))**2).sum(1)+1e9*(X[:,0]<-.5))]*.5+np.array(q)*.5 for q in (A_,C_,B_)]); u=np.linspace(0,1,41)[:,None]
    c=P[1]*2-.5*(P[0]+P[2]); Q=(1-u)**2*P[0]+2*u*(1-u)*c+u*u*P[2]                              # 腹を通るなめらかな曲線
    nq=np.array([MN[np.argmin(((M_-q)**2).sum(1))] for q in Q]); r=M_[:,None]-Q[None]; d=np.linalg.norm(r,axis=2); d=d+wd*1.2*np.clip(.45-np.einsum('ik,jk->ij',MN,nq),0,1)      # 裏側の面は遠いものとして扱う
    j=d.argmin(1); g=np.gradient(Q,axis=0); g/=np.linalg.norm(g,axis=1)[:,None]; dn.append(d.min(1)/wd); tt.append(u[j,0]+0*j); tan.append(g[j]*np.linalg.norm(np.diff(Q,axis=0),axis=1).sum())
dn=np.array(dn); tt=np.array(tt); own=dn.argmin(0); grp=np.array([list(MUSCLE).index(h[0]) for h in HEAD]); I_=np.arange(len(X)); best=dn[own,I_]
gap=np.array([np.where((np.arange(len(HEAD))[:,None]!=own)&((grp[:,None]==grp[own])==same),dn,9).min(0)-best for same in (True,False)])
ridge=(CUT[1]+(1-CUT[1])*s_(gap[0],0,.5))*(CUT[0]+(1-CUT[0])*s_(gap[1],0,.45))*(1-s_(best,1.15,1.75))               # 同じ筋肉の頭どうしは浅い溝、別の筋肉との境目は深い溝
o.shape_key_add(name='Basis',from_mix=False)
for gi,n in enumerate(MUSCLE):
    D_=np.zeros_like(X)
    for h,(k,nm,A_,C_,B_,wd,fat,sh) in enumerate(HEAD):
        if grp[h]!=gi: continue
        q=own==h; e=tt[h]; belly=np.sin(np.pi*np.clip(e,0,1))**.7
        # 太る: 面の外へ。縮む: 繊維に沿って腹へ
        D_+=np.where(q[:,None],(MN*(2*fat*belly*ridge)[:,None]-tan[h]*(sh*np.sin((e-.5)*np.pi)*np.sin(np.pi*np.clip(e*.9+.05,0,1))*(1-s_(best,1.,1.6)))[:,None]),0)
    if n=='Biceps':
        # 力こぶは長頭と短頭をまとめた1つの丸い山にする。脇のウェイトが切り替わる所では膨らむ向きを上へ回し、腕を上げたときに山がなめらかにつながるようにする
        a_=np.array([186.,398]); u_=np.array([56.,122]); L_=np.linalg.norm(u_); u_/=L_; q=M_[:,:2]-a_; al=q@u_; ac=q@np.array([u_[1],-u_[0]]); rr=np.minimum(np.hypot((al-PEAK[0])/PEAK[1],(ac-PEAK[2])/PEAK[3]),1)
        w_=s_(ax_,np.interp(X[:,1],[395,440,480,515,560],[148,168,184,184,162])-24,np.interp(X[:,1],[395,440,480,515,560],[148,168,184,184,162])+24); th=(1-w_)*np.radians(75)
        dv=np.c_[.15+0*th,-np.sin(th),np.cos(th)]; dv/=np.linalg.norm(dv,axis=1)[:,None]; h_=PEAK[4]*np.sqrt(np.maximum(1-rr**2,0))*s_(MN[:,2],-.5,.2)*(.82+.18*s_(gap[0],0,.6)); D_=dv*h_[:,None]*(X[:,1]<575)[:,None]
    if n=='Triceps':
        # 三頭筋も1つの長い山にする。脇からひじまで裾を長く引き、腕を上げたとき脇の手前で急に垂れ下がらないようにする。脇のそばでは膨らむ向きを下へ回す
        a_=np.array([186.,398]); u_=np.array([56.,122]); u_/=np.linalg.norm(u_); al=(M_[:,:2]-a_)@u_; w_=s_(ax_,TRI[0],TRI[1])
        dv=MN*w_[:,None]+np.array([.1,1.,-.4])*(1-w_)[:,None]; dv/=np.maximum(np.linalg.norm(dv,axis=1),1e-9)[:,None]
        h_=w_*(1+1.6*(1-s_(ax_,165,215)))*(1-s_(al,TRI[2],TRI[3]))*s_(al,0,46)*s_(-MN[:,2]-.5*MN[:,0]*(1-w_),-.8,.2)*(.85+.15*s_(gap[0],0,.6)); D_=dv*h_[:,None]*(X[:,1]<575)[:,None]
    D_[:,0]*=sg_; D_[ax_<.5,0]=0; D_=spread(D_,max(2,round(COMIC[n][1]*(1 if n=='Biceps' else CUT[2]))))*free[:,None]; D_*=COMIC[n][0]*PUMP/np.linalg.norm(D_,axis=1).max(); D_[ax_<.5,0]=0
    # 折れ目を取る: 面の向きが大きく変わる所だけ、まわりの動きとそろえる
    fN=lambda P:(lambda c:c/np.maximum(np.linalg.norm(c,axis=1),1e-9)[:,None])(np.cross(P[F_[:,1]]-P[F_[:,0]],P[F_[:,2]]-P[F_[:,0]]))
    for _ in range(40):
        bad=(fN(X)*fN(X+D_)).sum(1)<.4
        if not bad.any(): break
        v_=np.zeros(len(X),bool); v_[F_[bad].ravel()]=True; D_=np.where(v_[:,None],spread(D_,1),D_); D_[ax_<.5,0]=0
    print('  折れの残り',n,int(bad.sum()))
    for s in ('_L','_R') if n!='Abs' else ('',):
        # 体の中央では左右の動きをなめらかに受け渡す
        w=1 if not s else s_(X[:,0]*(1 if s=='_L' else -1),-3,3); V_=D_*np.reshape(w,(-1,1)); V_[np.linalg.norm(V_,axis=1)<.15]=0; W=X+V_
        k=o.shape_key_add(name='Flex_'+n+s,from_mix=False); k.data.foreach_set('co',(np.c_[W[:,0],-W[:,2],1246-W[:,1]]*S).astype('f').ravel()); k.value=0
        if s!='_R': print('収縮',k.name,'動く点',int((V_!=0).any(1).sum()),'最大',round(float(np.linalg.norm(V_,axis=1).max()),1))
if os.environ.get('MUSCLE_MAP'): np.savez(os.environ['MUSCLE_MAP'],own=np.where(best<1.75,own,-1),names=[h[1] for h in HEAD],grp=grp)   # 塗り分けの確認用
# ---------- 骨組み ----------
ad=bpy.data.armatures.new('Armature'); arm=bpy.data.objects.new('Armature',ad); sc.collection.objects.link(arm)
def select(*obs):
    for o in bpy.data.objects: o.select_set(o in obs)
    bpy.context.view_layer.objects.active=obs[-1]
select(arm); bpy.ops.object.mode_set(mode='EDIT'); eb=ad.edit_bones
for n,p,a,b,z in BONES:
    e=eb.new(n); e.head,e.tail=co(a),co(b); e.align_roll(Vector(z)); e.use_deform=n not in SWAY and n!='Root'
    if p: e.parent=eb[p]; e.use_connect=(e.head-e.parent.tail).length<1e-6
bpy.ops.object.mode_set(mode='OBJECT')
# ---------- ウェイト ----------
V={n:np.array([v.co for v in o.data.vertices])/S for n,o in OB.items()}; V={n:np.c_[v[:,0],1246-v[:,2],-v[:,1]] for n,v in V.items()}   # 造形の座標へ戻す
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def new(n): return np.zeros((len(V[n]),len(NAMES)))
def chain(W,k,mask,t,joints,soft):
    """tが増える向きに並んだボーンへ、つなぎ目をなめらかに混ぜて割り振る。最初のつなぎ目より手前は親に残す"""
    s=[ss(t,j-soft,j+soft) for j in joints]; b,e=(k[:-2],k[-2:]) if k[-2:] in ('_L','_R') else (k,'')
    s=[mask*s[0]]+[mask*x for x in s[1:]]+[0*t]
    for i in range(len(joints)): W[:,IX[f'{b}{i+1}{e}']]+=np.maximum(s[i]-s[i+1],0)
    return s[0]
def shift(W,src,dst,k):
    for s in src: m=W[:,IX[s]]*k; W[:,IX[s]]-=m; W[:,IX[dst]]+=m
# 身体: Blenderの自動ウェイトを下地にして、装飾品に隠れる所を合わせる
select(OB['Body'],arm); bpy.ops.object.parent_set(type='ARMATURE_AUTO'); o=OB['Body']; WB=new('Body'); gi={g.index:g.name for g in o.vertex_groups}
for v in o.data.vertices:
    for g in v.groups: WB[v.index,IX[gi[g.group]]]=g.weight
print('自動ウェイトの付かなかった頂点',int((WB.sum(1)<.01).sum()))
o.parent=None; o.vertex_groups.clear(); [o.modifiers.remove(m) for m in list(o.modifiers) if m.type=='ARMATURE']
x,y,_=V['Body'].T
# 脇: 基本姿勢では腕と胴がひじの高さまでつながっているので、境目を腕側に置いて脇腹を胴に残し、広い幅でなめらかに切り替える(腕を上げたとき、腰からひじへ膜のように張らない)
fr_=ss(y,395,430)*(1-ss(y,585,600))
for s,sg in ('_L',1),('_R',-1):
    a=[IX[n+s] for n in ('UpperArm','LowerArm')]; b=[IX[n] for n in ('Hips','Spine','Chest','UpperChest','Shoulder'+s)]; b_=np.interp(y,[395,440,480,515,560],[148,168,184,184,162]); k=fr_*(sg*x>40)*(sg*x<215)
    al=WB[:,a+b].sum(1); to=WB[:,a].sum(1)*(1-k)+ss(sg*x,b_-24,b_+24)*al*k; T_=WB[:,b].copy(); q=T_.sum(1)<.05; T_[q]=0; T_[q,2]=1; A_=WB[:,a].copy(); q=A_.sum(1)<.02; A_[q]=0; A_[q,0]=1
    WB[:,a]=A_/A_.sum(1,keepdims=True)*to[:,None]; WB[:,b]=T_/T_.sum(1,keepdims=True)*(al-to)[:,None]
m_=(ss(y,385,410)*(1-ss(y,585,600))*(np.abs(x)>70)*(np.abs(x)<215))[:,None]*.5
for _ in range(5): WB=WB*(1-m_)+(2*spread(WB,1)-WB)*m_
# 黒い線は幅の両側を同じ割り振りにして、腕を上げても太さが変わらないようにする
ik=np.zeros(len(x),bool); q=[i for i,m in enumerate(o.data.materials) if m.name=='ink']; ik[[v for p in o.data.polygons if p.material_index in q for v in p.vertices]]=True
i_=np.where(ik&(y>385)&(y<600)&(np.abs(x)>95)&(np.abs(x)<290))[0]; d_=((V['Body'][i_][:,None]-V['Body'][i_][None])**2).sum(2); g_=np.exp(-d_/(2*9**2))*(d_<24**2); WB[i_]=g_@WB[i_]/g_.sum(1,keepdims=True)
shift(WB,('Spine','Chest'),'Hips',ss(y,580,612))                                   # ベルトの中は腰と一緒に動かす
for s in '_L','_R': shift(WB,('Foot'+s,'Toes'+s),'LowerLeg'+s,1-ss(y,1128,1150))                     # 足環の中はすねと一緒に動かす
# 頭: 顔はすべてHead(表情はシェイプキー)。首の下だけNeck、とさかは揺れ物
WH=new('Head'); x,y,zz=V['Head'].T; nk=ss(y,262,322)*(1-ss(zz,30,50)); WH[:,IX['Neck']]=nk; c=chain(WH,'Comb',(np.abs(x)<24)*1.,-y,[-108,-84],15); WH[:,IX['Head']]=1-nk-c
# 装飾品: 部品ごとに決める
z=np.load(R+'/work/lite.npz'); P=np.zeros(len(V['Accessories']),int); assert len(P)==len(z['Accessories_V']) and np.abs(z['Accessories_V']-V['Accessories']).max()<.01,'work/lite.npz と .blend が合わない'
P[z['Accessories_F']]=z['Accessories_PT'][:,None]; part=lambda n:P==[str(q) for q in z['Accessories_parts']].index(n)
WA=new('Accessories'); x,y,zz=V['Accessories'].T; T=new('Accessories')
for s,sg in ('_L',1),('_R',-1):
    m=part('hood')*(sg*x>45)*(sg*x<97)*(y>262)*ss(zz,18,32); chain(T,'HoodStrap'+s,m,y,[282,322,360],16)
k=part('hood'); WA[k]=T[k]; WA[k,IX['Head']]=1-T[k].sum(1)
k=part('collar'); h=np.interp(zz,[-70,-20],[.85,.45])*ss(np.abs(x),np.interp(zz,[-70,-20],[60,85]),np.interp(zz,[-70,-20],[125,150])); WA[k,IX['UpperChest']]=1-h[k]
for s,sg in ('_L',1),('_R',-1): q=k&(sg*x>0); WA[q,IX['Shoulder'+s]]=h[q]
k=part('belt'); WA[k,IX['Hips']]=1
B=V['Body']; D_=np.sqrt(((V['Accessories'][:,None]-B[None])**2).sum(2)); j_=np.argsort(D_,1)[:,:12]; d_=np.take_along_axis(D_,j_,1); w_=1/(d_+5); near=((WB[:,IX['UpperLeg_L']]+WB[:,IX['UpperLeg_R']])[j_]*w_).sum(1)/w_.sum(1)      # すぐ下の太ももの動きに合わせる
k=part('skirt'); h=np.maximum(.8*ss(y,655,800),np.minimum(near*1.08,.97)*ss(y,640,690)); l=ss(x,-60,60); WA[k,IX['Hips']]=1-h[k]; WA[k,IX['UpperLeg_L']]=(h*l)[k]; WA[k,IX['UpperLeg_R']]=(h*(1-l))[k]      # 腰布は太ももに付いて広がる
T=new('Accessories'); r=chain(T,'Apron',part('apron')*1.,y,[655,697,754,811],22); k=part('apron'); WA[k]=T[k]; WA[k,IX['Hips']]=1-r[k]
for s in '_L','_R': WA[part('wristband'+s),IX['LowerArm'+s]]=1; WA[part('ankleband'+s),IX['LowerLeg'+s]]=1
MIR=[IX[flip(n)] for n in NAMES]
def finish(n,W):
    """左右をそろえ、1頂点4本までにして合計を1にする"""
    v=V[n]; q={tuple(p):i for i,p in enumerate(np.round(v,1)+0.)}; j=np.array([q.get(tuple(np.round(p*(-1,1,1),1)+0.),-1) for p in v])
    for i in np.where(j<0)[0]: j[i]=np.argmin(((v-v[i]*(-1,1,1))**2).sum(1))
    W=(W+W[j][:,MIR])/2; q=np.sort(W,1); W[W<np.where(q[:,-5]>q[:,-4]-1e-9,q[:,-4]+1e-9,q[:,-4])[:,None]]=0; W[W<.01*W.sum(1,keepdims=True)]=0; W/=W.sum(1,keepdims=True); o=OB[n]
    for i,b in enumerate(NAMES):
        k=np.where(W[:,i]>0)[0]
        if len(k):
            g=o.vertex_groups.new(name=b)
            for a in k: g.add([int(a)],float(W[a,i]),'REPLACE')
    o.parent=arm; m=o.modifiers.new('Armature','ARMATURE'); m.object=arm; o.modifiers.move(len(o.modifiers)-1,0)                # 輪郭線より先に効かせる
    print('ウェイト',n,len(o.vertex_groups),'本  1頂点あたり最大',int((W>0).sum(1).max()),' 左右の差',round(float(np.abs(W-W[j][:,MIR]).max()),4))
for n,W in (('Head',WH),('Body',WB),('Accessories',WA)): finish(n,W)
for n in SWAY: ad.bones[n].use_deform=True
cs,cb=ad.collections.new('Sway'),ad.collections.new('Body')
for b in ad.bones: (cs if b.name in SWAY else cb).assign(b); b.color.palette='THEME04' if b.name in SWAY else 'DEFAULT'
for b in arm.pose.bones: b.rotation_mode='QUATERNION' if b.name in SWAY else 'XYZ'
arm.show_in_front=True; ad.display_type='OCTAHEDRAL'; print('ボーン',len(NAMES),'揺れ物',len(SWAY),sorted(SWAY))
# ---------- 保存・書き出し ----------
select(arm); bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT+'.blend')
for o in OB.values():
    for m in [m for m in o.modifiers if m.type=='SOLIDIFY']: o.modifiers.remove(m)
    if o.data.materials[-1].name=='Outline': o.data.materials.pop(index=len(o.data.materials)-1)
for k,o in OB.items(): o.name=o.data.name=k+'_Mesh'                  # 書き出す物だけ名前を変える。部品と骨が同じ名前(Head)だと、Unityで人型として認識されない
select(*OB.values(),arm)
bpy.ops.export_scene.gltf(filepath=OUT+'.glb',use_selection=True,export_morph=True,export_morph_normal=False,export_animations=False,export_skins=True,export_def_bones=False)
for m in {m for o in OB.values() for m in o.data.materials}:         # FBXには発光ではなく普通の色として渡す
    n=m.node_tree.nodes; l=m.node_tree.links; c=tuple(m.diffuse_color); n.clear(); b=n.new('ShaderNodeBsdfPrincipled'); b.inputs[0].default_value=c; b.inputs['Roughness'].default_value=1; l.new(b.outputs[0],n.new('ShaderNodeOutputMaterial').inputs[0])
bpy.ops.export_scene.fbx(filepath=OUT+'.fbx',use_selection=True,object_types={'ARMATURE','MESH'},mesh_smooth_type='OFF',add_leaf_bones=False,bake_anim=False,apply_scale_options='FBX_SCALE_UNITS'); print('RIG OK')
