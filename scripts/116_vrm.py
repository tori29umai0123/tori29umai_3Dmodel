"""配信・ゲーム用モデルから VRM 0.x を作る: blender -b output_game/muscle_chicken_lite.blend -P scripts/116_vrm.py [-- 出力.vrm]
元はAポーズなので、腕を水平にしたTポーズへ直す。腕を下ろすと元のモデルと同じ形に戻るように、ウェイトの混ざり方を逆算してある。
輪郭線はMToonのアウトライン、揺れ物は VRM の SpringBone、表情と筋肉は BlendShapeClip にする"""
import bpy,numpy as np,json,struct,sys,os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=os.path.abspath(A[0]) if A else R+'/output_game/muscle_chicken_lite.vrm'
# ---- 配布の条件(CC0)。変えるときは書き換えて作り直し、README の利用条件とそろえる ----
META=dict(title='筋肉ニワトリ',version='1.0',author='tori29umai',contactInformation='X: @tori29umai',reference='https://x.com/tori29umai',
 allowedUserName='Everyone',              # 使ってよい人: OnlyAuthor / ExplicitlyLicensedPerson / Everyone
 violentUssageName='Allow',               # 暴力表現での使用: Disallow / Allow
 sexualUssageName='Allow',                # 性的表現での使用: Disallow / Allow
 commercialUssageName='Allow',            # 商用利用: Disallow / Allow
 otherPermissionUrl='',licenseName='CC0',otherLicenseUrl='')      # 再配布: Redistribution_Prohibited / CC0 / CC_BY / … / Other
LINE=.6                                                                                 # 輪郭線の太さ(cm)
arm=next(o for o in bpy.data.objects if o.type=='ARMATURE'); BN=[b.name for b in arm.data.bones]; IX={n:i for i,n in enumerate(BN)}; B=arm.data.bones
H=np.array([b.head_local for b in B]); T=np.array([b.tail_local for b in B]); PA=[IX[b.parent.name] if b.parent else -1 for b in B]
def rot(a,b):
    """向きaを向きbへ、最短で回す行列"""
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=a@b; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+c)
# ---- Tポーズ: 上腕・前腕・手・指を真横へ。親指は手に付いたまま(斜め前を向く) ----
RG=[None]*len(BN); NH=np.zeros_like(H)
for i,n in enumerate(BN):
    p=PA[i]; r=np.eye(3) if p<0 else RG[p]; NH[i]=H[i] if p<0 else RG[p]@(H[i]-H[p])+NH[p]
    k=n[:-2]
    if k in ('UpperArm','LowerArm','Hand','Index1','Index2','Middle1','Middle2','Ring1','Ring2','Little1','Little2'):
        X=np.array([1. if n.endswith('_L') else -1.,0,0]); r=rot(r@(T[i]-H[i]),X)@r
        if k=='Hand':                                                                      # 人差し指と小指を同じ高さにして、手のひらを真下へ向ける
            q=r@(H[IX['Index1'+n[-2:]]]-H[IX['Little1'+n[-2:]]]); q[0]=0; r=rot(q,np.array([0,-1.,0]))@r
    RG[i]=r
RG=np.array(RG); TR=NH-np.einsum('nij,nj->ni',RG,H); INV=np.transpose(RG,(0,2,1)); ITR=-np.einsum('nij,nj->ni',INV,TR)     # Tポーズ→Aポーズの動き
C=lambda p:np.stack([-p[...,0],p[...,2],p[...,1]],-1)                                    # Blender→VRM 0.x(上=Y、正面=-Z)
# ---- glTF の入れ物 ----
BIN=bytearray(); VIEW=[]; ACC=[]
def acc(a,typ,ct,target=None,mm=False):
    a=np.ascontiguousarray(a)
    while len(BIN)%4: BIN.append(0)
    v=dict(buffer=0,byteOffset=len(BIN),byteLength=a.nbytes)
    if target: v['target']=target
    BIN.extend(a.tobytes()); VIEW.append(v); d=dict(bufferView=len(VIEW)-1,componentType=ct,count=len(a),type=typ)
    if mm: d['min'],d['max']=a.min(0).astype(float).tolist(),a.max(0).astype(float).tolist()
    ACC.append(d); return len(ACC)-1
MAT=[]; MP=[]; MI={}
def material(m,line):
    k=(m.name,line)
    if k in MI: return MI[k]
    c=list(m.diffuse_color[:3]); s=[x*12.92 if x<=.0031308 else 1.055*x**(1/2.4)-.055 for x in c]+[1.]; nm=m.name+('' if line else '_NoLine'); ink=[.055,.055,.039,1.]
    MAT.append(dict(name=nm,pbrMetallicRoughness=dict(baseColorFactor=c+[1.],metallicFactor=0.,roughnessFactor=1.),extensions=dict(KHR_materials_unlit={})))
    MP.append(dict(name=nm,shader='VRM/MToon',renderQueue=2000,
     floatProperties=dict(_Cutoff=.5,_BumpScale=1,_ReceiveShadowRate=0,_ShadingGradeRate=1,_ShadeShift=0,_ShadeToony=1,_LightColorAttenuation=0,_IndirectLightIntensity=0,_RimLightingMix=0,_RimFresnelPower=1,_RimLift=0,_OutlineWidth=LINE if line else 0,_OutlineScaledMaxDistance=1,_OutlineLightingMix=0,_UvAnimScrollX=0,_UvAnimScrollY=0,_UvAnimRotation=0,_MToonVersion=38,_DebugMode=0,_BlendMode=0,_OutlineWidthMode=1 if line else 0,_OutlineColorMode=0,_CullMode=2,_OutlineCullMode=1,_SrcBlend=1,_DstBlend=0,_ZWrite=1,_AlphaToMask=0),
     vectorProperties=dict(_Color=s,_ShadeColor=s,_EmissionColor=[0,0,0,1],_RimColor=[0,0,0,1],_OutlineColor=ink,_MainTex=[0,0,1,1]),textureProperties={},keywordMap=dict(MTOON_OUTLINE_WIDTH_WORLD=True,MTOON_OUTLINE_COLOR_FIXED=True) if line else {},tagMap=dict(RenderType='Opaque')))
    MI[k]=len(MAT)-1; return MI[k]
# ---- メッシュ ----
MESH=[]; KEY={}
for mi,on in enumerate(('Head','Body','Accessories')):
    o=bpy.data.objects[on]; me=o.data; n=len(me.vertices); get=lambda d:(lambda a:(d.foreach_get('co',a),a.reshape(-1,3))[1])(np.empty(n*3)); assert np.allclose(np.array(o.matrix_world),np.eye(4))
    X=get(me.vertices); kb=me.shape_keys.key_blocks; D={k.name:get(k.data)-X for k in kb[1:]}
    if 'UnderSkirt' in D: X=X+D.pop('UnderSkirt')                                          # いつも1で使う形なので、はじめから入れておく
    gi={g.index:IX[g.name] for g in o.vertex_groups if g.name in IX}; J=np.zeros((n,4),np.uint16); WT=np.zeros((n,4),np.float32); nl=o.vertex_groups.get('NoLine'); NL=np.zeros(n,bool)
    for v in me.vertices:
        g=sorted(((q.weight,gi[q.group]) for q in v.groups if q.group in gi and q.weight>0),reverse=True)[:4]; assert g
        for a,(q,j) in enumerate(g): J[v.index,a],WT[v.index,a]=j,q
        NL[v.index]=nl is not None and any(q.group==nl.index and q.weight>.5 for q in v.groups)
    WT/=WT.sum(1,keepdims=True); L=np.einsum('na,naij->nij',WT.astype(float),INV[J]); t=np.einsum('na,nai->ni',WT.astype(float),ITR[J]); LI=np.linalg.inv(L); print(on,'ゆがみの最大',round(float(np.linalg.cond(L).max()),2))
    P=np.einsum('nij,nj->ni',LI,X-t); D={k:np.einsum('nij,nj->ni',LI,d) for k,d in D.items()}; assert np.abs(np.einsum('nij,nj->ni',L,P)+t-X).max()<1e-6
    F=np.array([p.vertices for p in me.polygons]); fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=np.zeros_like(P)
    for a in range(3): np.add.at(N,F[:,a],fn)
    ln=np.linalg.norm(N,axis=1); N[ln<1e-12]=(0,-1,0); N/=np.linalg.norm(N,axis=1)[:,None]
    at=dict(POSITION=acc(C(P).astype(np.float32),'VEC3',5126,34962,True),NORMAL=acc(C(N).astype(np.float32),'VEC3',5126,34962),JOINTS_0=acc(J,'VEC4',5123,34962),WEIGHTS_0=acc(WT,'VEC4',5126,34962)); at['TEXCOORD_0']=acc(np.zeros((n,2),np.float32),'VEC2',5126,34962)     # 絵は使わないが、UVがないと読めないソフトのために入れておく
    tg=[dict(POSITION=acc(C(d).astype(np.float32),'VEC3',5126,34962,True)) for d in D.values()]; names=list(D); G={}
    for i,p in enumerate(me.polygons): G.setdefault((p.material_index,not (NL[F[i]].any() if on=='Head' else NL[F[i]].all())),[]).append(i)    # 目のまわりと、装飾品に隠れる所は輪郭線なし
    MESH.append(dict(name=on+'_Mesh',primitives=[dict(attributes=at,indices=acc(F[ix].astype(np.uint32).ravel(),'SCALAR',5125,34963),material=material(me.materials[k],l),mode=4,targets=tg,extras=dict(targetNames=names)) for (k,l),ix in sorted(G.items())],extras=dict(targetNames=names)))
    for a,k in enumerate(names): KEY[k]=(mi,a)
# ---- 骨(回転なし・位置だけ)。揺れ物の先には、長さを伝えるための末端を足す ----
W=C(NH); NODE=[dict(name=n,translation=(W[i]-(W[PA[i]] if PA[i]>=0 else 0)).tolist()) for i,n in enumerate(BN)]
def kid(p,c): NODE[p].setdefault('children',[]).append(c)
for i,p in enumerate(PA):
    if p>=0: kid(p,i)
for n in ('Comb2','HoodStrap3_L','HoodStrap3_R','Apron4'): i=IX[n]; NODE.append(dict(name=n+'_end',translation=C(T[i]-H[i]).tolist())); kid(i,len(NODE)-1)
top=[IX['Root']]
for s in ('_L','_R'):                                                                    # 指先の骨。元の指は2節なので形には影響しないが、3節そろっている前提のアプリのために入れる
    for f in ('Thumb','Index','Middle','Ring','Little'): i=IX[f+'2'+s]; NODE.append(dict(name=f+'3'+s,translation=C(RG[i]@(T[i]-H[i])*.55).tolist())); IX[f+'3'+s]=len(NODE)-1; kid(i,len(NODE)-1)
TIP=[IX[f+'3'+s] for s in ('_L','_R') for f in ('Thumb','Index','Middle','Ring','Little')]; par={c:i for i,x in enumerate(NODE) for c in x.get('children',[])}; JO=list(range(len(BN)))+TIP     # 指先の骨も skin に入れる(入れないと、骨として扱わないソフトがある)
IB=np.tile(np.eye(4,dtype=np.float32),(len(JO),1,1)); IB[:,3,:3]=-np.array([W[j] if j<len(BN) else W[par[j]]+NODE[j]['translation'] for j in JO]); ib=acc(IB.reshape(-1,16),'MAT4',5126)
for i,m in enumerate(MESH): NODE.append(dict(name=m['name'],mesh=i,skin=0)); top.append(len(NODE)-1)
nm=[n['name'] for n in NODE]; assert len(nm)==len(set(nm)),'名前が重なっている'      # 部品と骨が同じ名前だと、Unityで人型として認識されず、Tポーズのまま動かない
# ---- 人型の対応 ----
HB=dict(hips='Hips',spine='Spine',chest='Chest',upperChest='UpperChest',neck='Neck',head='Head')
for s,q in (('left','_L'),('right','_R')):
    HB.update({s+a:b+q for a,b in dict(Shoulder='Shoulder',UpperArm='UpperArm',LowerArm='LowerArm',Hand='Hand',UpperLeg='UpperLeg',LowerLeg='LowerLeg',Foot='Foot',Toes='Toes').items()})
    for f in ('Thumb','Index','Middle','Ring','Little'): HB[f'{s}{f}Proximal'],HB[f'{s}{f}Intermediate'],HB[f'{s}{f}Distal']=f+'1'+q,f+'2'+q,f+'3'+q
# ---- 表情と筋肉 ----
def clip(name,preset,b,binary=False): return dict(name=name,presetName=preset,isBinary=binary,binds=[dict(mesh=KEY[k][0],index=KEY[k][1],weight=v) for k,v in b.items()],materialValues=[])
CL=[clip('Neutral','neutral',{})]+[clip(k.upper(),k,dict(MouthOpen=v)) for k,v in dict(a=100,i=30,u=35,e=50,o=70).items()]
CL+=[clip('Blink','blink',dict(Blink=100)),clip('Joy','joy',dict(EyeSmile=100)),clip('Angry','angry',{}),clip('Sorrow','sorrow',{}),clip('Fun','fun',dict(EyeSmile=100,MouthOpen=60))]
CL+=[clip(a,a.lower(),{b:100}) for a,b in dict(LookUp='LookUp',LookDown='LookDown',LookLeft='LookLeft',LookRight='LookRight',Blink_L='Blink_L',Blink_R='Blink_R').items()]
MU=sorted({k[:-2] if k[-2:] in ('_L','_R') else k for k in KEY if k.startswith('Flex_')}); both=lambda m:{k:100 for k in KEY if k in (m,m+'_L',m+'_R')}
CL+=[clip('Flex_All','unknown',{k:100 for k in KEY if k.startswith('Flex_')})]+[clip(m,'unknown',both(m)) for m in MU]+[clip(k,'unknown',{k:100}) for k in ('EyeSmile_L','EyeSmile_R','HoodHem_L','HoodHem_R')]
# ---- 揺れ物。布が体に入らないよう、体に見えない球を置く(はじめの姿勢で布に触れない大きさまで自動で縮める) ----
V3=lambda p:dict(zip('xyz',map(float,p))); CH=dict(Comb=['Comb1','Comb2'],HoodL=[f'HoodStrap{i}_L' for i in (1,2,3)],HoodR=[f'HoodStrap{i}_R' for i in (1,2,3)],Apron=[f'Apron{i}' for i in (1,2,3,4)])
pts=np.array([p for c in ('HoodL','HoodR','Apron') for n in CH[c] for a in np.linspace(0,1,6) for p in [H[IX[n]]*(1-a)+T[IX[n]]*a]]); HIT=.02; COL=[]
def balls(bone,L):
    c=[]
    for p,r in L:
        r=min(r,float(np.linalg.norm(pts-np.array(p),axis=1).min())-HIT-.004); d=C(np.array(p)-NH[IX[bone]])
        if r>.02: c.append(dict(offset=V3(d*(1,1,-1)),radius=r))                         # 球の位置は z の符号が逆(VRM 0.x の決まり)
    COL.append(dict(node=IX[bone],colliders=c)); return len(COL)-1
chest=[balls('UpperChest',[((0,.03,1.3),.12),((.1,.02,1.27),.12),((-.1,.02,1.27),.12),((.2,.04,1.29),.1),((-.2,.04,1.29),.1),((.08,-.03,1.2),.12),((-.08,-.03,1.2),.12)]),balls('Neck',[((0,.02,1.42),.08)])]
leg=[balls('Hips',[((0,.1,z),.3) for z in (.9,.84,.78,.72,.66)])]+[balls('UpperLeg'+q,[((H[IX['UpperLeg'+q]]*(1-a)+T[IX['UpperLeg'+q]]*a),.105) for a in (.05,.3,.55,.8,1.)]) for q in ('_L','_R')]
sp=lambda c,n,st,g,dr,col:dict(comment=c,stiffiness=st,gravityPower=g,gravityDir=dict(x=0,y=-1,z=0),dragForce=dr,center=-1,hitRadius=HIT,bones=[IX[n]],colliderGroups=col)
SEC=dict(boneGroups=[sp('とさか','Comb1',2.4,0,.4,[]),sp('頭巾の垂れ 左','HoodStrap1_L',1.6,.1,.5,chest),sp('頭巾の垂れ 右','HoodStrap1_R',1.6,.1,.5,chest),sp('前垂れ','Apron1',2.2,.15,.6,leg)],colliderGroups=COL)
look=lambda:dict(curve=[0,0,0,1,1,1,1,0],xRange=30,yRange=1)
VRM=dict(exporterVersion='116_vrm.py',specVersion='0.0',meta=dict(META,texture=-1),
 humanoid=dict(humanBones=[dict(bone=k,node=IX[v],useDefaultValues=True) for k,v in HB.items()],armStretch=.05,legStretch=.05,upperArmTwist=.5,lowerArmTwist=.5,upperLegTwist=.5,lowerLegTwist=.5,feetSpacing=0,hasTranslationDoF=False),
 firstPerson=dict(firstPersonBone=IX['Head'],firstPersonBoneOffset=dict(x=0,y=.08,z=0),meshAnnotations=[dict(mesh=i,firstPersonFlag='Auto') for i in range(3)],lookAtTypeName='BlendShape',lookAtHorizontalInner=look(),lookAtHorizontalOuter=look(),lookAtVerticalDown=look(),lookAtVerticalUp=look()),
 blendShapeMaster=dict(blendShapeGroups=CL),secondaryAnimation=SEC,materialProperties=MP)
while len(BIN)%4: BIN.append(0)
G=dict(asset=dict(version='2.0',generator='116_vrm.py'),extensionsUsed=['KHR_materials_unlit','VRM'],scene=0,scenes=[dict(nodes=top)],nodes=NODE,meshes=MESH,skins=[dict(joints=JO,inverseBindMatrices=ib)],materials=MAT,accessors=ACC,bufferViews=VIEW,buffers=[dict(byteLength=len(BIN))],extensions=dict(VRM=VRM))
j=json.dumps(G,ensure_ascii=False,separators=(',',':')).encode(); j+=b' '*(-len(j)%4)
open(OUT,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(BIN))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(BIN),0x004E4942)+bytes(BIN)); print('VRM OK',os.path.basename(OUT),'%.2fMB'%(os.path.getsize(OUT)/1e6),'材質',len(MAT),'表情・筋肉',len(CL),'球',sum(len(c['colliders']) for c in COL))
