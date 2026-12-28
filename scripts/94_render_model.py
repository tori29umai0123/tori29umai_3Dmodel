"""アニメーション描画用のモデルを作る: blender -b 動きの付いた.blend -P scripts/94_render_model.py -- 出力.blend
ゲーム用モデルから、線の面と輪郭線の殻を取り除いて、色だけのモデルにする(骨・ウェイト・シェイプ・動きはそのまま)。
- 帯や目のふちの線の面は、線の真ん中で切り分けて両側の色にする。布の縁の線は、表の布の色にする
- 筋肉・しわ・顔の描き込みの線は、面の印(draw)として残し、線だけを別に描くときに使う
- 材質(mat)と部品(part)の番号を面に持たせる。色の違う所・部品の違う所の線は、描いた画像から引く(96番)"""
import os,bpy,bmesh,sys,numpy as np
OUT=sys.argv[sys.argv.index('--')+1]; S=1.8/1210; FAR=22*S                               # FAR=この距離より近くに別の色がない線は、描き込みの線とみなす
NM=['skin','claw','mouth','tongue','cream','gold','teal','cream_shade','gold_shade','teal_shade']
PART=dict(Hips=1,Spine=1,Chest=1,UpperChest=1,Neck=1,Shoulder_L=1,Shoulder_R=1,UpperArm_L=2,LowerArm_L=3,Hand_L=4,UpperArm_R=5,LowerArm_R=6,Hand_R=7,UpperLeg_L=8,LowerLeg_L=9,Foot_L=10,UpperLeg_R=11,LowerLeg_R=12,Foot_R=13)
def bodypart(n,par):
    while n and n not in PART: n=par.get(n)
    return PART.get(n,1)
arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0]; par={b.name:b.parent.name if b.parent else None for b in arm.data.bones}; top=20
for on in ('Head','Body','Accessories'):
    o=bpy.data.objects[on]; me=o.data
    for m in list(o.modifiers):
        if m.type!='ARMATURE': o.modifiers.remove(m)
    names=[m.name for m in me.materials]; bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    dr=bm.faces.layers.int.new('draw'); mt=bm.faces.layers.int.new('mat'); pt=bm.faces.layers.int.new('part'); ink=names.index('ink')
    adj={}                                                                                 # 線の面に接する頂点が、どの色に触れているか
    for v in bm.verts:
        k=[names[f.material_index] for f in v.link_faces if f.material_index!=ink]
        if len(k)<len(v.link_faces): adj[v]=max(set(k),key=k.count) if k else None
    known=[(v.co.copy(),l) for v,l in adj.items() if l]; KP=np.array([c for c,_ in known]); KL=np.array([l for _,l in known])
    def shade(a,b): return b==a+'_shade' or a==b+'_shade'
    lab={}
    for v,l in adj.items():
        d=np.linalg.norm(KP-np.array(v.co),axis=1)
        if l is None:
            l=KL[d.argmin()]; b=l[:-6] if l.endswith('_shade') else l
            if b!=l and ((KL==b)&(d<FAR)).any(): l=b                                         # 布のふちの厚みは表の色へ(影色にすると、ふちの両側に線が立って二重になる)
        lab[v]=str(l)
    inkf=[f for f in bm.faces if f.material_index==ink]; near={}
    for v in lab: near[v]=np.linalg.norm(KP[KL!=lab[v]]-np.array(v.co),axis=1).min() if (KL!=lab[v]).any() else 9
    for f in bm.faces: f[mt]=NM.index(names[f.material_index]) if f.material_index!=ink else -1
    one={}                                                                                 # 1色だけに囲まれた線のかたまり(足環の横線など)も描き込みの線
    for f0 in inkf:
        if f0 in one: continue
        q=[f0]; one[f0]=0; g=[]; r=set()
        while q:
            f=q.pop(); g.append(f)
            for e in f.edges:
                for h in e.link_faces:
                    if h.material_index!=ink: r.add(names[h.material_index])
                    elif h not in one: one[h]=0; q.append(h)
        for f in g: one[f]=len(r)==1
    for f in inkf: f[dr]=int(on!='Accessories' or one[f] or min(near[v] for v in f.verts)>FAR)
    # 色の違う頂点を結ぶ辺を真ん中で切り、線の真ん中を境目にする
    mid=set()
    for e in {e for f in inkf for e in f.edges}:
        a,b=e.verts
        if a in lab and b in lab and lab[a]!=lab[b] and not shade(lab[a],lab[b]) and all(f.material_index==ink for f in e.link_faces): _,v=bmesh.utils.edge_split(e,a,.5); mid.add(v)
    for f in [f for f in bm.faces if f[mt]==-1]:
        m=[v for v in f.verts if v in mid]
        if len(m)==2: bmesh.utils.face_split(f,m[0],m[1])
        elif len(m)==3:
            r=bmesh.ops.poke(bm,faces=[f]); 
    for f in bm.faces:
        if f[mt]==-1:
            L=[lab[v] for v in f.verts if v in lab]; s=[l for l in L if l.endswith('_shade')]; l=s[0][:-6] if s and any(shade(a,s[0]) for a in L) else max(set(L),key=L.count) if L else 'skin'; f[mt]=NM.index(l)
    # 部品の番号
    if on=='Accessories':
        seen=set()
        for f0 in bm.faces:
            if f0 in seen: continue
            q=[f0]; seen.add(f0)
            while q:
                f=q.pop(); f[pt]=top
                for e in f.edges:
                    for g in e.link_faces:
                        if g not in seen: seen.add(g); q.append(g)
            top+=1
    else:
        beak=set(); seen=set(); bk=[NM.index(n) for n in ('gold','mouth','tongue')]                   # くちばし(顔の真ん中の金色のかたまり)。目の輪と分けて、まわりに線を引けるようにする
        for f0 in bm.faces if on=='Head' else ():
            if f0 in seen or f0[mt] not in bk: continue
            q=[f0]; seen.add(f0); g=[]
            while q:
                f=q.pop(); g.append(f)
                for e in f.edges:
                    for h in e.link_faces:
                        if h not in seen and h[mt] in bk: seen.add(h); q.append(h)
            if abs(sum(f.calc_center_median().x for f in g)/len(g))<12*S: beak|=set(g)
        dl=bm.verts.layers.deform.active; gn=[g.name for g in o.vertex_groups]
        for f in bm.faces:
            if on=='Head': f[pt]=15 if f in beak else 14; continue
            w={}
            for v in f.verts:
                for g,x in v[dl].items():
                    if gn[g] in par: k=bodypart(gn[g],par); w[k]=w.get(k,0)+x
            f[pt]=max(w,key=w.get) if w else 1
    bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>3]); n0=len(me.polygons); mats={m.name:m for m in me.materials}
    ix=[f[mt] for f in bm.faces]; bm.to_mesh(me); bm.free(); me.materials.clear()
    for n in NM: me.materials.append(mats.get(n) or bpy.data.materials[n])
    me.polygons.foreach_set('material_index',np.array(ix,np.int32)); me.update()
    a=np.empty(len(me.polygons),np.int32); me.attributes['draw'].data.foreach_get('value',a); print('描画用',on,n0,'→',len(me.polygons),'描き込みの線',int(a.sum()),'シェイプ',len(me.shape_keys.key_blocks) if me.shape_keys else 0)
EYE=.65                                                                                   # 黒目の線の太さの倍率(金色の輪がつぶれないよう細くする)
def thineye(k):
    me=bpy.data.objects['Head'].data; n=len(me.vertices); G={NM.index('gold'),NM.index('teal')}; d=np.empty(len(me.polygons),np.int32); me.attributes['draw'].data.foreach_get('value',d); pt=np.empty(len(me.polygons),np.int32); me.attributes['part'].data.foreach_get('value',pt)
    ink=[p for p in me.polygons if d[p.index] and p.material_index in G and pt[p.index]==14]; iv={v for p in ink for v in p.vertices}; ob={v for p in me.polygons if not d[p.index] for v in p.vertices}&iv; J={}
    for p in ink:
        for a,b in p.edge_keys:
            if (a in ob)!=(b in ob): J.setdefault(a if a in ob else b,[]).append(b if a in ob else a)
    co=np.empty(n*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); ix=np.array(sorted(J)); mt=np.array([min(J[i],key=lambda q:((co[q]-co[i])**2).sum()) for i in ix])
    for j,blk in enumerate(me.shape_keys.key_blocks):
        c=np.empty(n*3); blk.data.foreach_get('co',c); c=c.reshape(-1,3); r=c.copy(); r[ix]+=(c[mt]-c[ix])*(1-k); blk.data.foreach_set('co',r.ravel())
        if j==0: me.vertices.foreach_set('co',r.ravel())
    me.update(); print('黒目の線を細くした頂点',len(ix),'もとの半幅(造形の単位)',round(float(np.linalg.norm(co[ix]-co[mt],axis=1).mean()/S),2))
TUCK={}  # 書き方の例: {'muscle_chicken_date':(361,450,(1,8),(958,596,982,622))}。今の動きでは突き抜けがないので空
#                             # 肌が腰布を突き抜ける場面: 始めと終わりのコマ、部位の番号、画面の範囲(px)。その肌だけを体の内側へ押し込む
def tuck(s,e,part,box):
    from mathutils import Vector; from mathutils.bvhtree import BVHTree
    sc=bpy.context.scene; B,A=bpy.data.objects['Body'],bpy.data.objects['Accessories']; me=B.data; bp=[a.value for a in me.attributes['part'].data]; ap=[a.value for a in A.data.attributes['part'].data]; FR=range(s,e+1,6); now=sc.frame_current
    def seen():                                                                          # 腰布より手前に出ている肌の面
        F={}
        for f in FR:
            sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); cam=sc.camera.evaluated_get(dg); M=np.array(cam.matrix_world.normalized()); C,R=M[:3,3],M[:3,:3]; fv=cam.data.view_frame(scene=sc); K=960/max(c.x for c in fv)*-fv[0].z; T=[]
            for o in (B,A): q=o.evaluated_get(dg); T.append(BVHTree.FromPolygons([q.matrix_world@v.co for v in q.data.vertices],[p.vertices[:] for p in q.data.polygons]))
            for y in range(box[1],box[3]+1):
                for x in range(box[0],box[2]+1):
                    d=Vector(np.array([(x-960)/K,(540-y)/K,-1.])@R.T); b,a=T[0].ray_cast(Vector(C),d),T[1].ray_cast(Vector(C),d)
                    if b[0] and a[0] and b[3]<a[3]+.002 and bp[b[2]] in part and ap[a[2]]==23: F[b[2]]=F.get(b[2],0)+1
        return F
    N=np.array([v.normal[:] for v in me.vertices]); k=B.shape_key_add(name='Tuck',from_mix=False); k.value=1; dep={}; q=None
    for it in range(12):
        F=seen(); q=sum(F.values()); print('突き出た肌の画素',it,q,'面',len(F))
        if not q: break
        for v in {v for f in F for v in me.polygons[f].vertices}: dep[v]=dep.get(v,0)+2.5
        for v,x in dep.items(): k.data[v].co=me.shape_keys.key_blocks[0].data[v].co-Vector(N[v])*(x*S)
    for f,x in ((sc.frame_start,0),(s-1,0),(s,1),(e,1)): k.value=x; k.keyframe_insert('value',frame=f)
    for c in me.shape_keys.animation_data.action.fcurves:
        if c.data_path=='key_blocks["Tuck"].value':
            for p in c.keyframe_points: p.interpolation='CONSTANT'
    sc.frame_set(now); print('押し込んだ頂点',len(dep),'深さの最大(造形の単位)',max(dep.values(),default=0),'残り',q)
for n,a in TUCK.items():
    if os.path.basename(bpy.data.filepath)==n+'.blend': tuck(*a)
if bpy.data.objects['Head'].data.get('eye_line',1.)==1.: thineye(EYE)                      # 110番で細くしてあれば、重ねて細くしない
print('部品の数',top-20); bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT,copy=True); print('RENDER MODEL OK')
