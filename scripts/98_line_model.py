"""白黒の線画だけを描くためのモデルを作る: blender -b 描画用.blend(94番の出力) -P scripts/98_line_model.py -- 出力.blend [線の太さ]
面はすべて白、線だけ黒。骨・ウェイト・シェイプ・動きはそのまま。
- 筋肉・しわ・顔の描き込み(面の印 draw)は、白い材質の中で黒く塗る
- 輪郭・色の境目・部品どうしの交わりの線は、ラインアートで形から直接引く"""
import bpy,sys
a=sys.argv[sys.argv.index('--')+1:]; OUT=a[0]; TH=int(a[1]) if len(a)>1 else 7; sc=bpy.context.scene
OB=[bpy.data.objects[n] for n in ('Head','Body','Accessories')]; INK=(0,0,0,1)
def white(name):
    m=bpy.data.materials.new('Line_'+name); m.use_nodes=True; n=m.node_tree; n.nodes.clear(); o=n.nodes.new('ShaderNodeOutputMaterial'); e=n.nodes.new('ShaderNodeEmission'); n.links.new(e.outputs[0],o.inputs[0])
    t=n.nodes.new('ShaderNodeAttribute'); t.attribute_name='draw'; s=n.nodes.new('ShaderNodeMath'); s.operation='SUBTRACT'; s.inputs[0].default_value=1; n.links.new(t.outputs['Fac'],s.inputs[1]); n.links.new(s.outputs[0],e.inputs[0]); return m
W={}
def thin(o,k):                                                                           # 描き込みの線の面を、線の幅がk倍になるように細くする(長さと位置は変えない)
    import numpy as np
    me=o.data; n=len(me.vertices); d=np.empty(len(me.polygons),np.int32); me.attributes['draw'].data.foreach_get('value',d); cnt={}; bv=set()
    for q in me.polygons:
        for e in q.edge_keys: c=cnt.setdefault(e,[0,0]); c[d[q.index]]+=1
    bd={e for e,c in cnt.items() if c[0] and c[1]}; bv={v for e in bd for v in e}; co=np.empty(n*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); J=[[] for _ in range(n)]
    for (a,b),c in cnt.items():
        if c[1]>=2 and not c[0] and a in bv and b in bv: J[a].append(b); J[b].append(a)      # 線を横切る辺
    mate=[min(j,key=lambda q:((co[q]-co[i])**2).sum()) if j else -1 for i,j in enumerate(J)]; ix=np.array([i for i in range(n) if mate[i]>=0],int); mt=np.array([mate[i] for i in ix],int)
    if o.name=='Head':
        e_={v for q in me.polygons if me.attributes['part'].data[q.index].value==14 and me.materials[q.material_index].name in ('gold','teal') for v in q.vertices}; k_=np.array([i not in e_ for i in ix]); ix,mt=ix[k_],mt[k_]      # 黒目の輪は94番で太さを決めているので、ここでは変えない
    if not len(ix): return
    for blk in (me.shape_keys.key_blocks if me.shape_keys else [me.vertices]):
        dt=blk.data if me.shape_keys else blk; c=np.empty(n*3); dt.foreach_get('co',c); c=c.reshape(-1,3); r=c.copy(); r[ix]+=(c[mt]-c[ix])*(1-k)/2; dt.foreach_set('co',r.ravel())
    if me.shape_keys: r=np.empty(n*3); me.shape_keys.key_blocks[0].data.foreach_get('co',r); me.vertices.foreach_set('co',r)
    me.update()
SC=.8                                                                                    # 線全体の太さの倍率
for o in OB: thin(o,SC)
RIM=(20,22,24)                                                                           # 頭巾と腰帯と前垂れ。ふちに描き込みの線と輪郭の線が重なって太くなるので、描き込みのほうを外して輪郭の線1本にする
def norim(o):
    me=o.data; A=me.attributes; n=0
    for q in me.polygons:
        if A['draw'].data[q.index].value and A['part'].data[q.index].value in RIM: A['draw'].data[q.index].value=0; n+=1
    print('ふちの描き込みを外した',n)
norim(OB[2])
def eyering(k):                                                                          # 黒目の輪の太さをk倍にする。白地の細い黒線は画像のぼかしで痩せて見えるので、色の動画と同じ太さに見えるよう補う
    import numpy as np
    me=bpy.data.objects['Head'].data; n=len(me.vertices); A=me.attributes; ink=[]; out=set()
    for q in me.polygons:
        if A['draw'].data[q.index].value: 
            if A['part'].data[q.index].value==14 and me.materials[q.material_index].name in ('gold','teal'): ink.append(q)
        else: out|=set(q.vertices)
    J={}
    for q in ink:
        for a,b in q.edge_keys:
            if (a in out)!=(b in out): J.setdefault(a if a in out else b,[]).append(b if a in out else a)
    co=np.empty(n*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); ix=np.array(sorted(J)); mt=np.array([min(J[i],key=lambda q:((co[q]-co[i])**2).sum()) for i in ix])
    for j,blk in enumerate(me.shape_keys.key_blocks):
        c=np.empty(n*3); blk.data.foreach_get('co',c); c=c.reshape(-1,3); r=c.copy(); r[ix]+=(c[mt]-c[ix])*(1-k); blk.data.foreach_set('co',r.ravel())
        if j==0: me.vertices.foreach_set('co',r.ravel())
    me.update()
eyering(1.75)
for o in OB:
    for i,m in enumerate(o.data.materials): o.data.materials[i]=W.get(m.name.replace('_shade','')) or W.setdefault(m.name.replace('_shade',''),white(m.name.replace('_shade','')))   # 布の表と裏は同じ材質にして、間に線を引かない(ふちの線が二重になるため)
# 目(金色の輪と黒目)は別オブジェクトにして、線を引く対象から外す。元の絵どおり、金色の輪のまわりには線がなく、黒目の輪(描き込みの線)だけが残る
H=OB[0]; me=H.data; pt=[a.value for a in me.attributes['part'].data]; seed=[p.index for p in me.polygons if pt[p.index]==14 and me.materials[p.material_index].name in ('Line_gold','Line_teal')]
up=list(range(len(me.vertices)))
def root(a):
    while up[a]!=a: up[a]=up[up[a]]; a=up[a]
    return a
for e in me.edges: up[root(e.vertices[0])]=root(e.vertices[1])
import numpy as np
grp={}
for p in me.polygons: grp.setdefault(root(p.vertices[0]),[]).append(p.index)
XZ=np.array([(v.co.x,v.co.z) for v in me.vertices]); ec=[XZ[[v for i in seed for v in me.polygons[i].vertices if s*XZ[v,0]>0]] for s in (1,-1)]; ey=list(seed)      # まぶたも、目と同じ場所にある小さな別のかたまりなので、いっしょに外す(まばたきの途中で丸い輪郭が出るため)
for r_,g_ in grp.items():
    q=XZ[[v for i in g_ for v in me.polygons[i].vertices]]
    if len(g_)<600 and any((q.min(0)>c.min(0)-.012).all() and (q.max(0)<c.max(0)+.012).all() for c in ec): ey+=g_
ey=sorted(set(ey)); print('顔のかたまり',sorted(((len(g_),[round(float(x)/(1.8/1210)) for x in (*XZ[[v for i in g_ for v in me.polygons[i].vertices]].min(0),*XZ[[v for i in g_ for v in me.polygons[i].vertices]].max(0))]) for g_ in grp.values()),reverse=True)[:9],'目に含めた面',len(ey),'うち目',len(seed))
for o in bpy.data.objects: o.select_set(False)
bpy.context.view_layer.objects.active=H; H.select_set(True); me.polygons.foreach_set('select',[False]*len(me.polygons)); me.edges.foreach_set('select',[False]*len(me.edges)); me.vertices.foreach_set('select',[False]*len(me.vertices))
for i in ey: me.polygons[i].select=True
bpy.ops.object.mode_set(mode='EDIT'); bpy.context.tool_settings.mesh_select_mode=(False,False,True); bpy.ops.mesh.separate(type='SELECTED'); bpy.ops.object.mode_set(mode='OBJECT')
E=[o for o in bpy.context.selected_objects if o is not H and o.type=='MESH'][0]; E.name='Eyes'; E.lineart.usage='OCCLUSION_ONLY'; OB.append(E); print('目を分けた',len(ey),'→',len(E.data.polygons),'シェイプ',len(E.data.shape_keys.key_blocks),'動き',bool(E.data.shape_keys.animation_data))
for o in bpy.data.objects:
    if o.type=='MESH' and o not in OB: o.hide_render=True; o.lineart.usage='EXCLUDE'
col=bpy.data.collections.new('LineSource'); sc.collection.children.link(col)
for o in OB: col.objects.link(o)
g=bpy.data.grease_pencils.new('LineArt'); go=bpy.data.objects.new('LineArt',g); sc.collection.objects.link(go); go.show_in_front=True; g.stroke_depth_order='3D'; g.stroke_thickness_space='SCREENSPACE'
ly=g.layers.new('Lines'); ly.frames.new(sc.frame_start); ly.use_lights=False
gm=bpy.data.materials.new('LineInk'); bpy.data.materials.create_gpencil_data(gm); gm.grease_pencil.color=INK; g.materials.append(gm)
def line(name,th,**kw):
    m=go.grease_pencil_modifiers.new(name,'GP_LINEART'); m.source_type='COLLECTION'; m.source_collection=col; m.target_layer='Lines'; m.target_material=gm; m.thickness=th; m.opacity=1
    for k in ('contour','material','intersection','crease','loose','edge_mark','light_contour','shadow'): setattr(m,'use_'+k,bool(kw.get(k)))
    m.use_back_face_culling=False; m.chaining_image_threshold=.002; m.use_multiple_levels=False; m.level_start=0
line('Outline',TH,contour=1,intersection=1)                                               # 輪郭と、部品どうしの交わり
line('ColorBorder',max(2,round(TH*.55)),material=1)                                       # 色の境目(帯・目・くちばし)は細く
if not sc.world: sc.world=bpy.data.worlds.new('World')                                    # 背景も白
sc.world.use_nodes=True
if not sc.camera:                                                                        # ポーズなしの基本モデル用に、正面のカメラを置く(ラインアートはカメラから見た線を引く)
    import mathutils
    P=[o.matrix_world@mathutils.Vector(c) for o in OB for c in o.bound_box]; lo,hi=min(p.z for p in P),max(p.z for p in P); c=bpy.data.cameras.new('LineCamera'); c.lens=85; co=bpy.data.objects.new('LineCamera',c); sc.collection.objects.link(co); co.location=(0,-(hi-lo)*5.2,(lo+hi)/2); co.rotation_euler=(1.5707963,0,0); sc.camera=co
    sc.render.resolution_x,sc.render.resolution_y=1920,1080; sc.render.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'
wn=sc.world.node_tree.nodes['Background'].inputs[0]; wn.default_value=(1,1,1,1); sc.render.dither_intensity=0
k=go.grease_pencil_modifiers.new('Thickness','GP_THICK'); k.use_normalized_thickness=False; k.thickness_factor=SC
for s in bpy.data.screens:                                                               # 開いてすぐ、カメラから見た白黒の線画に見えるようにする
    for ar in s.areas:
        for sp in ar.spaces:
            if sp.type=='VIEW_3D': sp.shading.type='MATERIAL'; sp.shading.use_scene_world=True; sp.region_3d.view_perspective='CAMERA'; sp.overlay.show_overlays=False
bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT,copy=True); print('LINE MODEL OK')
