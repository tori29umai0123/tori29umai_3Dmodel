"""軽量版(work/lite.npz)をBlenderで組み立てる。Head / Body / Accessories の3オブジェクト。環境変数 SPLIT=1 で装飾品を部品ごと(Accessories_Hood、Accessories_Wristband_L など。_L=キャラクターの左)に分ける。
書き出し: 引数なし / 描画: --render 種類(color|wire) 出力先 表示(all か Head,Body など。Accessories で装飾品すべて) 中心の高さ 範囲 角度,角度,... [表情=値,...]
環境変数 LITE=入力ファイル  LINE=1で輪郭線を付けて描画"""
import bpy, numpy as np, sys, math, os
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=1.8/1210; A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; z=np.load(os.environ.get('LITE',R+'/work/lite.npz')); names=[str(m) for m in z['mats']]
lin=lambda c:tuple(float(x) for x in np.where(c/255<=.04045,c/255/12.92,((c/255+.055)/1.055)**2.4)); COL=dict(zip(names,map(lin,z['cols']))); co=lambda v:np.c_[v[:,0],-v[:,2],1246-v[:,1]]*S
def material(name,color,kind='emit',wire=.6):
    m=bpy.data.materials.new(name); m.use_nodes=True; m.use_backface_culling=True; n=m.node_tree.nodes; l=m.node_tree.links; n.clear(); o=n.new('ShaderNodeOutputMaterial'); s=n.new('ShaderNodeBsdfPrincipled' if kind=='pbr' else 'ShaderNodeEmission')
    if kind=='wire': color=[(x+y)/2 for x,y in zip(color,(.32,.32,.34))]
    s.inputs[0].default_value=(*color,1); m.diffuse_color=(*color,1)
    if 'Roughness' in s.inputs: s.inputs['Roughness'].default_value=1
    if kind=='wire':
        w=n.new('ShaderNodeWireframe'); w.use_pixel_size=True; w.inputs[0].default_value=wire; e=n.new('ShaderNodeEmission'); e.inputs[0].default_value=(0,0,0,1); x=n.new('ShaderNodeMixShader'); l.new(w.outputs[0],x.inputs[0]);l.new(s.outputs[0],x.inputs[1]);l.new(e.outputs[0],x.inputs[2]);s=x
    l.new(s.outputs[0],o.inputs[0]); return m
kind=A[1] if A else 'emit'; MAT={n:material(n,COL[n],'wire' if kind=='wire' else 'emit') for n in names}; OB={}
def pieces():
    """(オブジェクト名, 頂点, 面, 色番号)。SPLIT=1なら装飾品を部品番号で分け、使う頂点だけ残す。原点は全部品とも足元の中央で共通"""
    split=os.environ.get('SPLIT')=='1'
    for g in ('Head','Body')+(() if split else ('Accessories',)): yield g,z[g+'_V'],z[g+'_F'],z[g+'_S']
    if not split: return
    g='Accessories'
    for i,n in enumerate(z[g+'_parts']):
        k=z[g+'_PT']==i; u,x=np.unique(z[g+'_F'][k],return_inverse=True); yield g+'_'+str(n)[0].upper()+str(n)[1:],z[g+'_V'][u],x.reshape(-1,3),z[g+'_S'][k]
for g,V,F,SL in pieces():
    W=co(V); F=F[:,::-1] if z['flip'] else F; used=sorted(set(SL.tolist()))
    me=bpy.data.meshes.new(g); me.from_pydata(W.tolist(),[],F.tolist()); me.polygons.foreach_set('material_index',np.searchsorted(used,SL).astype('i')); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); ob=bpy.data.objects.new(g,me); sc.collection.objects.link(ob); OB[g]=ob
    for i in used: me.materials.append(MAT[names[i]])
    if g=='Head':
        ob.shape_key_add(name='Basis',from_mix=False); D={k[2:]:z[k] for k in z.files if k.startswith('K_')}; D['Blink']=D['Blink_L']+D['Blink_R']; D['EyeSmile']=D['EyeSmile_L']+D['EyeSmile_R']
        for k in ('Blink','Blink_L','Blink_R','MouthOpen','LookUp','LookDown','LookLeft','LookRight','EyeSmile','EyeSmile_L','EyeSmile_R'):
            s=ob.shape_key_add(name=k,from_mix=False); s.data.foreach_set('co',co(V+D[k]).astype('f').ravel()); s.value=0
    me.update()
sc.view_settings.view_transform='Standard'
if A:
    _,_,out,show,cy,rg,yaws=A[:7]; cam=bpy.data.cameras.new('c'); cam.type='ORTHO'; c=bpy.data.objects.new('c',cam); sc.collection.objects.link(c); sc.camera=c; c.rotation_euler=(math.pi/2,0,0); c.location=(0,-5,(1246-float(cy))*S); cam.ortho_scale=float(rg)*S
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.25,.27,.3,1) if kind=='wire' else (0,0,1,1)
    for e in (A[7].split(',') if len(A)>7 else []): k,v=e.split('='); OB['Head'].data.shape_keys.key_blocks[k].value=float(v)
    if os.environ.get('LINE'):
        ink=material('outline',COL['ink'])
        for o in OB.values(): o.data.materials.append(ink); m=o.modifiers.new('Outline','SOLIDIFY'); m.thickness=6*S; m.offset=1; m.use_flip_normals=True; m.use_rim=False; m.material_offset=99
    rig=bpy.data.objects.new('rig',None); sc.collection.objects.link(rig)
    for n,o in OB.items(): o.parent=rig; o.hide_render=show!='all' and n not in show.split(',') and n.split('_')[0] not in show.split(',')
    engines=[i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]; sc.render.engine='BLENDER_EEVEE' if 'BLENDER_EEVEE' in engines else sc.render.engine; sc.render.resolution_x=sc.render.resolution_y=1000
    for y in yaws.split(','): rig.rotation_euler=(0,0,math.radians(-float(y))); sc.render.filepath=f'{out}_{y}.png'; bpy.ops.render.render(write_still=True)
else:
    # 輪郭線はモデルに含めない。Blender上で見比べたいときのために、切った状態の設定だけ入れておく
    ink=material('Outline',COL['ink'])
    for o in OB.values(): o.data.materials.append(ink); m=o.modifiers.new('Outline','SOLIDIFY'); m.thickness=6*S; m.offset=1; m.use_flip_normals=True; m.use_rim=False; m.material_offset=99; m.show_viewport=m.show_render=False
    P=R+'/output_game/muscle_chicken_lite'; bpy.ops.wm.save_as_mainfile(filepath=P+'.blend')
    for o in OB.values(): o.modifiers.clear(); o.data.materials.pop(index=len(o.data.materials)-1); o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=P+'.glb',use_selection=True,export_morph=True,export_morph_normal=False,export_animations=False)
    for n in names: MAT[n].name='tmp_'+n; new=material(n,COL[n],'pbr'); [o.data.materials.__setitem__(i,new) for o in OB.values() for i,x in enumerate(o.data.materials) if x==MAT[n]]
    bpy.ops.export_scene.fbx(filepath=P+'.fbx',use_selection=True,mesh_smooth_type='OFF',add_leaf_bones=False,apply_scale_options='FBX_SCALE_UNITS'); print('LITE OK')
