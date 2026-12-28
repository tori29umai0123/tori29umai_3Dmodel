"""描画用モデルから、色・番号・描き込みの線の3種類の連番を描く: blender -b 描画用.blend -P scripts/95_render_passes.py -- 出力先 コマ,コマ,...
描く種類は環境変数 MODES で選べる(例: MODES=c)。 c=色だけの絵 / i=番号(R=材質, G=奥行き, B=部品。2倍の大きさ、ぼかしなし) / l=描き込みの線だけ(白)"""
import bpy,sys,os,numpy as np
out,fr=sys.argv[sys.argv.index('--')+1:][:2]; sc=bpy.context.scene; OB=[bpy.data.objects[n] for n in ('Head','Body','Accessories')]
def mat(name,f):
    m=bpy.data.materials.new(name); m.use_nodes=True; n=m.node_tree; n.nodes.clear(); o=n.nodes.new('ShaderNodeOutputMaterial'); e=n.nodes.new('ShaderNodeEmission'); n.links.new(e.outputs[0],o.inputs[0]); f(n,e); return m
def attr(n,k): a=n.nodes.new('ShaderNodeAttribute'); a.attribute_name=k; return a.outputs['Fac']
def div(n,s,v): d=n.nodes.new('ShaderNodeMath'); d.operation='DIVIDE'; d.inputs[1].default_value=v; n.links.new(s,d.inputs[0]); return d.outputs[0]
def fid(n,e):
    b=n.nodes.new('ShaderNodeCombineColor'); ad=n.nodes.new('ShaderNodeMath'); ad.operation='ADD'; ad.inputs[1].default_value=1; n.links.new(attr(n,'mat'),ad.inputs[0])
    n.links.new(div(n,ad.outputs[0],20),b.inputs[0]); n.links.new(div(n,n.nodes.new('ShaderNodeCameraData').outputs['View Z Depth'],16),b.inputs[1]); n.links.new(div(n,attr(n,'part'),64),b.inputs[2]); n.links.new(b.outputs[0],e.inputs[0])
def fl(n,e): n.links.new(attr(n,'draw'),e.inputs[0])
ID,LN=mat('PassID',fid),mat('PassLine',fl); wn=sc.world.node_tree.nodes['Background'].inputs[0]; r=sc.render; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGB'; r.dither_intensity=0
hide=[o for o in bpy.data.objects if o.type=='MESH' and o not in OB and not o.hide_render]
def box():                                                                                # キャラのいる範囲だけ描く(大きな画像を全部描くと遅い)
    from bpy_extras.object_utils import world_to_camera_view as wc
    dg=bpy.context.evaluated_depsgraph_get(); P=[]
    for o in OB:
        e=o.evaluated_get(dg); me=e.to_mesh(); q=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',q); P.append(q.reshape(-1,3)@np.array(o.matrix_world.to_3x3()).T+np.array(o.matrix_world.translation)); e.to_mesh_clear()
    P=np.concatenate(P); M=np.array(sc.camera.matrix_world.normalized().inverted()); v=P@M[:3,:3].T+M[:3,3]; fr_=sc.camera.data.view_frame(scene=sc); X,Y,Z=max(c.x for c in fr_),max(c.y for c in fr_),-fr_[0].z
    u,w=v[:,0]/-v[:,2]*Z/X/2+.5,v[:,1]/-v[:,2]*Z/Y/2+.5; g=lambda a:min(max(float(a),0.),1.); return g(u.min()-.02),g(u.max()+.02),g(w.min()-.03),g(w.max()+.03)
for o in hide: o.hide_render=True                                                         # 床の影などは描かない。色は材質の色だけで、光や影の計算はしない
for mode in os.environ.get('MODES','cil'):
    if mode!='c':
        wn.default_value=(0,0,0,1)
        for o in OB:
            for i in range(len(o.data.materials)): o.data.materials[i]=ID if mode=='i' else LN
    r.resolution_percentage=200 if mode=='i' else 100; r.image_settings.color_depth='16' if mode=='i' else '8'; sc.eevee.taa_render_samples=1 if mode=='i' else 32; r.filter_size=0 if mode=='i' else 1.5
    for f in map(int,fr.split(',')):
        sc.frame_set(f); r.use_border=True; r.use_crop_to_border=False; x0,x1,y0,y1=box(); r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=x0,x1,y0,y1
        if mode=='c': r.use_border=False
        r.filepath=f'{out}/{mode}{f:03d}.png'; bpy.ops.render.render(write_still=True)
