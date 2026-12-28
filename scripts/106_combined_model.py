"""色と線画を1つにまとめたモデルを作る: blender -b 線画.blend(98番か101番の出力) -P scripts/106_combined_model.py -- 出力.blend
モデルは1組だけ。ビューレイヤーの値(show_color / show_line)で、同じ材質が色だけ・線画だけ・両方に切り替わる。
  Color    … 色だけ       → color_####.png
  Line     … 白地に黒の線 → line_####.png
  Combined … 両方。画面で確かめるためのもので、レンダリングはしない
合成はコンポジターで行い(104番と同じ計算)、final_####.png に書き出す。元の線画.blendは上書きしない"""
import bpy,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from colors import RGB,SHADE
OUT=os.path.abspath(sys.argv[sys.argv.index('--')+1]); sc=bpy.context.scene; r=sc.render; BLUE=(0,.003,.95,1)
OB=[bpy.data.objects[n] for n in ('Head','Body','Accessories','Eyes')]; go=bpy.data.objects['LineArt']
lin=lambda c:tuple((x/255/12.92 if x/255<=.04045 else ((x/255+.055)/1.055)**2.4) for x in c)+(1,)
col=dict({k:lin(v) for k,v in {**RGB,**SHADE}.items()})
# 口の中と舌の色は、描画用モデル(出力と同じ場所の ○○_render.blend。94番の出力)と同じ値にする
src=OUT.replace('_combined.blend','_render.blend'); assert src!=OUT and os.path.exists(src),'描画用モデルがない: '+src
with bpy.data.libraries.load(src) as (a,b): b.materials=[m for m in a.materials]
REF={m.name.split('.')[0]:tuple(next(n for n in m.node_tree.nodes if n.type=='EMISSION').inputs[0].default_value) for m in b.materials}
for m in b.materials: bpy.data.materials.remove(m)
# ---- 材質と背景: ビューレイヤーの値で切り替える ----
def layerval(n,k): a=n.nodes.new('ShaderNodeAttribute'); a.attribute_type='VIEW_LAYER'; a.attribute_name=k; return a.outputs['Fac']
def attr(n,k): a=n.nodes.new('ShaderNodeAttribute'); a.attribute_name=k; return a.outputs['Fac']
def math(n,op,a,b):
    m=n.nodes.new('ShaderNodeMath'); m.operation=op
    for i,x in enumerate((a,b)):
        if isinstance(x,(int,float)): m.inputs[i].default_value=x
        else: n.links.new(x,m.inputs[i])
    return m.outputs[0]
def mix(n,f,a,b):
    m=n.nodes.new('ShaderNodeMix'); m.data_type='RGBA'; n.links.new(f,m.inputs[0])
    for s,x in ((m.inputs[6],a),(m.inputs[7],b)):
        if isinstance(x,tuple): s.default_value=x
        else: n.links.new(x,s)
    return m.outputs[2]
seen=set()
for o in OB:
    for m in o.data.materials:
        if m.name in seen: continue
        seen.add(m.name); k=m.name.replace('Line_',''); n=m.node_tree; n.nodes.clear(); e=n.nodes.new('ShaderNodeEmission'); u=n.nodes.new('ShaderNodeOutputMaterial'); n.links.new(e.outputs[0],u.inputs[0])
        c=mix(n,math(n,'GREATER_THAN',attr(n,'mat'),6.5),REF[k],REF.get(k+'_shade',REF[k]))           # 面の印 mat が7以上なら、布の内側の影色
        c=mix(n,layerval(n,'show_color'),(1.,1.,1.,1.),c); c=mix(n,math(n,'MULTIPLY',attr(n,'draw'),layerval(n,'show_line')),c,(0.,0.,0.,1.)); n.links.new(c,e.inputs[0])
        m.name='Toon_'+k; seen.add(m.name); m.diffuse_color=REF[k]
w=sc.world; w.name='ToonWorld'; n=w.node_tree; bg=next(q for q in n.nodes if q.type=='BACKGROUND'); n.links.new(mix(n,layerval(n,'show_color'),(1.,1.,1.,1.),BLUE),bg.inputs[0])
# ---- コレクションとビューレイヤー ----
lc=bpy.data.collections.new('LineArtLines'); sc.collection.children.link(lc)
for c in list(go.users_collection): c.objects.unlink(go)
lc.objects.link(go)
def layer(name,c,l,use):
    v=sc.view_layers.get(name) or sc.view_layers.new(name); v['show_color'],v['show_line']=float(c),float(l); v.use=use; v.layer_collection.children['LineArtLines'].exclude=not l; return v
sc.view_layers[0].name='Combined'; layer('Combined',1,1,False); layer('Color',1,0,True); layer('Line',0,1,True)
# ---- コンポジター: 色 × 線画。見た目の明るさ(sRGB)のまま混ぜる ----
name=os.path.splitext(os.path.basename(OUT))[0]; D=f'//{name}_frames/'; sc.use_nodes=True; t=sc.node_tree; t.nodes.clear(); L=t.links.new
def nd(k,x,y,**kw):
    q=t.nodes.new(k); q.location=(x,y)
    for a,b in kw.items(): setattr(q,a,b)
    return q
rc=nd('CompositorNodeRLayers',0,300,layer='Color',label='色だけ'); rl=nd('CompositorNodeRLayers',0,-100,layer='Line',label='線画だけ')
def gam(x,y,g): q=nd('CompositorNodeGamma',x,y); q.inputs[1].default_value=g; return q                                    # 色空間の名前はBlenderの設定で違うので、ガンマで代用する
S=[gam(300,y,1/2.2) for y in (300,-100)]; L(rc.outputs['Image'],S[0].inputs[0]); L(rl.outputs['Image'],S[1].inputs[0])
bw=nd('CompositorNodeRGBToBW',500,-100); L(S[1].outputs[0],bw.inputs[0]); mx=nd('CompositorNodeMixRGB',700,200,label='線の濃さで、墨の色と混ぜる'); mx.inputs[1].default_value=(*[q**(1/2.2) for q in col['ink'][:3]],1); L(bw.outputs[0],mx.inputs[0]); L(S[0].outputs[0],mx.inputs[2])
bk=gam(900,200,2.2); L(mx.outputs[0],bk.inputs[0]); co=nd('CompositorNodeComposite',1100,250); vw=nd('CompositorNodeViewer',1100,100); L(bk.outputs[0],co.inputs[0]); L(bk.outputs[0],vw.inputs[0])
fo=nd('CompositorNodeOutputFile',1100,-100,label='色と線画を別々に保存',base_path=D); fo.format.file_format='PNG'; fo.format.color_mode='RGB'; fo.format.color_depth='8'; fo.file_slots.clear()
for s,src_ in (('color_',rc),('line_',rl)): fo.file_slots.new(s); L(src_.outputs['Image'],fo.inputs[-1])
r.use_compositing=True; r.use_sequencer=False; r.film_transparent=False; r.dither_intensity=0; r.resolution_percentage=100; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGB'; r.image_settings.color_depth='8'; r.filepath=D+'final_'; sc.eevee.taa_render_samples=32; sc.view_settings.view_transform='Standard'
if not any(f.data_path for a in bpy.data.actions for f in a.fcurves): sc.frame_start=sc.frame_end=1                                                     # ポーズだけのモデルは1枚
bpy.context.window.view_layer=sc.view_layers['Combined'] if bpy.context.window else None
bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT,copy=True,compress=True); print('COMBINED MODEL OK')
