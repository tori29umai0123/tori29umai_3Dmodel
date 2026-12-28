"""まとめたモデルから、色・線画・完成の連番PNGを描く。追加のライブラリはいらない(BlenderだけでOK):
blender -b output_render/○○.blend -P scripts/render.py -- 出力先 [コマ]
コマの書き方: 1-90 / 1,30,60 / 省略すると全部。出力: 出力先/color・line・final の ####.png"""
import bpy,sys,os,numpy as np
a=sys.argv[sys.argv.index('--')+1:]; out=os.path.abspath(a[0]); sc=bpy.context.scene; r=sc.render; INK=np.array((14,14,10),np.float32)/255      # INK=線の色
F=[f for p in (a[1] if len(a)>1 else f'{sc.frame_start}-{sc.frame_end}').split(',') for f in range(int(p.split('-')[0]),int(p.split('-')[-1])+1)]
sc.use_nodes=False; r.use_compositing=False; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGB'; r.image_settings.color_depth='8'
for d in ('color','line','final'): os.makedirs(f'{out}/{d}',exist_ok=True)
def load(p):
    im=bpy.data.images.load(p); w,h=im.size; q=np.empty(w*h*4,np.float32); im.pixels.foreach_get(q); bpy.data.images.remove(im); return q.reshape(-1,4),w,h
def draw(layer,p):
    for v in sc.view_layers: v.use=v.name==layer
    r.filepath=p; bpy.ops.render.render(write_still=True)
for f in F:
    sc.frame_set(f); c,l,o=(f'{out}/{d}/{f:04d}.png' for d in ('color','line','final')); draw('Color',c); draw('Line',l)
    C,w,h=load(c); L=load(l)[0][:,:3].mean(1,keepdims=True); C[:,:3]=C[:,:3]*L+INK*(1-L); C[:,3]=1        # 完成 = 色×線画の明るさ + 線の色×(1-線画の明るさ)
    im=bpy.data.images.new('final',w,h); im.pixels.foreach_set(C.ravel()); im.filepath_raw=o; im.file_format='PNG'; im.save(); bpy.data.images.remove(im); print('描いた',f)
print('RENDER OK',len(F),'コマ')
