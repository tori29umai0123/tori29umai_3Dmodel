"""なめらかにした線を、線画モデルに焼き込む: blender -b 線画.blend -P scripts/101_line_bake.py -- 取り出し先 コマ数 出力.blend [輪郭の太さ 色の境目の太さ]"""
import bpy,sys,numpy as np
a=sys.argv[sys.argv.index('--')+1:]; D,N,OUT=a[0],int(a[1]),a[2]; TW=(float(a[3]),float(a[4])) if len(a)>4 else (7*.8,4*.8); go=bpy.data.objects['LineArt']; g=go.data; BASE=10; MIN=.12
for m in list(go.grease_pencil_modifiers): go.grease_pencil_modifiers.remove(m)
for l in list(g.layers): g.layers.remove(l)
ly=g.layers.new('Lines'); ly.use_lights=False
for f in range(1,N+1):
    z=np.load(f'{D}/s{f:03d}.npz'); P,w,n,L=z['P'],z['w'],z['n'],z['L']; S=ly.frames.new(f).strokes; i=0
    for k,b in zip(n,L):
        x=w[i:i+k]; p=P[i:i+k]; i+=k; on=np.flatnonzero(np.diff(np.r_[0,x>MIN,0]))
        for s,e in zip(on[::2],on[1::2]):                                                  # ごく細い所は引かない
            if e-s<2: continue
            t=S.new(); t.line_width=BASE; t.display_mode='3DSPACE'; t.points.add(e-s); t.points.foreach_set('co',p[s:e].ravel()); t.points.foreach_set('pressure',(np.clip((x[s:e]-MIN)/(1-MIN),0,1)*TW[b]/BASE).astype(np.float32)); t.points.foreach_set('strength',np.ones(e-s,np.float32))
bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=OUT,copy=True,compress=True); print('BAKE OK')
