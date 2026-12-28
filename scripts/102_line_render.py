"""線画モデルのコマを描く: blender -b 線画.blend -P scripts/102_line_render.py -- 出力先 コマ,コマ,...
縦横2倍の `###_2x.png` で描き、105番で半分に縮めて `###.png` にする。ごく細い線が点々に割れたり、斜めの線の縁の段が泳いだりするのを防ぐ"""
import bpy,sys,os
o,fr=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; r=sc.render; r.image_settings.file_format='PNG'; r.image_settings.color_mode='RGB'; r.image_settings.compression=5; r.resolution_percentage=200
SS=int(os.environ.get('LINE_SAMPLES',max(1,sc.eevee.taa_render_samples//4))); sc.eevee.taa_render_samples=SS                 # 画素が4倍あるので、1画素あたりの回数は1/4で同じ細かさ
for f in map(int,fr.split(',')):
    for g in bpy.data.grease_pencils:                                                    # 線の太さは画面のpxで決まるので、描くコマの線だけ絵と一緒に2倍にする
        for l in g.layers:
            for k in l.frames:
                if k.frame_number==f:
                    for s in k.strokes: s.line_width*=2
    sc.frame_set(f); r.filepath=f'{o}/{f:03d}_2x.png'; bpy.ops.render.render(write_still=True)
