"""軽量版に蹴爪(けづめ)を付けて、.blend/.fbx/.glb を書き直す。111_claws.py のあとに実行する(2回目以降は前の蹴爪を外して付け直す)。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/112_spur.py [-- 出力(拡張子なし)]
形は spur.py。Bodyの末尾に、根元が足環の中に隠れた閉じた塊として足し、足環と同じ LowerLeg の骨に付ける"""
import bpy,bmesh,os,sys,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R+'/scripts'); from spur import spur
S=1.8/1210; A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R+'/output_game/muscle_chicken_lite'
OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}; arm=bpy.data.objects['Armature']; o=OB['Body']; me=o.data; names=[m.name for m in me.materials]
bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table(); dl=bm.verts.layers.deform.active; sh=list(bm.verts.layers.shape.values()); gi={g.name:g.index for g in o.vertex_groups}
if me.get('spur'): bmesh.ops.delete(bm,geom=bm.verts[me['spur']:],context='VERTS'); bm.verts.ensure_lookup_table()
n0=len(bm.verts); f0=len(bm.faces); me['spur']=n0; V,F,C=spur(8,4)
for sg,s_ in ((1,'_R'),(-1,'_L')):
    vs=[]
    for i,p in enumerate(V):
        v=bm.verts.new((sg*p[0]*S,-p[2]*S,(1246-p[1])*S)); v[dl][gi['LowerLeg'+s_]]=1.; vs.append(v)
        if i<32 or i==len(V)-2: v[dl][gi['NoLine']]=1.                # 根元には輪郭線の殻を付けない(足環の表面に線くずが出るのを防ぐ)。根元を囲む線は面で持っている
        for l in sh: v[l]=v.co
    for t,c in zip(F,C): f=bm.faces.new([vs[i] for i in (t if sg<0 else t[::-1])]); f.material_index=names.index(c); f.smooth=False
op=sum(len(e.link_faces)!=2 for e in bm.edges); bm.to_mesh(me); bm.free(); me.update(); v=np.array([q.co for q in me.vertices]); v0=[sum(np.dot(v[p.vertices[0]],np.cross(v[p.vertices[1]],v[p.vertices[2]])) for p in me.polygons if p.index>=f0)/6]
print('頂点',n0,'→',len(v),'面',f0,'→',len(me.polygons),'開いた辺',op); assert op==0 and v0[0]>0
def select(*obs):
    for q in bpy.data.objects: q.select_set(q in obs)
    bpy.context.view_layer.objects.active=obs[-1]
src=open(R+'/scripts/84_rig.py').read(); exec(src[src.index('# ---------- 保存・書き出し ----------'):]); print('SPUR OK')
