"""描画用モデルで行った形の調整を、軽量版(ゲーム用)にも入れて .blend/.fbx/.glb を書き直す。84_rig.py のあとに実行する(何度実行してもよい)。
使い方: blender -b output_game/muscle_chicken_lite.blend -P scripts/110_lite_update.py [-- 出力(拡張子なし)]
- UnderSkirt(Body)   : 腰布に隠れるお尻と太ももを芯へ寄せる。深く曲げても腰布から肌が突き抜けない。ふだんから1で使う
- HoodHem_L / _R(Accessories): 頭巾の後ろの垂れのすそを持ち上げる。首をかしげて肩や襟に刺さるときに上げる。ふだんは0
- 黒目のまわりの線を細くする(94番と同じ太さ)
- NoLine(頂点グループ): 輪郭線を付けない頂点。目・口の中・腕輪などに隠れる肌。二重線を防ぐ"""
import bpy,os,sys,math,numpy as np
from mathutils import Vector as Ve
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=1.8/1210; A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; OUT=A[0] if A else R+'/output_game/muscle_chicken_lite'
OB={n:bpy.data.objects[n] for n in ('Head','Body','Accessories')}; arm=bpy.data.objects['Armature']; UNDER,HEM,EYE=16.,46.2027,.65
def key(o,name,co,v):
    if not o.data.shape_keys: o.shape_key_add(name='Basis',from_mix=False)
    q=o.data.shape_keys.key_blocks.get(name)
    if q: o.shape_key_remove(q)
    k=o.shape_key_add(name=name,from_mix=False); k.data.foreach_set('co',np.asarray(co,np.float32).ravel()); k.value=v
def coords(o):
    c=np.empty(len(o.data.vertices)*3); (o.data.shape_keys.key_blocks[0].data if o.data.shape_keys else o.data.vertices).foreach_get('co',c); return c.reshape(-1,3)
# ---------- 腰布の下の肌(88番と同じ式) ----------
sm=lambda t:(lambda q:q*q*(3-2*q))(min(1,max(0,t))); st=lambda x,a,b:sm((x-a)/(b-a)); o=OB['Body']; c=coords(o); r=c.copy()
for i,v in enumerate(c):
    x,y,z=v[0]/S,1246-v[2]/S,-v[1]/S
    if 645<y<800 and abs(x)<150:
        w=st(y,645,680)*(1-st(y,772,800)); a=math.copysign(min(abs(x),70),x); d=Ve((x-a,z+4)); q=d.length; m=w*UNDER*min(1,q/40)
        if q>1: d*=(q-m)/q; r[i]=((a+d.x)*S,-(d.y-4)*S,v[2])
key(o,'UnderSkirt',r,1)
# ---------- 頭巾のすそ(88番と同じ式。左右とも作る) ----------
o=OB['Accessories']; c=coords(o)/S; hg=o.vertex_groups['Head'].index; hw=np.array([sum(g.weight for g in v.groups if g.group==hg) for v in o.data.vertices]); ss=lambda x,a,b:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
for s,sg in ('L',1),('R',-1): X=c[:,0]*sg; w=hw*(X>0)*ss(X,82,100)*(1-ss(c[:,2],945,1060)); r=c.copy(); r[:,2]+=w*HEM; r[:,0]+=sg*w*HEM*.12; key(o,'HoodHem_'+s,r*S,0)
# ---------- 黒目の線 ----------
o=OB['Head']; me=o.data
if me.get('eye_line',1.)==1.:
    nm=[m.name for m in me.materials]; T={}
    for p in me.polygons:
        for v in p.vertices: T.setdefault(v,set()).add(nm[p.material_index])
    J={}
    for e in me.edges:
        a,b=e.vertices
        for a,b in ((a,b),(b,a)):
            if T[a]=={'teal','ink'} and T[b]=={'gold','ink'}: J.setdefault(a,[]).append(b); J.setdefault(b,[]).append(a)
    c=coords(o); ix=np.array(sorted(J)); to=np.array([min(J[i],key=lambda q:((c[q]-c[i])**2).sum()) for i in ix]); assert len(ix)==80 and all(to[np.searchsorted(ix,t)]==i for i,t in zip(ix,to)),'黒目の線の頂点が想定と違う'
    for j,k in enumerate(me.shape_keys.key_blocks):
        q=np.empty(len(c)*3); k.data.foreach_get('co',q); q=q.reshape(-1,3); r=q.copy(); r[ix]+=(q[to]-q[ix])*(1-EYE)/2; k.data.foreach_set('co',r.ravel())
        if j==0: me.vertices.foreach_set('co',r.ravel())
    me['eye_line']=EYE; me.update(); print('黒目の線を細くした頂点',len(ix))
# ---------- 輪郭線を付けない頂点(85番と同じ決め方) ----------
def noline(o,ix):
    g=o.vertex_groups.get('NoLine')
    if g: o.vertex_groups.remove(g)
    o.vertex_groups.new(name='NoLine').add([int(i) for i in ix],1.,'REPLACE'); m=o.modifiers['Outline']; m.vertex_group='NoLine'; m.invert_vertex_group=True; m.thickness_vertex_group=0; print('輪郭線を付けない頂点',o.name,len(ix))
o=OB['Head']; me=o.data; p=list(range(len(me.vertices)))
def rt(i):
    while p[i]!=i: p[i]=p[p[i]]; i=p[i]
    return i
for e in me.edges: p[rt(e.vertices[0])]=rt(e.vertices[1])
G,Mt={},{}
for i in range(len(p)): G.setdefault(rt(i),[]).append(i)
for q in me.polygons: Mt.setdefault(rt(q.vertices[0]),set()).add(me.materials[q.material_index].name)
noline(o,[i for k,vv in G.items() if abs(sum(me.vertices[i].co.x for i in vv)/len(vv))/S>10 or Mt[k]<={'mouth','tongue'} for i in vv])
z=np.load(R+'/work/lite.npz'); AV=coords(OB['Accessories']); P=np.zeros(len(AV),int); P[z['Accessories_F']]=z['Accessories_PT'][:,None]; B=coords(OB['Body']); H=set()
assert len(AV)==len(z['Accessories_V']),'work/lite.npz と .blend が合わない'
for n,k in enumerate(str(q) for q in z['Accessories_parts']):                                     # 腕輪・足環に隠れる肌
    if not k.startswith(('ankleband','wristband')): continue
    a=AV[P==n]; c=a.mean(0); ax=np.linalg.svd(a-c,full_matrices=False)[2][0] if k[0]=='a' else np.array([.5 if c[0]>0 else -.5,-.33,-1.]); ax=ax/np.linalg.norm(ax)
    s=(a-c)@ax; rr=np.linalg.norm(a-c-s[:,None]*ax,axis=1).max(); h=(B-c)@ax; H|=set(np.flatnonzero((h>s.min()+5*S)&(h<s.max()-5*S)&(np.linalg.norm(B-c-h[:,None]*ax,axis=1)<rr)))
noline(OB['Body'],sorted(H))
# ---------- 保存・書き出し(84番と同じ) ----------
def select(*obs):
    for o in bpy.data.objects: o.select_set(o in obs)
    bpy.context.view_layer.objects.active=obs[-1]
src=open(R+'/scripts/84_rig.py').read(); exec(src[src.index('# ---------- 保存・書き出し ----------'):]); print('LITE UPDATE OK')
