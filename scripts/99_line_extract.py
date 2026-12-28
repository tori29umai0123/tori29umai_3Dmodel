"""線画モデルから、コマごとの線を取り出す: blender -b 線画.blend -P scripts/99_line_extract.py -- 出力先 コマ,コマ,...
線の両側の奥行きの差を測り、重なりが浅い所ほど細くする値(w)を付ける。結果は100番でなめらかにして焼き込む"""
import bpy,sys,numpy as np; from mathutils import Vector; from mathutils.bvhtree import BVHTree
out,fr=sys.argv[sys.argv.index('--')+1:][:2]; sc=bpy.context.scene; OB=[bpy.data.objects[n] for n in ('Head','Body','Accessories','Eyes')]; go=bpy.data.objects['LineArt']; g=go.data; MD=go.grease_pencil_modifiers
OB[3].lineart.usage='INHERIT'                                                             # 目とまぶたは、頭巾や背景との境になる所だけ線を引く(金色の輪のまわりなど、顔の中では引かない)
STEP=(.02,.055); PX=4.; OFF=3.; NEAR3=.35
JOINT={frozenset(p) for p in ((1,2),(2,3),(3,4),(1,5),(5,6),(6,7),(1,8),(8,9),(9,10),(1,11),(11,12),(12,13),(8,11),(1,14))}   # つながった部位どうし。段差のある時だけ線を引く
for m in list(MD):
    if m.type=='GP_THICK': MD.remove(m)
g.layers.new('Border').frames.new(sc.frame_start); MD['ColorBorder'].target_layer='Border'
at={k:np.concatenate([(lambda a,o:(o.data.attributes[k].data.foreach_get('value',a),a)[1])(np.empty(len(o.data.polygons),np.int32),o) for o in OB]) for k in('mat','part')}
DW=np.concatenate([np.array([bool(d.value) for d in o.data.attributes['draw'].data]) for o in OB])      # 描き込みの線の面
raw=at['mat'].copy(); BR=(25,26)                                                            # 腕輪。同じ色の面の中に出る短い線は引かない
at['mat']=np.where(at['mat']>=7,at['mat']-3,at['mat'])                                     # 影色は表の色と同じ扱い
of=np.cumsum([0]+[len(o.data.polygons) for o in OB]); AC=(of[2],of[3]); EY=of[3];                              # 装飾品の面の番号の範囲
TR=[]; b=0
for o in OB:
    q=np.empty(len(o.data.polygons)*3,np.int32); o.data.polygons.foreach_get('vertices',q); TR.append(q.reshape(-1,3)+b); b+=len(o.data.vertices)
TR=np.concatenate(TR); TL=TR.tolist()
for f in map(int,fr.split(',')):
    sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get(); V=[]
    for o in OB:
        e=o.evaluated_get(dg); me=e.data; q=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',q); m=np.array(o.matrix_world); V.append(q.reshape(-1,3)@m[:3,:3].T+m[:3,3])
    V=np.concatenate(V); T=BVHTree.FromPolygons(V.tolist(),TL); TE=BVHTree.FromPolygons(V.tolist(),TL[EY:]); cam=sc.camera.evaluated_get(dg); M=np.array(cam.matrix_world.normalized()); C=M[:3,3]; R=M[:3,:3]; fv=cam.data.view_frame(scene=sc); Z=-fv[0].z; X=max(c.x for c in fv); HX,HY=sc.render.resolution_x/2,sc.render.resolution_y/2; K=HX/X*Z
    def scr(p): q=(p-C)@R; return np.stack([HX+K*q[:,0]/-q[:,2],HY-K*q[:,1]/-q[:,2]],1)
    def ray(s): d=np.array([(s[0]-HX)/K,(HY-s[1])/K,-1.])@R.T; h=T.ray_cast(Vector(C),Vector(d)); return (h[3]/np.linalg.norm(d),h[2]) if h[0] else (99.,-1)
    P=[];S=[];KK=[];SM=[];SA=[];L=[];w=[];st=[];n=0
    for ly in go.evaluated_get(dg).data.layers:
        if not ly.frames: continue
        for s in ly.frames[0].strokes:
            c=np.empty(len(s.points)*3); s.points.foreach_get('co',c); c=c.reshape(-1,3)
            if len(c)<2: continue
            a=scr(c); d=np.r_[0,np.cumsum(np.hypot(*np.diff(a,axis=0).T))]
            if d[-1]<1: continue
            k=max(int(d[-1]/PX),1)+1; u=np.unique(np.r_[np.linspace(0,d[-1],k),d]); c=np.stack([np.interp(u,d,c[:,i]) for i in range(3)],1); a=scr(c); t=np.gradient(a,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]+1e-9; N=np.stack([-t[:,1],t[:,0]],1)*OFF; bd=ly.info=='Border'; x=np.ones(len(c)); kk=np.full(len(c),3 if bd else 9); sm=np.zeros(len(c),np.int8); sa=np.zeros(len(c),bool)         # sm=同じ色の面の中の線。1=頭巾・襟 2=腰布
            ek=np.array([TE.find_nearest(Vector(p),2e-4)[0] is not None for p in c]); no=ek.copy()        # 目の面の上にある点。noの点は捨てる
            if not bd:
                for i in range(len(c)):
                    z1,i1=ray(a[i]+N[i]); z2,i2=ray(a[i]-N[i])
                    cl=lambda j:AC[0]<=j<AC[1]
                    if i1>=0 and i2>=0 and at['part'][i1]==at['part'][i2] and at['part'][i1] in BR and raw[i1]==raw[i2]: no[i]=True; continue
                    sm[i]={20:1,21:1,23:2}.get(int(at['part'][i1]),0) if i1>=0 and i2>=0 and at['part'][i1]==at['part'][i2] and raw[i1]==raw[i2] else 0
                    if ek[i]: no[i]=not any(j<0 or cl(j) for j in (i1,i2))
                    if cl(i1) or cl(i2): kk[i]=0 if (i1<0)!=(i2<0) else 2 if cl(i1) and cl(i2) and at['mat'][i1]==at['mat'][i2] else 1      # 布の線の優先順位: 0=背景との輪郭 1=ほかの物・色との境 2=同じ布どうし(ふちの内側など) 3=色の境目 9=布以外
                    if (i1<0)!=(i2<0): continue
                    if i1<0: continue
                    p1,p2=int(at['part'][i1]),int(at['part'][i2]); same=(p1==p2 or frozenset((p1,p2)) in JOINT) and at['mat'][i1]==at['mat'][i2]
                    sa[i]=same and abs(z1-z2)<NEAR3                                          # 同じ部位・同じ色の面の中で、浅く重なった所の線(ひだ・指・関節)。108番がカットを通して引く
                    if same: v=min(max((abs(z1-z2)-STEP[0])/(STEP[1]-STEP[0]),0),1); x[i]=v*v*(3-2*v)
            e_=np.flatnonzero(np.diff(np.r_[0,~no,0].astype(int)))
            for i,j in zip(e_[::2],e_[1::2]):
                if j-i>1: P.append(c[i:j]); S.append(a[i:j]); KK.append(kk[i:j]); SM.append(sm[i:j]); SA.append(sa[i:j]); w.append(x[i:j]); L.append(int(bd)); st.append(j-i)
    P=np.concatenate(P); S=np.concatenate(S); w=np.concatenate(w); F=np.array([T.find_nearest(Vector(p))[2] for p in P],np.int32)
    A=V[TR[F]]; e1,e2,e0=A[:,1]-A[:,0],A[:,2]-A[:,0],P-A[:,0]; d11,d12,d22=(e1*e1).sum(1),(e1*e2).sum(1),(e2*e2).sum(1); q1,q2=(e0*e1).sum(1),(e0*e2).sum(1); D=d11*d22-d12*d12+1e-18; v=(d22*q1-d12*q2)/D; u=(d11*q2-d12*q1)/D
    np.savez(f'{out}/{f:03d}.npz',kk=np.concatenate(KK),sm=np.concatenate(SM),sa=np.concatenate(SA),P=P,S=S,w=w,L=L,n=st,F=F,B=np.stack([1-u-v,v,u],1),V=V.astype(np.float32),C=C,R=R,K=K,H=(HX,HY),T=TR,dw=DW)
print('EXTRACT OK')
