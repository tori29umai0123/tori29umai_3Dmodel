"""描いた連番画像の輪郭線を仕上げる(上書き): env/venv/bin/python scripts/92_line_finish.py 画像のフォルダ
1. 白い布(影色も)と肌が線なしで触れている所に、境界線を1本引く。もとの線が細いほど太く足し、十分な太さの線には触らない
2. 線と線に挟まれた細いすき間(二重・かすれ)を線の色で埋めて、1本の線にする
3. ちらつき止め: もとの絵が動いていない所では、仕上げで足した分を1コマで急に変えず、数コマかけて変える
どの判定も「あり・なし」を1か所のしきい値で切り替えない。切り替えると、線が1コマごとに出たり消えたりしてちらつく(検査は93番)"""
import sys,glob,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as nd
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from colors import RGB,SHADE
C={k:np.array(v,float) for k,v in {**RGB,**SHADE}.items()}; INK=C['ink']
WIDE=7.; THIN=14.; STEP=20; RUN=24          # 境界線の幅, これより細い影色は肌になじませる(px), 動いていない所で1コマに変えてよい明るさ, 並列に分ける長さ(コマ)
edt=nd.distance_transform_edt
def big(m,n0=60):
    l,n=nd.label(m); return np.r_[False,np.bincount(l.ravel())[1:]>=n0][l] if n else m
def finish(a):
    """a=1コマ(float)。戻り値: 境界線を引いた1コマ, すき間を埋める濃さ, 埋めてよい範囲"""
    fg=np.abs(a-a[2,2]).sum(2)>90; ys,xs=np.where(fg)
    if not len(ys): return a,np.zeros(a.shape[:2]),np.zeros(a.shape[:2])
    a=a.copy(); q=np.s_[max(ys.min()-12,0):ys.max()+13,max(xs.min()-12,0):xs.max()+13]; b=a[q]; near=lambda k:np.abs(b-C[k]).max(2)<26
    white,shade,skin=big(near('cream')),big(near('cream_shade')),big(near('skin'))
    if shade.any() and skin.any():                                                     # 細い影色は肌になじませ、縁の線をそのまま境界線にする(両側に線が立って二重になるため)。肌に直接触れている所の近くだけ
        wide=big(edt(~(edt(shade)>THIN/2))<=THIN/2+1,500); touch=skin&(edt(~shade)<=2.5); m=shade&~wide&(edt(~touch)<=THIN+2 if touch.any() else False)
        z=nd.binary_dilation(m,iterations=4)&~wide&~white&~nd.binary_dilation(near('gold')|near('teal'),iterations=2)&(np.abs(b-a[2,2]).sum(2)>90)&~(shade&~m)
        k=np.clip((b[...,0]-INK[0])/(C['skin'][0]-INK[0]),0,1)[...,None]; b=np.where(z[...,None],INK+(C['skin']-INK)*k,b); shade=shade&~m; skin=skin|m
    l,n=nd.label(shade)                                                                # 点のように残った影色(芯のあるものだけ。布のふちのぼけた画素は似た色なので触らない)は線に沈める
    if n:
        e=nd.maximum(edt(shade),l,range(1,n+1)); s_=np.bincount(l.ravel())[1:]; dot=np.r_[False,(s_<220)&(np.asarray(e)>=2.5)][l]
        u=np.clip(nd.gaussian_filter(nd.binary_dilation(dot,iterations=2).astype(float),.7)*1.3,0,1)*(~white&~skin); b=b*(1-u[...,None])+INK*u[...,None]; shade=shade&~dot
    cloth=white|shade
    if cloth.any() and skin.any():
        dc,ds=edt(~cloth),edt(~skin); g=dc+ds; c=(g<=6.5)&(np.abs(dc-ds)<=1.2); l,n=nd.label(c,np.ones((3,3)))
        if n:
            L=np.r_[0,[np.hypot(o[0].stop-o[0].start,o[1].stop-o[1].start) for o in nd.find_objects(l)]]; w=np.interp(g,(3,6),(WIDE,3.))*np.interp(L[l],(6,16),(0,1))      # 引く幅: 線がなければWIDE、もとの線が太いほど細くして、もとの線の中に隠す
            d,(iy,ix)=edt(~c,return_indices=True); w=nd.gaussian_filter(w[iy,ix],1.5)
            f=nd.gaussian_filter(np.clip(dc,0,12)-np.clip(ds,0,12)-np.clip(edt(cloth),0,12)+np.clip(edt(skin),0,12),1.5); al=(np.clip(w/2+.5-np.abs(f)/2,0,1)*(d<=WIDE/2+1.5)*(w>.5))[...,None]; b=b*(1-al)+INK*al
    k=b.max(2)<70; do=edt(~k); al=0; a[q]=b                                              # 細いすき間を埋める濃さ。幅が広いすき間ほど薄く、小さな点のようなすき間は薄く
    for r in (1.5,2.,2.3): al=al+(edt(do<=r)>r)/2
    al=np.where(k,0,np.minimum(al,1)); l,n=nd.label(al>0); al=al*np.interp(np.bincount(l.ravel()),(15,70),(0,1))[l]; F=np.zeros(a.shape[:2]); M=F.copy(); F[q]=al; M[q]=(edt(do<=3.2)>3.2)|k
    return a,F,M
def fill(a,F):
    k=a.max(2)<70; al=np.clip(nd.gaussian_filter(np.where(k,.5,F),.5)*1.3,0,1)*(nd.maximum_filter(F,3)>0)*np.minimum(1,nd.maximum_filter(F,3)); return a*(1-al[...,None])+INK*al[...,None]
rd=lambda p:np.array(Image.open(p).convert('RGB')).astype(float)
def run(job):
    src,dst,skip=job; r0=o0=None; n=0
    for i,(p,t) in enumerate(zip(src,dst)):
        r=rd(p); o,F,M=finish(r); cut=r0 is None or np.abs(r-r0).max(2).mean()>=20             # カットの切れ目では引き継がない
        if not cut: v=.15+np.clip(nd.uniform_filter((np.abs(r-r0).max(2)>30).astype(float),41)*5-.4,0,.85); F=(F0+np.clip(F-F0,-v,v))*(M>0)                                  # すき間の埋めは、少しずつ濃く・薄くする。まわりが速く動いている所ほどすぐ変える
        o=fill(o,F); F0=F
        if not cut:
            still=nd.gaussian_filter((nd.maximum_filter(np.abs(r-r0).max(2),5)<30).astype(float),1.)[...,None]; e=o0+np.clip(o-o0,-STEP,STEP); o=o*(1-still)+e*still
        r0,o0=r,o; n+=np.abs(o-r).max(2).__gt__(70).sum()*(i>=skip)
        if i>=skip: Image.fromarray(o.round().clip(0,255).astype(np.uint8)).save(t,compress_level=1)
    return n
if __name__=='__main__':
    D=sys.argv[1].rstrip('/'); P=sorted(glob.glob(D+'/*.png')); T=[p+'.tmp.png' for p in P]; J=[(P[max(s-12,0):s+RUN],T[max(s-12,0):s+RUN],min(s,12)) for s in range(0,len(P),RUN)]      # 12コマ前から始めて、区切りをつなげる
    with ProcessPoolExecutor(12) as ex: n=sum(ex.map(run,J))
    for t,p in zip(T,P): os.replace(t,p)
    print(f'輪郭線の仕上げ {len(P)}コマ  1コマ平均 {n/len(P):.0f}px')
