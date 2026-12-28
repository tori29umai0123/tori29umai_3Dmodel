"""線画の絵の仕上げ: env/venv/bin/python scripts/105_specks.py 線画のフォルダ(上書きする)
・102番が2倍で描いた `###_2x.png` を半分に縮めて `###.png` にし、2倍の絵は消す
・周りに何もない小さな点を消す(膝の裏などに隠れた描き込みの線が、数pxだけのぞいた物)
・並んだ線の間に残った、点線のような細いすき間を黒で埋める(コマごとに開いたり閉じたりして、ちらついて見える)
形をつくっている線には触らない"""
import sys,os,glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as nd
from PIL import Image
AREA=30                                                                                  # これ以下の広さ(px)の離れ小島を消す
SLIT=(1.6,160,14)                                                                        # すき間を埋める条件: 中心から線までの距離(px)がこれ以下で、広さがこれ以下。または、広さが3つ目の値以下の小穴
def go(p):
    big=p.endswith('_2x.png'); m=Image.open(p).convert('RGB'); q0=p
    if big: m=m.reduce(2); p=p[:-7]+'.png'
    a=np.array(m); g,n=nd.label(a.min(2)<250,np.ones((3,3))); s=np.bincount(g.ravel()); m=(s<=AREA)[g]&(g>0); k=int((s[1:]<=AREA).sum()); a[m]=255
    w=a[...,0]>110; g,n=nd.label(w); s=np.bincount(g.ravel(),minlength=n+1); d=nd.maximum(nd.distance_transform_edt(w),g,np.arange(n+1)); q=((d<=SLIT[0])&(s<=SLIT[1]))|(s<=SLIT[2]); q[0]=False; h=int(q.sum())
    if h: z=nd.binary_dilation(q[g],np.ones((3,3)))&(~w|q[g]); a[z]=0
    if big or k or h: Image.fromarray(a).save(p,compress_level=1)
    if big: os.remove(q0)
    return k,h
if __name__=='__main__':
    F=sorted(glob.glob(sys.argv[1]+'/[0-9]*.png'))
    with ProcessPoolExecutor(8) as ex: r=np.array(list(ex.map(go,F,chunksize=8)))
    print('点を消した数',r[:,0].sum(),'埋めたすき間',r[:,1].sum(),'コマ',int((r.sum(1)>0).sum()),'/',len(r))
