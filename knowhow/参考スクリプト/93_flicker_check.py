"""線の仕上げ(92番)がちらつきを生んでいないかの検査: env/venv/bin/python scripts/93_flicker_check.py 仕上げ前のフォルダ 仕上げ後のフォルダ [一覧画像.png]
仕上げ前は前のコマから変わっていないのに、仕上げ後だけ変わった画素を数える"""
import sys,glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as nd
from PIL import Image
A,B=sys.argv[1:3]; N=len(glob.glob(A+'/*.png')); rd=lambda d,f:np.array(Image.open(f'{d}/{f:03d}.png').convert('RGB')).astype(np.int16)
def pop(a0,a1,b0,b1):
    still=nd.minimum_filter((np.abs(a1-a0).max(2)<30).astype(np.uint8),5)>0; return nd.binary_opening((np.abs(b1-b0).max(2)>70)&still,np.ones((2,2)))
def part(r):
    o=[]; a0,b0=rd(A,r[0]),rd(B,r[0])
    for f in r[1:]:
        a1,b1=rd(A,f),rd(B,f); m=pop(a0,a1,b0,b1) if np.abs(a1-a0).max(2).mean()<20 else np.zeros((2,2),bool); y,x=np.where(m); o.append((f,int(m.sum()),(int(np.median(x)),int(np.median(y))) if len(x) else None)); a0,b0=a1,b1
    return o
if __name__=='__main__':
    with ProcessPoolExecutor(8) as ex: R=sum(ex.map(part,[range(s,min(s+16,N+1)) for s in range(1,N,15)]),[])
    t=np.array([r[1] for r in R]); print(f'仕上げのちらつき {B}  1コマ平均 {t.mean():.0f}px  最大 {t.max()}px')
    top=sorted(R,key=lambda r:-r[1])[:8]; print('  多いコマ(コマ, px, 場所)',top)
    if len(sys.argv)>3:
        o=Image.new('RGB',(2400,1200))
        for i,(f,n,p) in enumerate(top):
            if not p: continue
            b0,b1=rd(B,f-1),rd(B,f); m=pop(rd(A,f-1),rd(A,f),b0,b1); c=b1.astype(np.uint8).copy(); c[m]=(0,255,0); x=min(max(p[0],150),1770); y=min(max(p[1],150),930); o.paste(Image.fromarray(c[y-150:y+150,x-150:x+150]).resize((600,600),3),(i%4*600,i//4*600))
        o.save(sys.argv[3])
