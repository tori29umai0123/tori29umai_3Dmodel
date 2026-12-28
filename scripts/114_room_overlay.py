"""部屋の背景に、人物の色と線画を重ねる: env/venv/bin/python scripts/114_room_overlay.py 背景(b###.png) 色(c###.png) 線画(###.png) 出力先
色の絵の青い地を透明にして部屋を見せる。青がにじんだふちは、青を抜いてから重ねる"""
import sys,os,glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from colors import RGB
INK=np.array(RGB['ink'],float); BLUE=np.array((0,10,250.))
def go(j):
    b,c,l,o=j; g=lambda p,m:np.array(Image.open(p).convert(m)).astype(float); b,c,l=g(b,'RGB'),g(c,'RGB'),g(l,'L')[...,None]/255; k=np.clip((c[...,2]-np.maximum(c[...,0],c[...,1])-20)/215,0,1)[...,None]; a=1-k
    f=np.where(a>.02,(c-k*BLUE)/np.maximum(a,.02),0).clip(0,255); q=(f*a+b*k)*l+INK*(1-l); Image.fromarray(q.round().astype(np.uint8)).save(o,compress_level=1)
if __name__=='__main__':
    B,C,L,O=sys.argv[1:5]; os.makedirs(O,exist_ok=True); F=sorted(os.path.basename(p)[1:] for p in glob.glob(B+'/b*.png'))
    with ProcessPoolExecutor(8) as ex: list(ex.map(go,[(f'{B}/b{f}',f'{C}/c{f}',f'{L}/{f}',f'{O}/{f}') for f in F]))
    print('部屋と重ね合わせ',len(F),'コマ')
