"""色だけの絵に、白黒の線画を重ねる: env/venv/bin/python scripts/104_overlay.py 色のフォルダ(c###.png) 線画のフォルダ(###.png) 出力先"""
import sys,os,glob,numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from colors import RGB
INK=np.array(RGB['ink'],float)
def go(j):
    c,l,o=j; a=np.array(Image.open(l).convert('L'))[...,None]/255.; Image.fromarray((np.array(Image.open(c).convert('RGB'))*a+INK*(1-a)).round().astype(np.uint8)).save(o,compress_level=1)
if __name__=='__main__':
    C,L,O=sys.argv[1:4]; os.makedirs(O,exist_ok=True); F=sorted(os.path.basename(p) for p in glob.glob(L+'/*.png'))
    with ProcessPoolExecutor(8) as ex: list(ex.map(go,[(f'{C}/c{f}',f'{L}/{f}',f'{O}/{f}') for f in F]))
    print('重ね合わせ',len(F),'コマ')
