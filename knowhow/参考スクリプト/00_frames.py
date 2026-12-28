"""動画のフレームを、寸法表と同じ単位(全高1211px、中心x=450)の900x1280に揃えて書き出す。
使い方: 00_frames.py 元フレームのフォルダ"""
import cv2,numpy as np,glob,sys,os
from multiprocessing import Pool
K=1211/1051; W,H=900,1280
def w(f):
    cv2.setNumThreads(1); im=cv2.imread(f); bg=np.median(im[:20].reshape(-1,3),0)
    A=np.array([[K,0,450-360*K],[0,K,38-124*K]])
    cv2.imwrite('ref/frames/'+os.path.basename(f),cv2.warpAffine(im,A,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(bg)))
if __name__=='__main__':
    with Pool(8) as p: p.map(w,sorted(glob.glob(sys.argv[1]+'/*.png')))
