"""回転動画の各フレームから、青背景を抜いたRGBA画像を作る。"""
import cv2, numpy as np, glob, os
from multiprocessing import Pool

def work(f):
    cv2.setNumThreads(1)
    im = cv2.imread(f).astype(np.float32)
    bg = np.median(np.concatenate([im[:30].reshape(-1,3), im[:, :8].reshape(-1,3)]), 0)
    # 青背景の「青さ」(B-R)を基準にアルファを推定する
    blue = np.clip((im[...,0]-im[...,2]) / (bg[0]-bg[2]), 0, 1)
    near = np.linalg.norm(im-bg, axis=2) < 60
    a = 1-np.clip((blue-0.25)/0.6, 0, 1)
    a[near] = 0
    # 青緑の帯は内部にあるので不透明に戻す
    b,g,r = im[...,0],im[...,1],im[...,2]
    teal = (r<60)&(g>80)&(b<175)
    a[teal] = 1
    m = (a>0.5).astype(np.uint8)
    n,l,s,_ = cv2.connectedComponentsWithStats(m)
    k = 1+s[1:,4].argmax()
    a[cv2.dilate((l==k).astype(np.uint8), np.ones((3,3)))==0] = 0
    A = a[...,None]
    c = np.where(A>0.05, (im-(1-A)*bg)/np.maximum(A,0.05), 0)
    cv2.imwrite('ref/rgba/'+os.path.basename(f), np.dstack([np.clip(c,0,255), a*255]).astype(np.uint8))

if __name__ == '__main__':
    # 他のジョブの邪魔をしないよう8並列に抑える
    with Pool(8) as p:
        p.map(work, sorted(glob.glob('ref/frames/*.png')))
