"""輪郭線の二重・かすれの検査。黒い線と線の間に挟まれた、細長いすき間を探す。
使い方: env/venv/bin/python scripts/91_line_check.py 動画.mp4 [一覧画像.png]   → すき間の多いコマと場所を表示し、画像に赤で示す"""
import sys,subprocess,numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as nd
W,H=map(int,subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',sys.argv[1]],capture_output=True,text=True).stdout.strip().split(',')) if len(sys.argv)>1 and sys.argv[1].endswith('.mp4') else (1920,1080); GAP=5; LONG=28                                       # すき間の幅の上限(px)と、数える長さの下限(px)
def find(a):
    """a=1コマ(高さ,幅,3)。戻り値: [(長さ, x, y)], すき間の場所"""
    k=a.astype(int).max(2)<70; ys,xs=np.where(k)
    if not len(ys): return [],k&False
    y0,y1,x0,x1=max(ys.min()-9,0),ys.max()+10,max(xs.min()-9,0),xs.max()+10; b=k[y0:y1,x0:x1]
    r=GAP/2; g=np.mgrid[-3:4,-3:4]; c=nd.binary_dilation(b,(g**2).sum(0)<=r*r+.5); c=nd.binary_erosion(c,(g**2).sum(0)<=r*r+.5,border_value=1); s=c&~b
    l,n=nd.label(s,np.ones((3,3))); out=[]; m=np.zeros_like(k)
    for i,o in enumerate(nd.find_objects(l),1):
        h,w=o[0].stop-o[0].start,o[1].stop-o[1].start; L=np.hypot(h,w)
        if L<LONG: continue
        q=l[o]==i; A=q.sum()
        if A/L>GAP or A/L<.8: continue
        out.append((int(L),int(x0+o[1].start+w//2),int(y0+o[0].start+h//2))); m[y0:y1,x0:x1][o]|=q
    return out,m
def part(a):
    p,s,n=a; b=subprocess.run(['ffmpeg','-v','error','-ss',str(s/30),'-i',p,'-frames:v',str(n),'-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True).stdout
    return [(s+i+1,find(f)[0]) for i,f in enumerate(np.frombuffer(b,np.uint8).reshape(-1,H,W,3))]
if __name__=='__main__':
    p=sys.argv[1]; N=int(subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=nb_frames','-of','csv=p=0',p],capture_output=True,text=True).stdout)
    with ProcessPoolExecutor(6) as ex: R=sorted(sum(ex.map(part,[(p,s,min(30,N-s)) for s in range(0,N,30)]),[]))
    t=np.array([sum(x[0] for x in r) for _,r in R]); print(f'二重線の検査 {p}  1コマ平均 {t.mean():.0f}px  最大 {t.max()}px')
    for s in range(0,N,30): i=s+int(t[s:s+30].argmax()); print(f'  {s//30}秒台 平均{t[s:s+30].mean():4.0f} 最大のコマ{i+1}',sorted(R[i][1],reverse=True)[:4])
    if len(sys.argv)>2:
        from PIL import Image
        I=[]
        for s in range(0,N,max(N//9,1)):
            i=s+int(t[s:s+N//9].argmax()); b=subprocess.run(['ffmpeg','-v','error','-ss',str(i/30),'-i',p,'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'],capture_output=True).stdout
            a=np.frombuffer(b,np.uint8).reshape(H,W,3).copy(); m=find(a)[1]; a[nd.binary_dilation(m,iterations=2)]=(0,255,0); ys,xs=np.where(np.abs(a.astype(int)-a[2,2]).sum(2)>90); I.append(Image.fromarray(a[ys.min():ys.max(),xs.min():xs.max()]))
        o=Image.new('RGB',(2100,2100))
        for i,m in enumerate(I[:9]): m.thumbnail((700,700)); o.paste(m,(i%3*700,i//3*700))
        o.save(sys.argv[2])
