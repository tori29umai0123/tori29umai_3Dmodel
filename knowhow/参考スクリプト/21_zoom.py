"""顔まわりの拡大比較(上=参照、下=モデル)。使い方: 21_zoom.py 出力 [y0 y1 x0 x1]"""
import sys,json,cv2,numpy as np
sys.path.insert(0,'scripts'); import importlib; C=importlib.import_module('20_check')
o=sys.argv[1]; b=[int(v) for v in sys.argv[2:6]] or [30,420,280,620]
G=C.load(); Y=json.load(open('work/yaw.json')); T=[];U=[]
for f in sys.argv[6].split(',') if len(sys.argv)>6 else ('1','25','49','73','217'):
    r=C.refcls(int(f))[0]; a=r[...,3:]/255.; T.append(cv2.resize((r[...,:3]*a+255*(1-a))[b[0]:b[1],b[2]:b[3]],None,fx=1.4,fy=1.4))
    c=C.render(G,Y[f][0],3,Y[f][1]); im=np.full(c.shape+(3,),255.); im[c>=0]=C.RGB[c[c>=0]][:,::-1]
    U.append(cv2.resize(im[b[0]*3:b[1]*3,b[2]*3:b[3]*3],T[-1].shape[1::-1],interpolation=cv2.INTER_AREA))
cv2.imwrite(o,np.vstack([np.hstack(T),np.hstack(U)]))
