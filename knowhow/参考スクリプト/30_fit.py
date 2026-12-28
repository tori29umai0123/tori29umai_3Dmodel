"""寸法表の数値を、全角度のシルエットと色クラスの差分が減るように微調整する(AI生成ではなく数値の当てはめ)。
使い方: 30_fit.py [周回数]
"""
import sys,json,importlib,os
os.environ['NUMBA_NUM_THREADS']='1'
import numpy as np, cv2
sys.path.insert(0,'scripts')
M=importlib.import_module('10_model'); C=importlib.import_module('20_check')
from raster import raster
from multiprocessing import Pool
S=.5; W,H=450,640
GR=dict(ARM=(['arm_R','arm_L'],lambda:M.mesh(M.f_arm,(-384,316,-134),(-90,690,92),4),True),
        LEG=(['leg_R','leg_L'],lambda:M.mesh(M.f_leg,(-178,730,-118),(0,1168,100),4),True),
        TORSO=(['torso'],lambda:M.mesh(M.f_torso,(-176,283,-156),(176,672,156),4),False),
        HOOD=(['hood'],lambda:M.mesh(M.f_hood,(-164,100,-146),(164,362,42),4),False))
Y=[(int(k),v) for k,v in json.load(open('work/yaw.json')).items()]
REF=[cv2.resize(C.refcls(f)[1].astype(np.int16),(W,H),interpolation=cv2.INTER_NEAREST) for f,_ in Y]
def draw(V,F,m,a):
    yaw,du=a
    c,n=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    return raster(np.c_[(V[:,0]*c-V[:,2]*n+450.0137+du)*S,V[:,1]*S+.0171,V[:,0]*n+V[:,2]*c],F,m,W,H,True)
def geo(names,data):
    V=[];F=[];K=[];o=0
    for k in names:
        v,f,m,l,n=data[k]
        V.append(v);F.append(f+o);K.append(m);o+=len(v)
        if l:
            a,b=l if isinstance(l,tuple) else (v+n*l,f[:,::-1]); V.append(a);F.append(b+o);K.append(np.full(len(b),6));o+=len(a)
    return np.concatenate(V),np.concatenate(F).astype(np.int32),np.concatenate(K).astype(np.int32)
ST=None
def setup(g):
    global ST
    z=np.load('work/model.npz'); d={}
    for k in {q.split('|')[0] for q in z.files}: d[k]=(z[k+'|V'],z[k+'|F'],z[k+'|M'],(z[k+'|HV'],z[k+'|HF']) if z[k+'|L']>0 else 0,0)
    ST=(g,[draw(*geo([k for k in d if k not in GR[g][0] and k!='ink'],d),y) for _,y in Y])
def score(tab):
    g,bg=ST; M.TAB[g][:]=[tuple(x) for x in tab]; V,F=GR[g][1](); F=M.orient(V,F); L=[(V,F)]
    if GR[g][2]: v,f=M.mirror(V,F); L.append((v,M.orient(v,f)))
    data={i:(v,f,np.full(len(f),1 if g=='HOOD' else 0),M.LINE,M.normals(v,f)) for i,(v,f) in enumerate(L)}
    G=geo(list(data),data); t=0
    for (z0,c0),k,(_,y) in zip(bg,REF,Y):
        z,c=draw(*G,y); c=np.where(z>z0,c,c0); c=np.where(c>=0,C.CLS[np.maximum(c,0)],-1); a,b=c>=0,k>=0
        t+=(a&b).sum()/(a|b).sum()-.5*(a&b&(c!=k)&(c!=5)&(k!=5)).sum()/b.sum()
    T=np.array(tab,float); return t/len(Y)-2e-6*(np.diff(T[:,1:],2,axis=0)**2).mean()
# 腕輪・足輪の下など、参照から直接見えない行は動かさない
ROWS=dict(ARM=(340,565),LEG=(790,1005),TORSO=(430,600),HOOD=(100,310)); LIM=12
def main(g,n):
    if 1:
        t=np.array(M.TAB[g],float); t0=t.copy()
        with Pool(3,setup,(g,)) as p:
            s=p.map(score,[t])[0]; s0=s; h=4.
            for it in range(n):
                J=[(i,j,d) for i in range(len(t)) if ROWS[g][0]<=t[i,0]<=ROWS[g][1] for j in range(2 if g=='HOOD' else 1,t.shape[1]) for d in (-h,h) if abs(t[i,j]+d-t0[i,j])<=LIM]
                q=[]
                for i,j,d in J:
                    a=t.copy();a[i,j]+=d
                    if g=='HOOD': a[i,1]=-a[i,2]
                    q.append(a)
                e=np.array(p.map(score,q))-s; D=np.zeros_like(t)
                for (i,j,d),v in sorted(zip(J,e),key=lambda x:x[1]):
                    if v>2e-5: D[i,j]=d
                if g=='HOOD': D[:,1]=-D[:,2]
                c=[t+D*k for k in (1,.6,.3)]; e=p.map(score,c); b=int(np.argmax(e))
                if e[b]>s+1e-5: t,s=c[b],e[b]
                else: h/=2
        print(g,'%.4f -> %.4f'%(s0,s),'最大変更 %.1fpx'%np.abs(t-t0).max(),flush=True); return g,np.round(t,1).tolist()
if __name__=='__main__':
    # 4部位を同時に処理する(合計12プロセス。他ジョブ用にCPUを残す)
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    if len(sys.argv)>2:
        g,t=main(sys.argv[2],int(sys.argv[1])); json.dump(t,open(f'work/fit_{g}.json','w'))
    else:
        n=sys.argv[1] if len(sys.argv)>1 else '3'
        ps=[subprocess.Popen([sys.executable,__file__,n,g]) for g in GR]
        if any([p.wait() for p in ps]): sys.exit('調整に失敗')
        json.dump({g:json.load(open(f'work/fit_{g}.json')) for g in GR},open('work/fit.json','w'))
