import json,sys,os,math,random
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.')
import evalcand as E
R=json.load(open('./ranges.json')); order=R['order']; rng=R['range']
LO=np.array([rng[k][0] for k in order]); HI=np.array([rng[k][1] for k in order])
TGT=np.array([950.0,1626.0,2542.0]); W=np.array([1.0,1.0,0.5])
def score(F):
    if any(not np.isfinite(x) for x in F): return 1e9
    st=12*np.log2(np.array(F)/TGT)
    return float((W*st**2).sum()**0.5)
def evaluate(x):
    tr=np.clip(np.array(x),LO,HI)
    try:
        y=E.synth(tr,dur=0.35)
        rms=float(np.sqrt((y**2).mean()))
        if rms<0.005: return (1e9,None,rms)
        F=E.fmt(y)
        return (score(F),F,rms)
    except Exception:
        return (1e9,None,0.0)
def lhs(n,seed):
    rnd=np.random.RandomState(seed)
    u=(np.arange(n)[:,None]+rnd.rand(n,19))/n
    for j in range(19): u[:,j]=rnd.permutation(u[:,j])
    return LO+(HI-LO)*u
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='rand':
        n=int(sys.argv[2]); seed=int(sys.argv[3]); X=lhs(n,seed)
        with Pool(2) as p: res=p.map(evaluate,X,chunksize=4)
        out=sorted([(r[0],X[i].tolist(),r[1],r[2]) for i,r in enumerate(res)])[:20]
        json.dump(out,open(f'./out/search_rand_{seed}.json','w'))
        for s,x,F,rms in out[:5]: print(round(s,2),[round(f) for f in F] if F else None,[round(v,2) for v in x[:6]],flush=True)
    elif mode=='local':
        best=json.load(open(sys.argv[2])); n=int(sys.argv[3]); seed=int(sys.argv[4])
        rnd=np.random.RandomState(seed); base=np.array(best[0][1])
        X=[]
        for i in range(n):
            step=(HI-LO)*0.06*(1.0 if i<n//2 else 0.3)
            X.append(np.clip(base+rnd.randn(19)*step,LO,HI))
        with Pool(2) as p: res=p.map(evaluate,X,chunksize=4)
        out=sorted([(r[0],X[i].tolist(),r[1],r[2]) for i,r in enumerate(res)])[:20]
        json.dump(out,open(f'./out/search_loc_{seed}.json','w'))
        for s,x,F,rms in out[:5]: print(round(s,2),[round(f) for f in F] if F else None,flush=True)
