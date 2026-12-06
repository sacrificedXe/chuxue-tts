import numpy as np, glob, json, os, sys
out=sys.argv[1] if len(sys.argv)>1 else 'out'
ps=[];ms=[]
for f in sorted(glob.glob(os.path.join(out,'shard_*.npz'))):
    d=np.load(f); ps.append(d['params']); ms.append(d['mels'])
P=np.concatenate(ps); M=np.concatenate(ms)
np.save(os.path.join(out,'params.npy'),P); np.save(os.path.join(out,'mels.npy'),M)
meta={'n':int(len(P)),'shards':len(ps),'f0_range':[float(P[:,19].min()),float(P[:,19].max())] if len(P) else []}
json.dump(meta,open(os.path.join(out,'meta.json'),'w'),indent=1)
print(meta)
