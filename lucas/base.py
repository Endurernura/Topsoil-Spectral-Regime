import numpy as np,os,json,time,hashlib
from pathlib import Path
meta=np.load('meta.npz');y=meta['y'];ids=meta['ids'];tex=meta['tex']
index={int(x):j for j,x in enumerate(ids)}
def part(a,k):
 r=json.load(open('l09_mineral_'+a+'5.json'))[k]
 return tuple(np.asarray([index[i] for i in r[q]]) for q in ['fit','val','test'])
def data(tag):
 f=Path(tag+'.npy')
 if not f.is_file():raise FileNotFoundError(f)
 with open(f,'rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==json.load(open('hash.json'))[f.name]
 return np.load(f,mmap_mode='r')
def prep(x,a,b,c,method):
 mu=x[a].mean(0,dtype='float64').astype('f');sd=x[a].std(0,dtype='float64').astype('f').clip(1e-8)
 z=np.log1p(y) if method.startswith('log') else y
 m=z[a].mean();s=z[a].std()
 g=np.minimum(np.rint(tex[a,0]*100).astype(int)//10,9)
 freq=np.bincount(g,minlength=10)
 w=(len(g)/10/freq[g]).astype('f') if method=='weight' else np.ones(len(g),'f')
 return [(x[i]-mu)/sd for i in [a,b,c]],(z[a]-m)/s,w,g,m,s,mu,sd
def record(d,c,z,best,hist,t0):
 assert np.isfinite(z).all()
 np.savez(d/'oof.npz',POINT_ID=ids[c],actual=y[c],prediction=z)
 (d/'info.tmp').write_text(json.dumps(dict(choice=int(best),hist=hist,seconds=time.time()-t0)))
 (d/'info.tmp').replace(d/'done.json')
 print('done',d,round(time.time()-t0),flush=True)
