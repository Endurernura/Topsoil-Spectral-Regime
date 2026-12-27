import os,sys,time,hashlib,json,itertools,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
R=Path(__file__).resolve().parent
os.chdir(R)
P=R.parents[3]
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
import pandas as pd,numpy as np
from threadpoolctl import threadpool_limits
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold,LeaveOneGroupOut
from xgboost import XGBRegressor
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def jobs(large=False):
 return [(n,b,s,t,m,k) for n,b in ([('mir','mir')] if large else [('visnir','visnir'),('pair','visnir'),('pair','mir')]) for s in (['state'] if large else ['state','random']) for t in (['standard'] if large else ['standard','raw']) for k in range(5) for m in ['XGBoost','RF','PLSR']]
def run(job):
 n,band,split,tag,model,k=job;seed=42+k;threads=2
 out=Path('results')/'_'.join(map(str,job));out.mkdir(parents=True,exist_ok=True)
 if (out/'done.json').exists():return 'skip'
 t=time.time()
 d=pd.read_csv(n+'.csv');idx=pd.Index(d['id.layer_uuid_txt']);y=d.soc.to_numpy('f');x=np.load(f'{n}_{band}_{tag}.npy',mmap_mode='r')
 parts=json.load(open(f'{n}_{split}.json'))[k]
 a,b,c=[idx.get_indexer(parts[s]) for s in ['fit','val','test']]
 assert len(np.unique(np.r_[a,b,c]))==len(d) and min(np.r_[a,b,c])>=0
 if split=='state':assert sum(d.region.iloc[j].nunique() for j in (a,b,c))==d.region.nunique()
 mu,sd=x[a].mean(0,dtype='float64').astype('f'),x[a].std(0,dtype='float64').astype('f').clip(1e-8)
 m,s=y[a].mean(),y[a].std()
 def X(j):return (x[j]-mu)/sd
 np.savez(out/'scale.npz',mu=mu,sd=sd,m=m,s=s)
 Y=(y[a]-m)/s;V=(y[b]-m)/s
 best=float('inf')
 with threadpool_limits(1,user_api='blas'):
    A,B=X(a),X(b)
    if model=='PLSR':
        blocks=KFold(4,shuffle=True,random_state=seed).split(a) if split=='random' else LeaveOneGroupOut().split(a,groups=d.state.values[a])
        grid=[4,8,12,16,24,32];errors=[]
        for u,v in blocks:
            f,h=a[u],a[v]
            center=x[f].mean(0,dtype='float64');scale=x[f].std(0,dtype='float64').clip(1e-8)
            train=(x[f]-center)/scale;valid=(x[h]-center)/scale
            ym,ys=y[f].mean(),y[f].std()
            pl=PLSRegression(n_components=max(grid),scale=False).fit(train,(y[f]-ym)/ys)
            vals=[]
            for q in grid:
                w=pl.x_weights_[:,:q];rot=w@np.linalg.pinv(pl.x_loadings_[:,:q].T@w)
                beta=rot@pl.y_loadings_[:,:q].T
                est_y=((valid-pl._x_mean)@beta).ravel()+pl.intercept_[0]
                if not errors and k==0 and q in (4,32):
                    ref=PLSRegression(n_components=q,scale=False).fit(train,(y[f]-ym)/ys).predict(valid).ravel()
                    np.testing.assert_allclose(est_y,ref,atol=1e-7,rtol=1e-7)
                vals.append(float(np.mean((est_y*ys+ym-y[h])**2)))
            errors.append(vals)
        (out/'inner.json').write_text(json.dumps(dict(grid=grid,errors=errors)))
        grid=[grid[np.argmin(np.mean(errors,axis=0))]]
    else:grid=[6,12]
    scores={}
    for q in grid:
        est=(PLSRegression(n_components=q,scale=False) if model=='PLSR' else RandomForestRegressor(n_estimators=300,max_depth=q,max_features='sqrt',n_jobs=threads,random_state=seed) if model=='RF' else XGBRegressor(n_estimators=300,max_depth=q,tree_method='hist',max_bin=32,max_cached_hist_node=64,learning_rate=.05,n_jobs=threads,random_state=seed,device='cpu'))
        est.fit(A,Y);score=np.mean((est.predict(B).reshape(-1)-V)**2);scores[q]=float(score)
        if score<best:best,choice,selected=score,q,est
    joblib.dump(selected,out/'best.joblib',compress=1)
    pred=selected.predict(X(c)).ravel()*s+m
    val=selected.predict(B).ravel()*s+m
    assert np.isfinite(pred).all()
    for name,j,z in [('oof',c,pred),('val',b,val)]:np.savez(out/(name+'.npz'),uuid=idx[j].to_numpy(str),actual=y[j],prediction=z)
    files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='done.json'}
    (out/'done.json').write_text(json.dumps(dict(job=job,seed=seed,choice=choice,scores=scores,seconds=time.time()-t,files=files,freeze=sha('freeze.sha256'))))
 return str(job)
if __name__=='__main__':
 assert Path('freeze.sha256').exists()
 for line in Path('freeze.sha256').read_text().splitlines():
  h,f=line.split();assert sha(f)==h
 for large in [False,True]:
  batch=jobs(large);print('batch',len(batch),time.ctime())
  with ProcessPoolExecutor(max_workers=6) as pool:
   pending=[pool.submit(run,job) for job in batch]
   for i,t in enumerate(as_completed(pending)):
    try:print(i+1,time.ctime(),t.result(),flush=True)
    except Exception:traceback.print_exc()
  assert all((Path('results')/'_'.join(map(str,j))/'done.json').exists() for j in batch)
