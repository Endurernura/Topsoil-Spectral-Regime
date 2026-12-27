import os,sys,time,json,copy,hashlib
from pathlib import Path
model,tag,split,fold=sys.argv[1:]
assert model in ('RF','XGBoost','PLSR') and int(fold) in range(5)
device='CPU';num='_'.join(sys.argv[1:]);threads=2
job=['LUCAS',device,model,tag,split,int(fold),42+int(fold)]
import numpy as np,pandas as pd
_,_,model,tag,split,k,seed=job
out=Path('results')/(device+num)
out.parent.mkdir(exist_ok=True)
out.mkdir()
t=time.time()
source15=split.startswith('l15') or split=='15to09'
target15=split.startswith('l15') or split=='09to15'
def data(use15):
    meta=np.load('m15.npz' if use15 else 'meta.npz')
    return pd.Index(meta['ids']),meta['y'],np.load(''+tag+('15' if use15 else '')+'.npy',mmap_mode='r')
idx,y,x=data(source15)
parts=json.load(open(''+('paired_random5' if 'to' in split else split)+'.json'))[k]
a,b=[idx.get_indexer(parts[s]) for s in ['fit','val']]
assert min(np.r_[a,b])>=0
mu,sd=x[a].mean(0,dtype='float64').astype('f'),x[a].std(0,dtype='float64').astype('f').clip(1e-8)
m,s=y[a].mean(),y[a].std()
def X(j):return (x[j]-mu)/sd
np.savez(out/'scale.npz',mu=mu,sd=sd,m=m,s=s)
Y=(y[a]-m)/s
V=(y[b]-m)/s
best=float('inf')
if device=='CPU':
    import joblib
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import RandomForestRegressor
    if model=='XGBoost':from xgboost import XGBRegressor
    A,B=X(a),X(b)
    if model=='PLSR':
        from sklearn.model_selection import KFold,LeaveOneGroupOut
        if 'random' in split or 'to' in split:
            blocks=KFold(4,shuffle=True,random_state=seed).split(a)
        else:
            g={pid:i for i,r in enumerate(json.load(open(''+split+'.json'))) for pid in r['test']}
            blocks=LeaveOneGroupOut().split(a,groups=[g[idx[j]] for j in a])
        grid=[4,8,12,16,24,32]
        errors=[]
        for u,v in blocks:
            f,h=a[u],a[v]
            center=x[f].mean(0,dtype='float64')
            scale=x[f].std(0,dtype='float64').clip(1e-8)
            train=(x[f]-center)/scale
            valid=(x[h]-center)/scale
            ym,ys=y[f].mean(),y[f].std()
            pl=PLSRegression(n_components=max(grid),scale=False).fit(train,(y[f]-ym)/ys)
            vals=[]
            for q in grid:
                w=pl.x_weights_[:,:q]
                rot=w@np.linalg.pinv(pl.x_loadings_[:,:q].T@w)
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
        est=(PLSRegression(n_components=q,scale=False) if model=='PLSR' else
             RandomForestRegressor(n_estimators=300,max_depth=q,max_features='sqrt',n_jobs=threads,random_state=seed) if model=='RF' else
             XGBRegressor(n_estimators=300,max_depth=q,tree_method='hist',max_bin=32,max_cached_hist_node=64,learning_rate=.05,n_jobs=threads,random_state=seed,device='cpu'))
        print('candidate',num,q,time.ctime(),flush=True)
        est.fit(A,Y)
        score=np.mean((est.predict(B).reshape(-1)-V)**2)
        scores[q]=float(score)
        if score<best:best,choice,selected=score,q,est
    (out/'validation.json').write_text(json.dumps(scores))
    joblib.dump(selected,out/'best.joblib',compress=2)
    if target15!=source15:idx,y,x=data(target15)
    c=idx.get_indexer(parts['test'])
    assert min(c)>=0
    pred=selected.predict(X(c)).reshape(-1)
assert pred.shape==(len(c),) and np.isfinite(pred).all()
np.savez(out/'oof.npz',POINT_ID=idx.to_numpy()[c],actual=y[c],prediction=pred*s+m)
(out/'done.json').write_text(json.dumps(dict(job=job,choice=choice,validation_mse=float(best),seconds=time.time()-t)))
