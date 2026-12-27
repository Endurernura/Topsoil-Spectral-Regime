import os,sys,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold,StratifiedKFold,train_test_split
def freeze(name,d,mode):
    ids=d.POINT_ID.to_numpy(int)
    assert len(set(ids))==len(ids)
    bins=pd.qcut(d.OC_gkg.rank(method='first'),10,labels=False)
    if mode=='random':
        groups=next_groups=np.zeros(len(d),int)
        for k,(_,j) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(ids,bins)):groups[j]=k
    elif mode=='country':
        groups=np.zeros(len(d),int)
        for k,(_,j) in enumerate(GroupKFold(5).split(ids,groups=d.country)):groups[j]=k
    else:groups=KMeans(5,n_init=20,random_state=42).fit_predict(d[['x_laea','y_laea']])
    folds=[]
    for k in range(5):
        t=np.where(groups==k)[0]
        a=np.where(groups!=k)[0]
        if mode=='random':f,v=train_test_split(a,test_size=.15,random_state=42+k,stratify=pd.qcut(d.iloc[a].OC_gkg.rank(method='first'),10,labels=False))
        else:
            v=a[groups[a]==(k+1)%5];f=a[groups[a]!=(k+1)%5]
        assert min(map(len,[f,v,t])) and len(set(np.concatenate([f,v,t])))==len(ids)
        if mode=='country':assert sum(d.iloc[i].country.nunique() for i in [f,v,t])==d.country.nunique()
        folds.append({s:ids[j].tolist() for s,j in zip(['fit','val','test'],[f,v,t])})
    assert sorted(sum([r['test'] for r in folds],[]))==sorted(ids)

    return folds

def kssl(d,mode):
    """Return the ordered KSSL partitions using the original cohort row order."""
    uuid='id.layer_uuid_txt'
    assert d[uuid].is_unique and d[uuid].notna().all()
    if mode=='state':
        assert d.region.notna().all()
        mp={};loads=[0]*5
        for region,count in sorted(d.region.value_counts().items(),key=lambda z:(-z[1],z[0])):
            i=int(np.argmin(loads));mp[region]=i;loads[i]+=count
        test=d.region.map(mp).to_numpy()
    elif mode=='random':
        test=np.random.default_rng(42).permutation(len(d))%5
    else:raise ValueError(mode)
    return [{r:sorted(d.loc[mask,uuid]) for r,mask in [('fit',(test!=k)&(test!=(k+1)%5)),('val',test==(k+1)%5),('test',test==k)]} for k in range(5)]

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('dataset',choices=['lucas','kssl'])
    a.add_argument('mode',choices=['country','state','spatial','random'])
    a.add_argument('cohort_csv');a.add_argument('output')
    args=a.parse_args()
    d=pd.read_csv(args.cohort_csv)
    if args.dataset=='lucas':
        if args.mode=='state':a.error('Choose country, spatial or random for LUCAS')
        parts=freeze('cohort',d,args.mode)
    else:parts=kssl(d,args.mode)
    with open(args.output,'x') as f:json.dump(parts,f)
