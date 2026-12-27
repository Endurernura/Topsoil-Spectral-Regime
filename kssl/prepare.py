import os,json,hashlib,numpy as np,pandas as pd
from pathlib import Path
from scipy.signal import savgol_filter
os.chdir(Path(__file__).parent)
P=Path('..');key='id.layer_local_c';uuid='id.layer_uuid_txt'
def sha(f):return hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()
def dump(n,v):Path(n+'.json').write_text(json.dumps(v,ensure_ascii=False),encoding='utf8')
s=pd.read_csv(P/'KSSL_soilsite.gz',low_memory=False).set_index(key)
sets={}
for n,counts in [('visnir',(3482,950,582,2672)),('pair',(3019,798,474,2335)),('mir',(9247,2006,1088,7125))]:
 d=pd.read_csv(P/f'KSSL_{n}_audit.csv');sets[n]=d
 assert (len(d),sum(d.sand>=65),sum(d.sand>80),sum(~d.county))==counts
 assert d.site.is_unique and d[uuid].is_unique and d[key].is_unique
 pt=s.loc[d[key]].reset_index()
 assert np.array_equal(pt[uuid],d[uuid]) and np.array_equal(pt['id.dataset.site_ascii_txt'],d.site)
 d['location']=pt['longitude.point_wgs84_dd'].round(5).astype(str)+','+pt['latitude.point_wgs84_dd'].round(5).astype(str)
 d.loc[d.county,'location']='site-'+d.site.astype(str)
 assert d.location.is_unique
 test=np.random.default_rng(42).permutation(len(d))%5
 for scheme in ['state','random']:
  if n=='mir' and scheme=='random':continue
  if scheme=='state':
   src=P/f'KSSL_{n}_diagnostic5.json'
   import sys
   sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
   from splits import kssl
   parts=kssl(d,'state')
  else:parts=[{r:sorted(d.loc[mask,uuid]) for r,mask in [('fit',(test!=k)&(test!=(k+1)%5)),('val',test==(k+1)%5),('test',test==k)]} for k in range(5)]
  assert sorted(sum([a['test'] for a in parts],[]))==sorted(d[uuid])
  mp={x:k for k,q in enumerate(parts) for x in q['test']};d[scheme]=d[uuid].map(mp)
  for k,q in enumerate(parts):
   assert set(q['fit']+q['val']+q['test'])==set(d[uuid]) and sum(map(len,q.values()))==len(d)
   assert set(q['val'])==set(parts[(k+1)%5]['test'])
  if scheme=='state':assert d.groupby('region').state.nunique().max()==1
  dump(n+'_'+scheme,parts)
 d.to_csv(n+'.csv',index=False)
v,p=sets['visnir'],sets['pair']
print('overlap',[(c,len(set(v[c])&set(p[c]))) for c in ['location','site',key,uuid]])
h=p.merge(v,on='location',suffixes=('_pair','_main'));h[h[uuid+'_pair']!=h[uuid+'_main']].to_csv('exceptions.csv',index=False)
print('diff',h.loc[h[uuid+'_pair']!=h[uuid+'_main'],['site_pair','site_main','top_pair','top_main','region_pair','region_main']])
for b in ['visnir','mir']:
 q=pd.read_csv(P/f'KSSL_{b}_qc.csv').query('ok').copy()
 if b=='visnir':q=q.sort_values(['scan.visnir.method.optics_any_txt','row'],ascending=[False,True])
 q=q.drop_duplicates('id').set_index('id')
 ids=set(sets[b][key])|set(p[key]);q=q.loc[sorted(ids)]
 path=P/f'KSSL_{b}.gz';cols=[k for k in pd.read_csv(path,nrows=0) if k.startswith('scan_'+b+'.')]
 assert len(cols)==(1076 if b=='visnir' else 1701)
 ii=pd.Index(q.row);x=np.full((len(q),len(cols)),np.nan,dtype='f')
 for u in pd.read_csv(path,usecols=[key,'id.sample_local_c']+cols,chunksize=1000,dtype={c:'float32' for c in cols}):
  pos=ii.get_indexer(u.index);m=pos>=0
  assert np.array_equal(q.index[pos[m]],u.loc[m,key])
  assert np.array_equal(q['id.sample_local_c'].values[pos[m]],u.loc[m,'id.sample_local_c'])
  x[pos[m]]=u.loc[m,cols].values
 assert np.isfinite(x).all()
 for n in [b,'pair']:
  d=sets[n];a=x[q.index.get_indexer(d[key])];assert len(a)==len(d)
  z=(a-a.mean(1,keepdims=True))/a.std(1,keepdims=True)
  for tag,y in [('raw',a),('standard',savgol_filter(z,15,2,deriv=1,delta=2,mode='interp'))]:
   assert np.isfinite(y).all();np.save(f'{n}_{b}_{tag}',y)
  t=q.loc[d[key]].reset_index();t.to_csv(f'{n}_{b}_scan.csv',index=False)
  if n=='pair':
   if b=='visnir':samples=t['id.sample_local_c'].values
   else:assert np.array_equal(samples,t['id.sample_local_c']) and len(set(samples))==3019
 print(b,'ready')
files=[*Path().glob('*.npy'),*Path().glob('*_scan.csv'),*Path().glob('*_state.json'),*Path().glob('*_random.json'),*[Path(k+'.csv') for k in sets]]
Path('freeze.sha256').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(files)))
print('frozen',sha('freeze.sha256'))
