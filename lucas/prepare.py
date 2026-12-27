from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from scipy.signal import savgol_filter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from splits import freeze
def save(name,d,mode):
    Path(name+'_'+mode+'5.json').write_text(json.dumps(freeze(name,d,mode)))
base=Path(sys.argv[1])
for year in ['2009','2015']:
    p=base/('LUCAS'+year)
    d=pd.read_csv(p/'features.csv')
    assert np.array_equal(d.POINT_ID,np.load(p/'point_ids.npy'))
    print(year,len(d),d.country.nunique(),d.OC_gkg.max(),d.sand_pct.count(),flush=True)
    assert not d[['country','OC_gkg','x_laea','y_laea']].isna().any().any()
    for name,q in ([('l09_mineral',d[d.mineral==1]),('l09_all',d)] if year=='2009' else [('l15_all',d),('l15_lt120',d[d.OC_gkg<120]),('l15_lt200',d[d.OC_gkg<200])]):
        print(name,len(q),q.country.nunique(),flush=True)
        for mode in ['random','country','spatial']:save(name,q,mode)
    x=np.load(p/'spectra.npy',mmap_mode='r')
    w=np.load(p/'wavelengths.npy')
    print(x.shape,x.min(),x.max(),(x<=0).sum(),np.unique(np.diff(w))[:5],flush=True)
    suffix='' if year=='2009' else '15'
    d.to_csv('labels'+suffix+'.csv',index=False)
    ids=d.POINT_ID.to_numpy('int64');y=d.OC_gkg.to_numpy('f')
    assert np.all(np.diff(ids)>0)
    tex=d[['sand_pct','clay_pct']].to_numpy('f')/100 if 'clay_pct' in d else np.full((len(ids),2),np.nan,'f')
    if suffix:
        np.savez('m15.npz',ids=ids,y=y);np.save('tex15.npy',tex)
    else:np.savez('meta.npz',ids=ids,y=y,tex=tex)
    for start in range(0,len(x),512):
        r=x[start:start+512].astype('float32')
        z=(r-r.mean(1,keepdims=True))/r.std(1,keepdims=True)
        def sg(a):return savgol_filter(a,15,2,deriv=1,delta=float(w[1]-w[0]),mode='interp')
        for tag,b in [('raw',r),('snv',z),('sg',sg(r)),('standard',sg(z)),('absorbance',-np.log10(np.maximum(r,1e-6)))]:
            assert np.isfinite(b).all()
            if not suffix or tag in ('raw','standard'):
                m=np.lib.format.open_memmap(tag+suffix+'.npy',mode='w+' if start==0 else 'r+',dtype='float32',shape=x.shape)
                m[start:start+len(r)]=b
                del m
p=base/'LUCAS2009_2015_revisit'
d=pd.read_csv(p/'features_2009.csv')
assert len(d)==14681 and np.array_equal(d.POINT_ID,pd.read_csv(p/'features_2015.csv').POINT_ID)
save('paired',d,'random')

Path('hash.json').write_text(json.dumps({f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for pat in ('*.npy','*.npz','*5.json') for f in Path().glob(pat)}))
