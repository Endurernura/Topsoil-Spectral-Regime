from engine import *
from texture import Texture
from torch.utils.data import TensorDataset
from functools import lru_cache
torch._dynamo.config.recompile_limit=40
@lru_cache(None)
def rawdata(yr,tag):
 if yr:
  d=np.load('m15.npz');tt=np.load('tex15.npy')
 else:d=meta;tt=tex
 return d['ids'],d['y'],tt,data(tag+('15' if yr else ''))
def scene(a):
 return 'l09_mineral_'+a+'5' if a in ('random','spatial','country') else a
def inputs(a,k,tag):
 name=scene(a)
 p=json.load(open(('paired_random5' if 'to' in a else name)+'.json'))[k]
 res=[]
 for role in ['fit','val','test']:
  yr=a.startswith('l15') or (a=='15to09' and role!='test') or (a=='09to15' and role=='test')
  ids0,y0,t0,x0=rawdata(yr,tag)
  ii=np.searchsorted(ids0,p[role])
  assert ids0[ii].tolist()==p[role]
  res.append((ids0[ii],y0[ii],t0[ii],x0[ii]))
 return res
def texdir(a,k):
 paths=[Path('results')/f'tex{both}_{a}_{k}' for both in (0,1)]
 return min(paths,key=lambda f:min(json.load(open(f/'done.json'))['hist']))
def ext_tex(a,k):
 out=Path('results')/f'tex0_{a}_{k}'
 if (out/'done.json').exists():return
 out.mkdir(exist_ok=True);t0=time.time()
 rows=inputs(a,k,'raw')
 A,B,C=[r[3] for r in rows]
 mu=A.mean(0,dtype='float64').astype('f');sd=A.std(0,dtype='float64').astype('f').clip(1e-8)
 ai,bi=[np.isfinite(q[2]).all(1) for q in rows[:2]]
 x=[gpu((q[3]-mu)/sd).unsqueeze(1) for q in rows]
 F=x[0][ai];T=gpu(rows[0][2][ai]);U=gpu(rows[1][2][bi])
 torch.manual_seed(42+k);net=Texture(0);optimizer=opt(net);sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,100)
 @torch.no_grad()
 def infer(h):
  net.eval();return torch.cat([net(s) for s in h.split(256)])
 best=np.inf;hist=[]
 for e in range(100):
  net.train()
  for ix in torch.randperm(len(F),device='cuda').split(256):
   optimizer.zero_grad(set_to_none=True);loss=(net(F[ix])-T[ix]).square().mean();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
  sched.step();val=float((infer(x[1][bi])-U).square().mean());hist.append(val)
  if val<best:best,choice,state=val,e,copy.deepcopy(net.state_dict())
  if e-choice>=20:break
 net.load_state_dict(state);torch.save(state,out/'best.pt')
 z=[infer(t).cpu().numpy() for t in x]
 np.savez(out/'all.npz',A=z[0],B=z[1],C=z[2],mu=mu,sd=sd)
 record(out,slice(0,0),np.array([]),choice+1,hist,t0) if False else None
 np.savez(out/'oof.npz',POINT_ID=rows[2][0],prediction=z[2],actual=rows[2][2])
 (out/'done.json').write_text(json.dumps(dict(choice=choice+1,hist=hist,fit_n=int(ai.sum()),val_n=int(bi.sum()))))
 print('done',out,time.time()-t0,flush=True)
def gettex(a,k,rows):
 if scene(a).startswith('l09_mineral'):
  f=texdir(a,k);z=np.load(f/'all.npz')['z']
  return [z[np.searchsorted(ids,r[0])] for r in rows]
 f=Path('results')/f'tex0_{a}_{k}'
 z=np.load(f/'all.npz')
 return [z[n] for n in 'ABC']
ext=['l15_lt120_country5','l15_lt120_spatial5','l09_all_country5','09to15','15to09']
