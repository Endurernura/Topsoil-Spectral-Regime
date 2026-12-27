import os,json,sys,time,hashlib,csv,copy,gc
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2')
import numpy as np,torch
from torch import nn
torch.set_num_threads(1)
torch._dynamo.config.recompile_limit=64
torch.backends.mha.set_fastpath_enabled(False)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
def cnn():
 return nn.Sequential(nn.Unflatten(1,(1,width)),nn.Conv1d(1,32,15,4,7),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(4),nn.Conv1d(32,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1),nn.Flatten(0))
def opt(net):
 net.cuda()
 net.compile(backend='inductor',dynamic=None)
 return torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
def gpu(x):return torch.as_tensor(x,device='cuda')
class MLP(nn.Module):
 def __init__(self):
  super().__init__();self.model=nn.Sequential(nn.Linear(width,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,128),nn.GELU(),nn.Linear(128,1))
 def forward(self,x):return self.model(x).flatten()
class SpectralTransformer(nn.Module):
 def __init__(self):
  super().__init__()
  self.patch=nn.Linear(84,64)
  self.position=nn.Parameter(torch.randn(1,(width+83)//84,64)*.02)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.norm=nn.LayerNorm(64);self.head=nn.Linear(64,1)
 def forward(self,x):
  h=self.patch(nn.functional.pad(x,(0,(-width)%84)).reshape(x.shape[0],-1,84))+self.position
  return self.head(self.norm(self.blocks(h)).mean(1)).flatten()
class CNNMoME(nn.Module):
 def __init__(self):
  super().__init__()
  net=cnn();self.features=nn.Sequential(*list(net.children())[:9])
  head=nn.Sequential(*list(net.children())[9:])
  self.experts=nn.ModuleList([head,copy.deepcopy(head),copy.deepcopy(head)])
  self.gate=nn.Linear(2,3)
 def forward(self,u):
  h=self.features(u[:,:width])
  return (torch.stack([net(h) for net in self.experts],1)*self.gate(u[:,width:].detach()).softmax(1)).sum(1)
class Texture(nn.Module):
 def __init__(self,both):
  super().__init__()
  self.both=both
  self.layers=nn.Sequential(nn.Conv1d(2 if both else 1,32,21,5,10),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(4),nn.Conv1d(32,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.AdaptiveAvgPool1d(20),nn.Flatten(),nn.Linear(1280,128),nn.GELU(),nn.Linear(128,2),nn.Sigmoid())
 def forward(self,x):return self.layers(x)

def create(model):return {'CNN':cnn,'Sand-CNN':cnn,'CNN-MoME':CNNMoME,'MLP':MLP,'Transformer':SpectralTransformer}[model]()
def texfit(d,k,X,tex,ids,a,b,c,both):
 d.mkdir(parents=True,exist_ok=True);start=time.time()
 torch.manual_seed(42+k);net=Texture(both);optimizer=opt(net);sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,100)
 F=np.asarray(X,dtype=np.float32)
 mu=F[a].mean(0,dtype='float64').astype('f');sd=F[a].std(0,dtype='float64').astype('f').clip(1e-8)
 inp=gpu((F-mu)/sd).unsqueeze(1)
 if both:
  u=gpu(F.copy());u=(u-u.mean(1,keepdim=True))/u.std(1,correction=0,keepdim=True)
  inp=torch.cat([inp,u.unsqueeze(1)],1)
 T=gpu(tex)
 best=np.inf;hist=[]
 @torch.no_grad()
 def infer(x):
  net.eval();return torch.cat([net(j) for j in x.split(256)])
 A=inp[a];B=inp[b];Y=T[a]
 for e in range(100):
  net.train()
  for ix in torch.randperm(len(a),device='cuda').split(256):
   optimizer.zero_grad(set_to_none=True);loss=(net(A[ix])-Y[ix]).square().mean();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
  sched.step();val=float((infer(B)-T[b]).square().mean());hist.append(val)
  if val<best:best,choice,state=val,e,copy.deepcopy(net.state_dict())
  if e-choice>=20:break
 net.load_state_dict(state);torch.save(state,d/'best.pt')
 z=infer(inp).cpu().numpy()
 np.savez(d/'all.npz',z=z,mu=mu,sd=sd)
 np.savez(d/'oof.npz',POINT_ID=ids[c],actual=tex[c],prediction=z[c])
 (d/'done.json').write_text(json.dumps(dict(choice=choice+1,hist=hist,seconds=time.time()-start)))
 print('done',d,time.time()-start,flush=True)

def train(d,model,method,k,rows,features_tex):
 d.mkdir(exist_ok=True,parents=True);t0=time.time()
 ia,ib,ic=[r[0] for r in rows];ya,yb,yc=[r[1] for r in rows]
 x=rows[0][3]
 xm=x.mean(0,dtype='float64').astype('f');xs=x.std(0,dtype='float64').astype('f').clip(1.e-8)
 features=[(r[3]-xm)/xs for r in rows]
 if model=='CNN-MoME':
  ts=features_tex
  features=[np.column_stack([v,(t-.3)*4]).astype('f') for v,t in zip(features,ts)]
  assert np.isfinite(features[0]).all()
 A,B,C=features
 g=rows[0][2][:,0]
 G=np.where(np.isfinite(g),np.minimum(np.rint(g*100)//10,9),10).astype(int)
 freq=np.bincount(G,minlength=11)
 W=np.ones(len(G),'f')
 if method=='weight':
  W[G<10]=(G<10).sum()/10/freq[G[G<10]]
 target=np.log1p(ya) if method.startswith('log') else ya
 m=target.mean();s=target.std();T=(target-m)/s
 np.savez(d/'scale.npz',mu=xm,sd=xs,m=m,s=s)
 A,B,C,T,W,G=map(gpu,(A,B,C,T,W,G))
 torch.manual_seed(42+k)
 net=create(model)
 assert all(p.requires_grad for p in net.parameters())
 optimizer=opt(net)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,100)
 q=torch.full((10,),.1,device='cuda')
 groups=torch.nn.functional.one_hot(G,11)[:,:10].float()
 hist=[];best=np.inf
 @torch.no_grad()
 def infer(x):
  net.eval()
  v=torch.cat([net(t) for t in x.split(256)]).cpu().numpy()*s+m
  return np.expm1(v) if method.startswith('log') else v
 for e in range(100):
  net.train()
  for ix in torch.randperm(len(ia),device='cuda').split(256):
   optimizer.zero_grad(set_to_none=True)
   pred=net(A[ix]);loss=((pred-T[ix])**2*W[ix]).mean()
   if method in ('g1','g2','g3','logg','dro'):
    mask=groups[ix];n=mask.sum(0);inv=1/n.clamp_min(1)
    if method=='dro':
     per=((pred-T[ix]).square()[:,None]*mask).sum(0)*inv
     with torch.no_grad():
      q.mul_(torch.exp(.01*per.detach().clamp_max(12)));q.div_(q.sum())
     loss=(per*q).sum()
    else:
     z=pred;truth=T[ix]
     if method=='logg':
      z=torch.expm1((pred*s+m).clamp(-4,7))/20
      truth=torch.expm1(T[ix]*s+m)/20
     er=z-truth
     def avg(t):return (mask*t[:,None]).sum(0)*inv
     v=(avg(z*z)-avg(z).square()).clamp_min(0)
     sb=avg(er).square()
     nu=(avg(z*er)-avg(z)*avg(er)).square()/(v+1.e-4)
     lam={'g1':.01,'g2':.05,'g3':.15,'logg':.05}[method]
     loss=loss+lam*((sb+nu)*(n>=4)).sum()
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True);optimizer.step()
  sched.step()
  vp=infer(B)
  val=float(np.mean((vp-yb)**2));hist.append(val)
  if e%20==0:print(d,e,time.time()-t0,flush=True)
  if val<best:best,choice,state=val,e,copy.deepcopy(net.state_dict())
  if e-choice>=20:break
 net.load_state_dict(state);torch.save(state,d/'best.pt')
 np.savez(d/'val.npz',POINT_ID=ib,actual=yb,prediction=infer(B))
 z=infer(C);assert np.isfinite(z).all()
 np.savez(d/'oof.npz',POINT_ID=ic,actual=yc,prediction=z)
 (d/'done.json').write_text(json.dumps(dict(choice=choice+1,hist=hist,seconds=time.time()-t0)))
 print('done',d,time.time()-t0,flush=True)


def specs():
 return list(csv.DictReader(open('gpu_plan.csv',encoding='utf-8-sig')))
def get(j):
 global width
 n,b,s,t,m,l,k=[j[c] for c in ['cohort','band','split','input','model','objective','fold']]
 k=int(k);t0='raw' if t=='raw+SNV' else t
 r=list(csv.DictReader(open(n+'.csv')))
 ids=np.array([x['id.layer_uuid_txt'] for x in r]);index={v:i for i,v in enumerate(ids)}
 y=np.array([float(x['soc']) for x in r],'f')
 tex=np.array([[float(x['sand']),float(x['clay'])] for x in r],'f')/100
 h=json.load(open(j['split_file']))[k]
 ii=[np.array([index[u] for u in h[role] if m!='Sand-CNN' or float(r[index[u]]['sand'])>=65]) for role in ('fit','val','test')]
 assert list(map(len,ii))==[int(j[w]) for w in ('fit','val','test')]
 x=np.load(n+'_'+b+'_'+t0+'.npy');width=x.shape[1]
 return x,y,tex,ids,ii
def worker():
 import fcntl
 Path('gpu').mkdir(exist_ok=True)
 plan=specs();assert len(plan)==260
 hashes={f:h for h,f in [line.split() for line in open('freeze.sha256')]}
 checked=set()
 for phase in ['3B','4B','4B+']:
  while True:
   left=0
   for i,j in enumerate(plan):
    if j['module']!=phase:continue
    d=Path('gpu')/str(i)
    if (d/'done.json').exists():continue
    left+=1;n=j['cohort'];b=j['band'];k=int(j['fold']);m=j['model'];t=j['input']
    fn=n+'_'+b+'_'+('raw' if t=='raw+SNV' else t)+'.npy'
    if fn not in checked:
     if not Path(fn).exists() or hashlib.sha256(Path(fn).read_bytes()).hexdigest()!=hashes[fn]:continue
     checked.add(fn)
    with open(str(d)+'.lock','w') as lock:
     try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:continue
     if (d/'done.json').exists():continue
     assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==hashes[f] for f in [n+'.csv',j['split_file']])
     x,y,tex,ids,ii=get(j);ts=None
     if m=='CNN-MoME':
      zf=Path('gpu')/str(next(idx for idx,r in enumerate(plan) if r['module']==phase and r['model']=='TexNet' and r['fold']==j['fold']))
      if not (zf/'done.json').exists():continue
      z=np.load(zf/'all.npz')['z'];ts=[z[q] for q in ii]
     print(time.ctime(),i,m,'start',flush=True)
     if m=='TexNet':texfit(d,k,x,tex,ids,*ii,t=='raw+SNV')
     else:train(d,m,{'log1p':'log','GauchReg':'g2','MSE':'base'}[j['objective']],k,[(ids[q],y[q],tex[q],x[q]) for q in ii],ts)
     print('graphs',torch._dynamo.utils.counters['stats'],'breaks',torch._dynamo.utils.counters['graph_break'],flush=True)
     gc.collect();torch.cuda.empty_cache()
   if not left:break
   time.sleep(2)
if __name__=='__main__':worker()
