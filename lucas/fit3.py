from domains import *
class Framework(NEXT):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  if kind=='film':
   self.mod=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,2))
   nn.init.zeros_(self.mod[-1].weight);nn.init.zeros_(self.mod[-1].bias)
  elif kind=='mome':
   self.gate=nn.Linear(2,3)
   self.experts=nn.ModuleList([self.head,copy.deepcopy(self.head),copy.deepcopy(self.head)])
  else:
   self.tx=nn.Linear(2,256);self.gate=nn.Linear(258,256)
 def forward(self,u):
  x=u[:,:4200];t=u[:,4200:].detach()
  h=self.forward_features(x)
  v=torch.cat([h.mean(1),h.amax(1)],1)
  if self.kind=='film':
   scale,offset=self.mod(t).unbind(1)
   return (1+scale)*self.head(v).flatten()+offset
  if self.kind=='mome':
   return (torch.cat([expert(v) for expert in self.experts],1)*self.gate(t).softmax(1)).sum(1)
  gate=self.gate(torch.cat([v,t],1)).sigmoid()
  return self.head(v+gate*self.tx(t)).flatten()
class MLP(nn.Module):
 def __init__(self):
  super().__init__();self.model=nn.Sequential(nn.Linear(4200,512),nn.GELU(),nn.Dropout(.15),nn.Linear(512,128),nn.GELU(),nn.Linear(128,1))
 def forward(self,x):return self.model(x).flatten()
def create(model):
 if model=='next':return NEXT()
 if model=='cnn':return cnn()
 if model=='mlp':return MLP()
 return Framework(model)
def fit(model,a,method,k,tag):
 d=Path('results')/f'{model}_{tag}_{a}_{method}_{k}'
 if (d/'done.json').exists():return
 d.mkdir(exist_ok=True,parents=True)
 print('start',d,time.ctime(),flush=True);t0=time.time()
 rows=inputs(a,k,tag)
 ia,ib,ic=[r[0] for r in rows];ya,yb,yc=[r[1] for r in rows]
 x=rows[0][3]
 xm=x.mean(0,dtype='float64').astype('f');xs=x.std(0,dtype='float64').astype('f').clip(1.e-8)
 features=[(r[3]-xm)/xs for r in rows]
 if model in ['film','mome','cross','cmome']:
  ts=gettex(a,k,rows)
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
