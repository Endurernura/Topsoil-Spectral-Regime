from net import *
import torch.multiprocessing as mp
class Texture(nn.Module):
 def __init__(self,both):
  super().__init__()
  self.both=both
  self.layers=nn.Sequential(nn.Conv1d(2 if both else 1,32,21,5,10),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(4),nn.Conv1d(32,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.AdaptiveAvgPool1d(20),nn.Flatten(),nn.Linear(1280,128),nn.GELU(),nn.Linear(128,2),nn.Sigmoid())
 def forward(self,x):return self.layers(x)
def texture(job):
 axis,k,both=job;d=Path('results')/f'tex{both}_{axis}_{k}'
 if (d/'done.json').exists():return
 d.mkdir(exist_ok=True,parents=True);start=time.time()
 a,b,c=part(axis,k)
 torch.manual_seed(42+k);net=Texture(both);optimizer=opt(net);sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,100)
 F=np.asarray(data("raw"),dtype=np.float32)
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
