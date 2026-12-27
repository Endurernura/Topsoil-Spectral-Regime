from base import *
os.environ.update(TORCHINDUCTOR_COMPILE_THREADS='2',OMP_NUM_THREADS='1')
import torch,copy,sys
from torch import nn
from cnn21 import SpectralCNN
from architecture import NEXT
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
def cnn():
 return SpectralCNN(nn.Unflatten(1,(1,4200)),nn.Conv1d(1,32,15,4,7),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(4),nn.Conv1d(32,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1),nn.Flatten(0))
def opt(net):
 net.cuda()
 net.compile(backend='inductor',dynamic=None)
 return torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01,fused=True)
def gpu(x):return torch.as_tensor(x,device='cuda')
def train(X,model,a,method,k,tag):
 d=Path('results')/f'{model}_{tag}_{a}_{method}_{k}'
 if (d/'done.json').exists():return
 d.mkdir(exist_ok=True,parents=True)
 print('start',d,time.ctime(),flush=True);t0=time.time()
 i,j,l=part(a,k)
 (A,B,C),T,W,G,m,s,xm,xs=prep(X,i,j,l,method)
 np.savez(d/'scale.npz',mu=xm,sd=xs,m=m,s=s)
 A,B,C,T,W,G=map(gpu,(A,B,C,T,W,G))
 torch.manual_seed(42+k)
 net=cnn() if model=='cnn' else NEXT()
 optimizer=opt(net)
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,100)
 hist=[];best=np.inf
 @torch.no_grad()
 def infer(x):
  net.eval()
  v=torch.cat([net(t) for t in x.split(256)]).cpu().numpy()*s+m
  return np.expm1(v) if method.startswith('log') else v
 for e in range(100):
  net.train()
  for ix in torch.randperm(len(i),device='cuda').split(256):
   optimizer.zero_grad(set_to_none=True)
   pred=net(A[ix]);loss=((pred-T[ix])**2*W[ix]).mean()
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True);optimizer.step()
  sched.step()
  val=float(np.mean((infer(B)-y[j])**2));hist.append(val)
  if e%20==0:print(d,e,time.time()-t0,flush=True)
  if val<best:best,choice,state=val,e,copy.deepcopy(net.state_dict())
  if e-choice>=20:break
 net.load_state_dict(state);torch.save(state,d/'best.pt')
 record(d,l,infer(C),choice+1,hist,t0)
