from v3 import *
import fit3,numpy as np,copy
class CNNMoME(nn.Module):
 def __init__(self):
  super().__init__()
  net=full.cnn();self.features=nn.Sequential(*list(net.children())[:9])
  head=nn.Sequential(*list(net.children())[9:])
  self.experts=nn.ModuleList([head,copy.deepcopy(head),copy.deepcopy(head)])
  self.gate=nn.Linear(2,3)
 def forward(self,u):
  h=self.features(u[:,:4200])
  return (torch.stack([net(h) for net in self.experts],1)*self.gate(u[:,4200:].detach()).softmax(1)).sum(1)
fit3.create=lambda m:CNNMoME() if m=='cmome' else full.create(m)
def queue():
 axes=['country','spatial','random']
 jobs=[]
 for m,ls,aa in [('cnn',['weight','g2','dro'],axes[:2]),('cmome',['base','log'],axes),('cnn',['log'],full.ext),('cmome',['log'],full.ext),('transformer',['log'],axes),('mlp',['log'],['random'])]:
  for l in ls:
   for a in aa:jobs.extend((m,a,l,k,'standard') for k in range(5))
 assert len(set(jobs))==130
 return jobs
