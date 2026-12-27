import os,sys,time,hashlib,json,gc,traceback
from pathlib import Path
os.environ.update(TORCHINDUCTOR_COMPILE_THREADS='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import full,torch
from torch import nn
class SpectralTransformer(nn.Module):
 def __init__(self):
  super().__init__()
  self.patch=nn.Linear(84,64)
  self.position=nn.Parameter(torch.randn(1,50,64)*.02)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.norm=nn.LayerNorm(64);self.head=nn.Linear(64,1)
 def forward(self,x):
  h=self.patch(x.reshape(-1,50,84))+self.position
  return self.head(self.norm(self.blocks(h)).mean(1)).flatten()
torch.backends.mha.set_fastpath_enabled(False)
old=full.create
full.create=lambda m:SpectralTransformer() if m=='transformer' else old(m)
