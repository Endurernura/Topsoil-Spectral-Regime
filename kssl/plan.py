import pandas as pd, numpy as np,json,hashlib,math,re
from pathlib import Path

rows=[]
def add(module,queue,band,split,tag,model,loss='MSE'):
 d=pd.read_csv(queue+'.csv')
 if model=='Sand-CNN':d=d[d.sand>=65]
 for k in range(5):
  a=d[~d[split].isin([k,(k+1)%5])];b=d[d[split]==(k+1)%5];c=d[d[split]==k]
  assert min(len(x) for x in (a,b,c))>0
  rows.append([module,queue,band,split,tag,model,loss,k,k+42,len(a),len(b),len(c),math.ceil(len(a)/256),queue+'_'+split+'.json',hashlib.sha256(Path(queue+'_'+split+'.json').read_bytes()).hexdigest()])
for m,q,b in [('3B','visnir','visnir'),('4B','pair','visnir'),('4B','pair','mir')]:
 for s in ['state','random']:
  for tag in ['raw','standard']:
   for net in ['CNN','MLP','Transformer']:add(m,q,b,s,tag,net)
 add(m,q,b,'state','raw+SNV','TexNet','texture')
 add(m,q,b,'state','standard','Sand-CNN')
 if q=='visnir':
  for net,loss in [('CNN','log1p'),('CNN','GauchReg'),('CNN-MoME','log1p'),('MLP','log1p'),('Transformer','log1p')]:add(m,q,b,'state','standard',net,loss)
 if b=='mir':add(m,q,b,'state','standard','CNN','log1p')
for net in ['CNN','MLP','TexNet','Sand-CNN']:add('4B+','mir','mir','state','standard',net,'texture' if net=='TexNet' else 'MSE')
g=pd.DataFrame(rows,columns='module cohort band split input model objective fold seed fit val test steps split_file sha256'.split())
assert g.groupby('module').size().to_list()==[95,145,20] and not g.duplicated().any()
g.to_csv('gpu_plan.csv',index=False)
