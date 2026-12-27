import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def stack(Z,v,k):
   # Validation rows followed by test rows. Columns: PLSR, RF, XGBoost, CNN, MLP, Transformer.
   Z=np.asarray(Z,dtype=float);n=len(v)
   assert Z.shape[1]==6 and 0<n<len(Z)
   u={'Mean':Z[n:].mean(1)}
   X=np.c_[Z,Z.mean(1),Z.std(1),np.ptp(Z,axis=1),Z[:,0]-Z[:,3]]
   for m,est in [('Ridge',make_pipeline(StandardScaler(),Ridge(alpha=1))),('GBDT',GradientBoostingRegressor(n_estimators=100,max_depth=2,learning_rate=.05,random_state=42+k))]:
    u[m]=est.fit(X[:n],v).predict(X[n:])
   return u
