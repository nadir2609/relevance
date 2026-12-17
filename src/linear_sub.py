import warnings; warnings.filterwarnings('ignore')
from linear import *
te=pd.read_csv(os.path.join(D,'test.csv')); k=te.title.map(norm)
A,(B,)=feats(u.k,[k])   # vectorisers fitted on train only
m=LogisticRegression(C=2,solver='liblinear').fit(A,u.y>.5,sample_weight=np.sqrt(u.w)); p=m.predict_proba(B)[:,1]
np.save(os.path.join(ROOT,'runs','test_linear.npy'),p); t=.26
pd.DataFrame(dict(id=te.id,label=(p>t).astype(int))).to_csv(os.path.join(ROOT,'subs','linear_t26.csv'),index=False); print('pos rate',(p>t).mean())
