import warnings; warnings.filterwarnings('ignore')
from linear import *
from sklearn.linear_model import LogisticRegression, SGDClassifier
tri=np.load(os.path.join(D,'purge_hold.npy')); tr=u[tri]; va=u[u.f.isin((2,5))]; y=va.y>.5; w=va.w
L=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4))); sg=lambda z:1/(1+np.exp(-z))
nn=(L(np.load('runs/val_xl_base.npy'))+L(np.load('runs/val_mm_base.npy')))/2
def rep(n,p,save=None):
    b=max((( (best_threshold(y,sg(nn*(1-a)+a*L(p)),w)[1]+best_threshold(y,sg(nn*(1-a)+a*L(p)))[1])/2),a) for a in (.1,.2,.3,.4))
    print(f'{n:40s} w={best_threshold(y,p,w)[1]:.4f} u={best_threshold(y,p)[1]:.4f} blend mean={b[0]:.4f} a={b[1]}',flush=True)
    if save: np.save(f'runs/val_{save}.npy',p)
kn=np.load('data/knn_hold.npy')[tri]; ks=np.minimum(1,kn[:,1]/2); ysm=(tr.y.values+ks*kn[:,0])/(1+ks)
def fit(A,B,C,wp=.5,soft=False):
    sw=tr.w.values**wp
    if soft: AA=__import__('scipy.sparse',fromlist=['vstack']).vstack([A,A]).tocsr(); m=LogisticRegression(C=C,solver='liblinear').fit(AA,np.r_[np.ones(len(tr)),np.zeros(len(tr))],sample_weight=np.r_[sw*ysm,sw*(1-ysm)]+1e-6)
    else: m=LogisticRegression(C=C,solver='liblinear').fit(A,tr.y>.5,sample_weight=sw)
    return m.predict_proba(B)[:,1]
A,(B,)=feats(tr.k,[va.k])
for C in (.5,1,4): rep(f'C={C}',fit(A,B,C))
rep('C=1 wpow0',fit(A,B,1,0)); rep('C=1 wpow1',fit(A,B,1,1)); rep('C=1 knn soft',fit(A,B,1,.5,True),'linsoft'); rep('C=3 knn soft',fit(A,B,3,.5,True))
