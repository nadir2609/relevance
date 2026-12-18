"""FROZEN harness: normalisation, story-grouped folds, metric. Do not edit during experiments.
Uses train.csv only. Test headlines never influence folds, vocabularies or thresholds."""
import re, numpy as np, pandas as pd, os, sys
from sklearn.metrics import f1_score
os.environ['USE_HUB_KERNELS']='NO'; os.environ['HF_HUB_OFFLINE']='1'; os.environ['TOKENIZERS_PARALLELISM']='true'
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D=os.path.join(ROOT,'data')
for _d in ('data','runs','subs','models'): os.makedirs(os.path.join(ROOT,_d),exist_ok=True)
SEED=42; NF=8
def norm(s):
    s=str(s).replace('İ','i').replace('I','ı').lower()
    return re.sub(r'\s+',' ',re.sub(r'[\W_]+',' ',s)).strip()
def macro(y,p,w=None): return f1_score(y,p,average='macro',sample_weight=w)
def best_threshold(y,prob,w=None):
    ts=np.linspace(.15,.8,131); s=[macro(y,prob>t,w) for t in ts]; i=int(np.argmax(s)); return ts[i],s[i]
def load_unique():
    """one row per normalised headline: title, soft label y, row count w, story group g, fold f"""
    return pd.read_pickle(os.path.join(D,'uniq.pkl'))
def build():
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr=pd.read_csv(os.path.join(D,'train.csv')); tr['k']=tr.title.map(norm)
    u=tr.groupby('k',sort=True).agg(title=('title','first'),y=('relevant','mean'),w=('relevant','size')).reset_index()
    stem=lambda s:[t[:5] for t in s.split() if len(t)>1]
    X=TfidfVectorizer(analyzer=stem,min_df=2,max_df=.05,sublinear_tf=True,dtype=np.float32).fit_transform(u.k)
    par=np.arange(len(u))
    def find(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    TH=float(sys.argv[1]) if len(sys.argv)>1 else .5
    size=np.ones(len(u),int); same=[]
    XT=X.T.tocsr(); E=[]
    for s in range(0,X.shape[0],2000):
        S=(X[s:s+2000]@XT).tocoo(); m=(S.data>TH)&(S.row+s<S.col); E.append(np.c_[S.row[m]+s,S.col[m],S.data[m]])
    E=np.concatenate(E); E=E[np.argsort(-E[:,2])]; print('edges',len(E))
    yy=(u.y>.5).values; a=E[:,0].astype(int); b=E[:,1].astype(int)
    for lo in (.9,.8,.7,.6,.5,.4):
        m=(E[:,2]>lo)&(E[:,2]<=lo+.1)
        if m.any(): print(f'label agreement sim {lo:.1f}-{lo+.1:.1f}: {(yy[a[m]]==yy[b[m]]).mean():.3f} n={m.sum()}')
    for i,j in zip(a,b):           # strongest first; cap size so chains do not merge everything
        i,j=find(i),find(j)
        if i!=j and size[i]+size[j]<=3000: par[j]=i; size[i]+=size[j]
    u['g']=[find(i) for i in range(len(u))]
    gs=u.g.value_counts(); print('groups',len(gs),'largest',gs.head(8).tolist())
    r=np.random.RandomState(SEED); gi=u.g.unique(); f=dict(zip(gi,r.randint(0,NF,len(gi)))); u['f']=u.g.map(f)
    u.to_pickle(os.path.join(D,'uniq.pkl')); print(u.groupby('f').agg(n=('w','size'),rows=('w','sum'),pos=('y','mean')))
if __name__=='__main__': build()
