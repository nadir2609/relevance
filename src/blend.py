"""Evaluate simple blends on the holdout. usage: blend.py a b c ...  (equal logit weights + pairs)"""
from prepare import *
from itertools import combinations
u=load_unique(); va=u[u.f.isin((2,5))]; y=(va.y>.5).values; w=va.w.values
def L(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
P={n:np.load(os.path.join(ROOT,'runs',f'val_{n}.npy')) for n in sys.argv[1:]}
sg=lambda z:1/(1+np.exp(-z))
def show(n,p):
    tw,fw=best_threshold(y,p,w); tu,fu=best_threshold(y,p); print(f'{n:60s} w={fw:.4f}@{tw:.2f} u={fu:.4f}@{tu:.2f} mean={(fw+fu)/2:.4f} pos={np.average(p>tu,weights=w):.3f}/{(p>tu).mean():.3f}')
for k in range(1,len(P)+1):
    if k in (3,4) and len(P)>6: continue
    for c in combinations(P,k): show('+'.join(c),sg(np.mean([L(P[n]) for n in c],0)))
