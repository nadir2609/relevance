"""Choose ensemble weights/threshold on the train-only holdout. Never looks at test.csv."""
from prepare import *
u=load_unique(); va=u[u.f.isin((2,5))]; y=(va.y>.5).values; w=va.w.values
L=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
P={n:L(np.load(os.path.join(ROOT,'runs',f'val_{n}.npy'))) for n in ['xl_base','xl_mlm','mm_base','mm_mlm','md_base','linear']}
C={'ens4 (submitted)':['xl_base','mm_base','mm_mlm'],'swap xl':['xl_mlm','mm_base','mm_mlm'],'xl+xl+mm+mm':['xl_base','xl_mlm','mm_base','mm_mlm'],'xl+xl+mm':['xl_base','xl_mlm','mm_mlm'],'xlmlm+mm+mm+md':['xl_mlm','mm_base','mm_mlm','md_base'],'xl+xl+mm+md':['xl_base','xl_mlm','mm_mlm','md_base']}
for n,c in C.items():
    for a in (.15,.25,.35):
        p=1/(1+np.exp(-((1-a)*np.mean([P[k] for k in c],0)+a*P['linear']))); tw,fw=best_threshold(y,p,w); tu,fu=best_threshold(y,p)
        print(f'{n:18s} lin={a} row-weighted={fw:.4f}@{tw:.2f} unweighted={fu:.4f}@{tu:.2f} mean={(fw+fu)/2:.4f}')
