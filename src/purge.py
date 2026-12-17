import warnings; warnings.filterwarnings('ignore')
from linear import *
def purge_mask(u,f,th):
    """True for training rows with no neighbour (stemmed tf-idf cosine > th) in fold f"""
    stem=lambda s:[t[:5] for t in s.split() if len(t)>1]
    X=TfidfVectorizer(analyzer=stem,min_df=2,max_df=.05,sublinear_tf=True,dtype=np.float32).fit_transform(u.k)
    va=(u.f==f).values; V=X[va].T.tocsr(); keep=~va
    for s in range(0,len(u),4000):
        S=X[s:s+4000]@V; keep[s:s+4000]&=np.asarray(S.max(axis=1).todense()).ravel()<=th
    return keep
if __name__=='__main__':
    for f in (2,5):
        va=u[u.f==f]; y=va.y>.5
        for th in (.7,.5,.4,.3):
            k=purge_mask(u,f,th); p=run(u[k],va); t,s=best_threshold(y,p,va.w)
            print(f'fold{f} purge>{th} ntrain={k.sum()} weighted t={t:.2f} f1={s:.4f} unweighted={best_threshold(y,p)[1]:.4f} predpos={np.average(p>t,weights=va.w):.3f} true={np.average(y,weights=va.w):.3f}',flush=True)
