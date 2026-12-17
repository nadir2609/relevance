"""For each training headline: similarity-weighted mean label of its near-duplicates (other TRAIN headlines), and total similarity mass.
Only non-holdout rows are used as neighbours for the 'hold' version, so holdout labels never leak."""
from prepare import *
from sklearn.feature_extraction.text import TfidfVectorizer
u=load_unique(); stem=lambda s:[t[:5] for t in s.split() if len(t)>1]
X=TfidfVectorizer(analyzer=stem,min_df=2,max_df=.05,sublinear_tf=True,dtype=np.float32).fit_transform(u.k)
for split in ('hold','full'):
    tri=np.where(np.load(os.path.join(D,'purge_hold.npy')))[0] if split=='hold' else np.arange(len(u))
    Z=X[tri]; ZT=Z.T.tocsr(); y=u.y.values[tri]; w=np.sqrt(u.w.values[tri]); num=np.zeros(len(tri)); den=np.zeros(len(tri))
    for s in range(0,len(tri),2000):
        S=(Z[s:s+2000]@ZT).tocoo(); m=(S.data>.55)&(S.row+s!=S.col); r,cc,d=S.row[m]+s,S.col[m],S.data[m]**3*w[S.col[m]]
        num+=np.bincount(r,d*y[cc],len(tri)); den+=np.bincount(r,d,len(tri))
    nb=np.where(den>0,num/np.maximum(den,1e-9),0); out=np.zeros((len(u),2),np.float32); out[tri,0]=nb; out[tri,1]=den
    np.save(os.path.join(D,f'knn_{split}.npy'),out); print(split,'has nb',(den>0).mean(),'agree',((nb>.5)==(y>.5))[den>0].mean())
