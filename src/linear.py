import sys,time,numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
from prepare import *
u=load_unique(); t0=time.time()
def feats(tr,others):
    v1=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32,token_pattern=r'\S+')
    v2=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,dtype=np.float32,max_features=400000)
    A=hstack([v1.fit_transform(tr),v2.fit_transform(tr)]).tocsr(); return A,[hstack([v1.transform(o),v2.transform(o)]).tocsr() for o in others]
def run(tr,va):
    A,(B,)=feats(tr.k,[va.k]); 
    m=LogisticRegression(C=2,solver='liblinear').fit(A,tr.y>.5,sample_weight=np.sqrt(tr.w)); return m.predict_proba(B)[:,1]
if __name__=="__main__":
  tr,va=u[u.f!=0],u[u.f==0]; p=run(tr,va); y=va.y>.5
  print('story-grouped fold0: t,f1 weighted',best_threshold(y,p,va.w),'f1@.5',macro(y,p>.5,va.w),'unweighted',best_threshold(y,p),time.time()-t0)
  r=np.random.RandomState(0).rand(len(u))<.125; p=run(u[~r],u[r]); print('random unique split:',best_threshold(u[r].y>.5,p,u[r].w))
