"""Fit the linear member on train.csv only and save it to runs/linear.joblib."""
import warnings; warnings.filterwarnings('ignore')
from linear import *
import joblib
def main():
    u=load_unique()
    v1=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32,token_pattern=r'\S+')
    v2=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=3,sublinear_tf=True,dtype=np.float32,max_features=400000)
    A=hstack([v1.fit_transform(u.k),v2.fit_transform(u.k)]).tocsr()
    m=LogisticRegression(C=2,solver='liblinear',random_state=0).fit(A,u.y>.5,sample_weight=np.sqrt(u.w))
    joblib.dump(dict(v1=v1,v2=v2,coef=m.coef_.ravel().astype(np.float32),b=float(m.intercept_[0])),os.path.join(ROOT,'runs','linear.joblib')); print('SAVED linear',m.coef_.size+1)
if __name__=='__main__': main()
