from prepare import *
sys.stdout.reconfigure(encoding='utf-8')
u=load_unique(); va=u[u.f.isin((2,5))].copy(); va['p']=np.load('runs/val_xl_base.npy'); va['mm']=np.load('runs/val_mm_base.npy') if os.path.exists('runs/val_mm_base.npy') else va.p; va['lin']=np.load('runs/val_linear.npy')
y=va.y>.5
from sklearn.metrics import confusion_matrix
print(confusion_matrix(y,va.p>.5)); cy=va.title.str.contains('[а-яА-Я]'); print('cyr f1',macro(y[cy],va.p[cy]>.5),'az',macro(y[~cy],va.p[~cy]>.5), 'n cyr',cy.sum(), 'pos',y[cy].mean(),y[~cy].mean())
print('corr',va[['p','mm','lin']].corr().round(3).values.tolist())
for wts in [(1,0,0),(.6,.4,0),(.5,.35,.15),(.5,.5,0),(.8,0,.2)]:
    q=wts[0]*va.p+wts[1]*va.mm+wts[2]*va.lin; print(wts,'w',best_threshold(y,q,va.w),'u',best_threshold(y,q))
bins=np.digitize(va.p,np.arange(.1,1,.1)); print(va.groupby(bins).agg(n=('y','size'),p=('p','mean'),y=('y','mean')).round(3))
print(va.groupby(np.minimum(va.w,6)).apply(lambda d:pd.Series(dict(n=len(d),pos=d.y.mean(),pp=d.p.mean(),f1=macro(d.y>.5,d.p>.5)))))
print('--- confident FP'); [print(round(a,2),t) for a,t in va[~y].nlargest(400,'p').sample(18,random_state=1)[['p','title']].values]
print('--- confident FN'); [print(round(a,2),t) for a,t in va[y].nsmallest(600,'p').sample(18,random_state=1)[['p','title']].values]
