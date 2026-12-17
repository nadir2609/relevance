import pandas as pd, numpy as np, re, sys
sys.stdout.reconfigure(encoding='utf-8')
tr=pd.read_csv('../data/train.csv'); 
print(tr.shape, tr.isna().sum().to_dict(), tr.relevant.mean())
n=lambda s:re.sub(r'\W+',' ',str(s).replace('İ','i').replace('I','ı').lower()).strip()
tr['k']=tr.title.map(n)
print('uniq',tr.title.nunique(),'uniq norm',tr.k.nunique())
g=tr.groupby('k').relevant.agg(['mean','size'])
print('dup groups',(g['size']>1).sum(),'conflicting',((g['mean']>0)&(g['mean']<1)).sum(), 'rows in dup groups',g[g['size']>1]['size'].sum())
print('len words',tr.k.str.split().str.len().describe().round(1).to_dict())
print('cyr',tr.title.astype(str).str.contains('[а-яА-Я]').mean())
b=np.arange(len(tr))//20000
print(tr.groupby(b).relevant.mean().round(3).tolist())
# order ~ time? distance between same-title rows vs random
pos=tr.reset_index().groupby('k')['index'].apply(list)
d=[abs(b-a) for p in pos if len(p)>1 for a,b in zip(p,p[1:])]
print('dup dist quantiles',np.quantile(d,[.05,.25,.5,.75,.95]))
# bayes ceiling for dup groups: leave-one-out majority
t=tr.merge(g.reset_index(),on='k'); t=t[t['size']>1]
loo=((t['mean']*t['size']-t.relevant)/(t['size']-1))
from sklearn.metrics import f1_score
print('LOO dup label f1',f1_score(t.relevant,loo>.5,average='macro'),'n',len(t), 'pos',t.relevant.mean())
for w in ['2024','2025','2026','yanvar','mart','iyun','sentyabr','oktyabr','noyabr','dekabr']:
    m=tr.k.str.contains(w); print(w, m.sum(), np.histogram(np.where(m)[0],bins=12,range=(0,len(tr)))[0].tolist())
te=pd.read_csv('../data/test.csv'); te['k']=te.title.map(n)
print('test',te.shape,te.k.nunique(),'exact in train',te.k.isin(set(tr.k)).mean(), 'na',te.title.isna().sum())
