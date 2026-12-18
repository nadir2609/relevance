"""Inference: python src/predict.py --members xl0,mm0,... [--linear 0.3] [--thr T] --out name.csv [--dev cpu]
Every test row is scored independently from its own headline; nothing is fitted on test.csv."""
import argparse
from train import *
import joblib
def lg(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def load_member(tag,dev):
    from transformers import AutoConfig
    ck=torch.load(os.path.join(ROOT,'runs',f'full_{tag}.pt'),weights_only=False,map_location='cpu'); a=ck['args']; path=os.path.join(ROOT,'models',a['model'])
    cfg=AutoConfig.from_pretrained(path); cfg.vocab_size=len(ck['keep']); enc=AutoModel.from_config(cfg,dtype=torch.float32); net=Net(enc,cfg.hidden_size,dec=is_dec(a['model']))
    net.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in ck['state'].items()}); tok=AutoTokenizer.from_pretrained(path); tok._dec=is_dec(a['model']); return net.to(dev).eval(),tok,ck['keep'],a
def main():
    A=argparse.ArgumentParser(); a=A.add_argument; a('--members'); a('--weights',default=''); a('--linear',type=float,default=0); a('--thr',type=float,default=.4); a('--out'); a('--dev',default='cuda'); a('--nocache',action='store_true'); a('--limit',type=int,default=0); c=A.parse_args()
    te=pd.read_csv(os.path.join(D,'test.csv')); te=te.head(c.limit) if c.limit else te; c.nocache=c.nocache or bool(c.limit); ms=c.members.split(','); ws=[float(x) for x in c.weights.split(',')] if c.weights else [1.]*len(ms); z=0; npar=0; t0=time.time()
    for m,w in zip(ms,ws):
        cp=os.path.join(ROOT,'runs',f'test_{m}.npy'); meta=cp+'.n'
        if os.path.exists(cp) and not c.nocache: p=np.load(cp); n=int(open(meta).read())
        else:
            net,tok,keep,ar=load_member(m,c.dev); n=sum(x.numel() for x in net.parameters())
            tx=(te.title.map(soft_lower) if ar['lower'] else te.title.astype(str)).tolist(); uq=sorted(set(tx)); ix={t:i for i,t in enumerate(uq)}   # a repeated headline is computed once; its score depends only on its own text
            p=predict(net,encode(tok,uq,keep,ar['maxlen']),pad_of(tok,keep),c.dev,256 if c.dev=='cuda' else 64)[[ix[t] for t in tx]]
            if not c.nocache: np.save(cp,p); open(meta,'w').write(str(n))
            del net; torch.cuda.empty_cache()
        npar+=n; z=z+w*lg(p); print(m,f'{n/1e6:.1f}M',f'pos@.5={(p>.5).mean():.3f}',flush=True)
    z=z/sum(ws)
    if c.linear:
        from scipy.sparse import hstack
        m=joblib.load(os.path.join(ROOT,'runs','linear.joblib')); k=te.title.map(norm); X=hstack([m['v1'].transform(k),m['v2'].transform(k)]).tocsr()
        lp=1/(1+np.exp(-(X@m['coef']+m['b']))); npar+=m['coef'].size+1; z=(1-c.linear)*z+c.linear*lg(lp)
    assert npar<1e9,npar; p=1/(1+np.exp(-z)); lab=(p>c.thr).astype(int)
    pd.DataFrame(dict(id=te.id,label=lab)).to_csv(os.path.join(ROOT,'subs',c.out),index=False); print(f'params={npar/1e6:.0f}M thr={c.thr} pos={lab.mean():.4f} sec={time.time()-t0:.0f} ->',c.out)
    import psutil; mi=psutil.Process().memory_info(); print(f'peak RAM {getattr(mi,"peak_wset",mi.rss)/1e9:.2f} GB on {c.dev}')
if __name__=='__main__': main()
