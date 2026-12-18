"""Fine-tune one encoder (vocabulary pruned to tokens seen in train.csv).
--split hold : train on folds != 2,5, purged of near-duplicates of the holdout; report holdout macro-F1
--split full : train on every training headline (for submissions)"""
import argparse,math,time,json,os,random,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from prepare import *
from transformers import AutoModel,AutoTokenizer
HOLD=(2,5)
def soft_lower(s): return re.sub(r'\s+',' ',str(s).replace('İ','i').replace('I','ı').lower() if not re.search('[а-яА-Я]',str(s)) else str(s).lower()).strip()
class Net(nn.Module):
    def __init__(s,enc,h,drop=.1,dec=False):
        super().__init__(); s.enc=enc; s.drop=nn.Dropout(drop); s.fc=nn.Linear(2*h,1); s.dec=dec
    def forward(s,ids,mask):
        x=s.enc(input_ids=ids,attention_mask=mask).last_hidden_state.float(); m=mask.unsqueeze(-1).float()
        first=x[torch.arange(len(x),device=x.device),mask.sum(1)-1] if s.dec else x[:,0]   # decoders: last real token (eos)
        return s.fc(s.drop(torch.cat([first,(x*m).sum(1)/m.sum(1)],-1))).squeeze(-1)
def prune(enc,keep):
    e=enc.get_input_embeddings(); n=nn.Embedding(len(keep),e.embedding_dim,padding_idx=e.padding_idx)
    n.weight.data.copy_(e.weight.data[keep]); enc.set_input_embeddings(n); enc.config.vocab_size=len(keep)
def is_dec(name): return 'Qwen' in name
def tokenize(tok,texts,maxlen):
    r=tok(texts,truncation=True,max_length=maxlen)['input_ids']
    return [x+[tok.eos_token_id] for x in r] if tok.eos_token_id is not None and getattr(tok,'_dec',False) else r
def encode(tok,texts,keep,maxlen):
    enc=tokenize(tok,texts,maxlen); mp=np.full(max(len(tok),int(max(keep))+1),-1); mp[keep]=np.arange(len(keep))
    if tok.unk_token_id is not None:
        unk=mp[tok.unk_token_id]; return [[int(mp[i]) if mp[i]>=0 else int(unk) for i in r] for r in enc]
    def back(i):   # byte-level BPE: split an unseen merged token into its byte tokens (always kept)
        return [int(mp[tok.convert_tokens_to_ids(ch)]) for ch in tok.convert_ids_to_tokens(int(i))]
    return [[x for i in r for x in ([int(mp[i])] if mp[i]>=0 else back(i))] for r in enc]
def pad_of(tok,keep): return int(np.searchsorted(keep,tok.pad_token_id))
def byte_chars():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return [chr(c) for c in cs]
def base_keep(tok): return set(range(5))|set(tok.all_special_ids)|(set(tok.convert_tokens_to_ids(byte_chars())) if getattr(tok,'_dec',False) else set())
def batches(ids,bs,rng=None):
    L=np.array([len(x) for x in ids])
    if rng is None: o=np.argsort(-L,kind='stable'); return [o[i:i+bs] for i in range(0,len(o),bs)]
    o=np.argsort(L+rng.uniform(0,3,len(L))); b=[o[i:i+bs] for i in range(0,len(o),bs)]; rng.shuffle(b); return b
def collate(ids,b,pad,dev):
    m=max(len(ids[i]) for i in b); m=(m+7)//8*8
    x=torch.full((len(b),m),pad); a=torch.zeros((len(b),m),dtype=torch.long)
    for j,i in enumerate(b): x[j,:len(ids[i])]=torch.tensor(ids[i]); a[j,:len(ids[i])]=1
    return x.to(dev,non_blocking=True),a.to(dev,non_blocking=True)
@torch.no_grad()
def predict(net,ids,pad,dev,bs=256):
    net.eval(); out=np.zeros(len(ids),np.float32)
    for b in batches(ids,bs):
        with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): z=net(*collate(ids,b,pad,dev))
        out[b]=torch.sigmoid(z.float()).cpu().numpy()
    return out
def report(tag,u,p,**k):
    y=(u.y>.5).values; w=u.w.values; tw,fw=best_threshold(y,p,w); tu,fu=best_threshold(y,p); pf=[best_threshold(y[(u.f==f).values],p[(u.f==f).values],w[(u.f==f).values])[1] for f in HOLD]
    print(f'RESULT {tag} weighted={fw:.4f}@{tw:.2f} unweighted={fu:.4f}@{tu:.2f} mean={(fw+fu)/2:.4f} folds={pf[0]:.4f}/{pf[1]:.4f} '+' '.join(f'{a}={b}' for a,b in k.items()),flush=True); return (fw+fu)/2
def hold_train_idx(u,rebuild=False):
    """training rows for --split hold: not in the holdout folds and no near-duplicate in them (built once, cached)"""
    cache=os.path.join(D,'purge_hold.npy')
    if os.path.exists(cache) and not rebuild: return np.where(np.load(cache))[0]
    from purge import purge_mask
    v=u.copy(); v['f']=np.where(v.f.isin(HOLD),0,1); m=purge_mask(v,0,.5)
    if not rebuild: np.save(cache,m)
    return np.where(m)[0]
def targets(u,c):
    y=u.y.values.astype(np.float32).copy()
    if c.knn:   # y <- (own label + k*neighbour mean)/(1+k), k grows with neighbour mass up to c.knn
        n=np.load(os.path.join(D,f'knn_{c.split}.npy')); k=c.knn*np.minimum(1,n[:,1]/2); y=(y+k*n[:,0])/(1+k)
    if c.soft:  # out-of-fold teacher probabilities, aligned with uniq.pkl
        q=np.load(os.path.join(ROOT,'runs',c.soft)); y=(1-c.alpha)*y+c.alpha*q
    return y.astype(np.float32)
def main():
    A=argparse.ArgumentParser(); a=A.add_argument
    a('--model',default='mdeberta-v3-base'); a('--epochs',type=float,default=2); a('--lr',type=float,default=3e-5); a('--bs',type=int,default=32); a('--maxlen',type=int,default=48)
    a('--llrd',type=float,default=.9); a('--wpow',type=float,default=.5); a('--seed',type=int,default=0); a('--split',default='hold'); a('--lower',type=int,default=0); a('--tag',default='')
    a('--smooth',type=float,default=0); a('--wd',type=float,default=.01); a('--frac',type=float,default=1); a('--ema',type=float,default=0); a('--ckpt',type=int,default=0); a('--init',default=''); a('--lora',type=int,default=32); a('--save',type=int,default=0); a('--knn',type=float,default=0); a('--soft',default=''); a('--alpha',type=float,default=.5)
    c=A.parse_args(); tag=c.tag or f'{c.model}_s{c.seed}'; print(vars(c),flush=True)
    random.seed(c.seed); np.random.seed(c.seed); torch.manual_seed(c.seed); torch.backends.cuda.matmul.allow_tf32=True; rng=np.random.RandomState(c.seed)
    u=load_unique(); path=os.path.join(ROOT,'models',c.model); tok=AutoTokenizer.from_pretrained(path); tok._dec=is_dec(c.model); tx=(u.title.map(soft_lower) if c.lower else u.title.astype(str)).tolist()
    raw=tokenize(tok,tx,c.maxlen); cnt=np.bincount(np.concatenate([np.array(r) for r in raw]),minlength=len(tok)); pad=None
    keep=np.array(sorted(set(np.where(cnt>0)[0])|base_keep(tok))); pad=pad_of(tok,keep); assert is_dec(c.model) or pad==tok.pad_token_id
    ids=encode(tok,tx,keep,c.maxlen)
    if c.split=='hold':
        tri=hold_train_idx(u); vai=np.where(u.f.isin(HOLD))[0]
    else: tri=np.arange(len(u)); vai=np.array([],int)
    if c.frac<1: tri=rng.permutation(tri)[:int(len(tri)*c.frac)]
    dec=is_dec(c.model); enc=AutoModel.from_pretrained(path,dtype=torch.bfloat16 if dec else torch.float32); prune(enc,keep)
    if c.init:
        ck=torch.load(os.path.join(ROOT,'runs',c.init),weights_only=False); assert (ck['keep']==keep).all(); print('init',enc.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in ck['enc'].items()},strict=False))
    H=enc.config.hidden_size
    if c.ckpt: enc.gradient_checkpointing_enable()
    if dec:
        from peft import LoraConfig,get_peft_model
        enc=get_peft_model(enc,LoraConfig(r=c.lora,lora_alpha=2*c.lora,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    net=Net(enc,H,dec=dec).cuda(); print('train',len(tri),'val',len(vai),'vocab',len(keep),'params(M)',sum(p.numel() for p in net.parameters())/1e6,flush=True)
    NL=enc.config.num_hidden_layers; gs={}
    for n,p in net.named_parameters():
        if not p.requires_grad: continue
        m=re.search(r'layers?\.(\d+)\.',n); d=0 if n.startswith('fc') else (NL-int(m.group(1)) if m else (NL+1 if 'embed' in n else 1))
        gs.setdefault((d,p.ndim>1),[]).append(p)
    lrs=[c.lr*(c.llrd**d)*(3 if d==0 else 1) for d,_ in gs]
    opt=torch.optim.AdamW([dict(params=v,lr=l,weight_decay=c.wd if k[1] else 0) for (k,v),l in zip(gs.items(),lrs)],fused=True)
    tids=[ids[i] for i in tri]; Y=targets(u,c)[tri].astype(np.float32); W=u.w.values[tri].astype(np.float32)**c.wpow; W/=W.mean()
    total=int(len(tri)/c.bs*c.epochs); wu=int(.08*total); step=0; t0=time.time(); run=0; ema=None
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:s/max(1,wu) if s<wu else .02+.98*.5*(1+math.cos(math.pi*(s-wu)/max(1,total-wu))))
    while step<total:
        for b in batches(tids,c.bs,rng):
            net.train()
            with torch.autocast('cuda',dtype=torch.bfloat16): z=net(*collate(tids,b,pad,'cuda'))
            y=torch.tensor(Y[b]).cuda(); w=torch.tensor(W[b]).cuda(); y=y*(1-c.smooth)+c.smooth*.5
            l=(F.binary_cross_entropy_with_logits(z.float(),y,reduction='none')*w).mean(); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step+=1; run+=l.detach()
            if step%500==0: print(f'step {step}/{total} loss {run.item()/500:.4f} {step*c.bs/(time.time()-t0):.0f}/s vram {torch.cuda.max_memory_allocated()/1e9:.1f}G',flush=True); run=0
            if len(vai) and step%(total//2+1)==0: report(tag+f'@{step}',u.iloc[vai],predict(net,[ids[i] for i in vai],pad,'cuda'))
            if step>=total: break
    if len(vai):
        p=predict(net,[ids[i] for i in vai],pad,'cuda'); np.save(os.path.join(ROOT,'runs',f'val_{tag}.npy'),p); s=report(tag,u.iloc[vai],p,mins=round((time.time()-t0)/60,1))
        with open(os.path.join(ROOT,'results.tsv'),'a') as f: f.write(f'{tag}\t{s:.5f}\t{torch.cuda.max_memory_allocated()/1e9:.1f}\t{json.dumps(vars(c))}\n')
    if dec: net.enc=net.enc.merge_and_unload()
    if c.save or not len(vai):
        torch.save(dict(state={k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},keep=keep,args=vars(c)),os.path.join(ROOT,'runs',f'{c.split}_{tag}.pt')); print('SAVED',tag,flush=True)
if __name__=='__main__': main()
