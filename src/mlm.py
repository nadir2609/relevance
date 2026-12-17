"""Domain-adaptive masked-LM on training headlines (pruned vocab). 'hold' uses only non-holdout, purged rows."""
import argparse
from train import *
from transformers import AutoModelForMaskedLM
def main():
    A=argparse.ArgumentParser(); a=A.add_argument; a('--model'); a('--epochs',type=float,default=3); a('--lr',type=float,default=5e-5); a('--bs',type=int,default=64); a('--split',default='hold'); a('--lower',type=int,default=0); a('--seed',type=int,default=0); c=A.parse_args(); print(vars(c),flush=True)
    random.seed(c.seed); np.random.seed(c.seed); torch.manual_seed(c.seed); rng=np.random.RandomState(c.seed)
    u=load_unique(); path=os.path.join(ROOT,'models',c.model); tok=AutoTokenizer.from_pretrained(path); tx=(u.title.map(soft_lower) if c.lower else u.title.astype(str)).tolist()
    raw=tok(tx,truncation=True,max_length=48)['input_ids']; cnt=np.bincount(np.concatenate([np.array(r) for r in raw]),minlength=len(tok)); keep=np.array(sorted(set(np.where(cnt>0)[0])|set(range(5))|set(tok.all_special_ids)))
    ids=encode(tok,tx,keep,48); tri=np.where(np.load(os.path.join(D,'purge_hold.npy')))[0] if c.split=='hold' else np.arange(len(u)); ids=[ids[i] for i in tri]
    mask=int(np.where(keep==tok.mask_token_id)[0][0]); sp=torch.tensor([int(np.where(keep==s)[0][0]) for s in set(tok.all_special_ids)]).cuda(); pad=tok.pad_token_id
    M=AutoModelForMaskedLM.from_pretrained(path,dtype=torch.float32); rob='roberta' in c.model; enc=M.roberta if rob else M.model
    dec=M.lm_head.decoder if rob else M.decoder; bias=nn.Parameter(dec.bias.data[keep].clone()); prune(enc,keep)
    head=(lambda h:M.lm_head.layer_norm(F.gelu(M.lm_head.dense(h)))) if rob else M.head
    emb=enc.get_input_embeddings(); enc.cuda(); (M.lm_head if rob else M.head).cuda(); bias=nn.Parameter(bias.data.cuda())
    hp=(list(M.lm_head.dense.parameters())+list(M.lm_head.layer_norm.parameters())) if rob else list(M.head.parameters())
    ps=list({id(p):p for p in list(enc.parameters())+hp+[bias]}.values()); opt=torch.optim.AdamW(ps,lr=c.lr,weight_decay=.01,fused=True)
    total=int(len(ids)/c.bs*c.epochs); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,s/(.06*total))*max(0,1-s/total)); st=0; run=0; t0=time.time()
    while st<total:
        for b in batches(ids,c.bs,rng):
            enc.train(); x,m=collate(ids,b,pad,'cuda'); r=torch.rand(x.shape,device='cuda'); sel=(r<.15)&m.bool()&~torch.isin(x,sp)
            if not sel.any(): continue
            y=x[sel]; z=x.clone(); q=torch.rand(x.shape,device='cuda'); z[sel&(q<.8)]=mask; rr=sel&(q>.9); z[rr]=torch.randint(5,len(keep),(int(rr.sum()),),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16): h=enc(input_ids=z,attention_mask=m).last_hidden_state[sel]; lo=head(h)@emb.weight.T+bias
            l=F.cross_entropy(lo.float(),y); l.backward(); nn.utils.clip_grad_norm_(ps,1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); st+=1; run+=l.detach()
            if st%500==0: print(f'mlm {st}/{total} loss {run.item()/500:.3f} {st*c.bs/(time.time()-t0):.0f}/s vram {torch.cuda.max_memory_allocated()/1e9:.1f}',flush=True); run=0
            if st>=total: break
    n=f'mlm_{c.split}_{c.model}_l{c.lower}.pt'; torch.save(dict(enc={k:v.half() if v.is_floating_point() else v for k,v in enc.state_dict().items()},keep=keep),os.path.join(ROOT,'runs',n)); print('SAVED',n)
if __name__=='__main__': main()
