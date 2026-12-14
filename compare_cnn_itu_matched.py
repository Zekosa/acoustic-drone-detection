"""Fixed 2x2 frontend/architecture control. ITU training partition only.
This is not a new deployment model or independent test. Run from repo root.
Uses our existing Depth4 and ITU benchmark implementations unchanged.
"""
import argparse, hashlib, io, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import train_cnn_baseline as b
import optimize_cnn_architecture as a
import benchmark_itu_cnn as itu

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ml_cnn_itu_matched'
ARCHS=('Depth4','ITU'); FRONTS=('Depth','ITU'); LIMITS=(.02,.04)
SEED=2026; EPOCHS=12; BATCH=32
req=itu.req

def network(arch):
    return a.network(a.SETTINGS['Depth4']) if arch=='Depth4' else itu.ITUCNN()

def margin(model,x):
    z=model(x)
    return z if z.ndim==1 else z[:,1]-z[:,0]

@torch.inference_mode()
def score(model,x,device):
    model.eval()
    return torch.cat([margin(model,v.to(device)).cpu() for v in x.split(BATCH)]).numpy()

def fit(X,y,g,f,k,arch,device,epochs=EPOCHS):
    ca=f==k%5+1; he=f==k; tr=~(ca|he)
    sets=[set(g[m]) for m in (tr,ca,he)]
    req(not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),'Group leakage')
    req(all(np.unique(y[m]).size==2 for m in (tr,ca,he)),'Class missing')
    center=float(X[tr].mean(dtype=np.float64)); scale=max(float(X[tr].std(dtype=np.float64)),1e-6)
    def tensor(m):return torch.from_numpy(((X[m]-center)/scale).astype(np.float32)[:,None])
    xf,xc,xh=[tensor(m) for m in (tr,ca,he)]
    yt=y[tr]; weight=np.where(yt,.5/yt.mean(),.5/(~yt).mean()).astype(np.float32)
    torch.manual_seed(SEED+k)
    if device.type=='cuda':torch.cuda.manual_seed_all(SEED+k)
    model=network(arch).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    dl=DataLoader(TensorDataset(xf,torch.from_numpy(yt.astype(np.float32)),torch.from_numpy(weight)),batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED+k))
    hist=[]
    for ep in range(1,epochs+1):
        model.train(); total=0.
        for x,t,w in dl:
            x,t,w=x.to(device),t.to(device),w.to(device);opt.zero_grad()
            loss=(nn.functional.binary_cross_entropy_with_logits(margin(model,x),t,reduction='none')*w).mean()
            loss.backward();opt.step();total+=float(loss.detach())*len(t)
        cs=score(model,xc,device)
        hist.append(dict(epoch=ep,fit_loss=total/len(yt),cal_AUC=float(roc_auc_score(y[ca],cs))))
        if ep in (1,4,8,epochs): print(f'  epoch {ep}/{epochs} loss={hist[-1]["fit_loss"]:.4f} cal AUC={hist[-1]["cal_AUC"]:.4f}',flush=True)
    hs=score(model,xh,device)
    req(np.isfinite(cs).all() and np.isfinite(hs).all(),'Invalid scores')
    return dict(state={n:v.detach().cpu() for n,v in model.state_dict().items()},center=center,scale=scale,cal=torch.from_numpy(cs),held=torch.from_numpy(hs),history=hist)

def complexity(arch,shape):
    model=network(arch).eval(); macs=[]; hooks=[]
    def hook(m,args,z):
        if isinstance(m,nn.Conv2d): macs.append(z.numel()*m.in_channels//m.groups*m.kernel_size[0]*m.kernel_size[1])
        else:macs.append(z.numel()*m.in_features)
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):hooks.append(m.register_forward_hook(hook))
    x=torch.zeros(1,1,*shape)
    with torch.inference_mode():model(x)
    for h in hooks:h.remove()
    with torch.inference_mode():
        for _ in range(5):model(x)
        ts=[]
        for _ in range(20):
            t=time.perf_counter();model(x);ts.append((time.perf_counter()-t)*1000)
    return dict(parameters=sum(p.numel() for p in model.parameters()),conv_linear_MACs=sum(macs),input_values=int(np.prod(shape)),cpu_forward_median_ms=float(np.median(ts)))

def checksums():
    h={}
    for line in (itu.AUDIO/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            v,n=line.strip().split(maxsplit=1);h[n.lstrip('*').removeprefix('./')]=v.lower()
    return h

def load_maps(d):
    h=checksums(); X={'Depth':np.empty((len(d),128,83),np.float32),'ITU':np.empty((len(d),128,32),np.float32)}; hashes=[]
    for j,r in enumerate(d.itertuples()):
        p=(itu.AUDIO/r.filename).resolve();req(p.is_relative_to(itu.AUDIO.resolve()),'Unsafe path')
        raw=p.read_bytes();v=hashlib.sha256(raw).hexdigest();req(h.get(r.filename)==v,'Audio checksum mismatch');hashes.append(v)
        fs,x=wavfile.read(io.BytesIO(raw));req(fs==22050 and x.dtype==np.int16 and x.shape==(22050,),'Bad WAV')
        X['Depth'][j]=b.logmel(x.astype(np.float64)/32768)
        X['ITU'][j]=itu.representation(itu.librosa.resample(x.astype(np.float32)/32768,orig_sr=fs,target_sr=itu.FS,res_type='soxr_hq'))
        if (j+1)%400==0 or j+1==len(d):print(f'Paired audio maps {j+1}/{len(d)}',flush=True)
    return X,hashlib.sha256(''.join(hashes).encode()).hexdigest()

def selftest():
    t=np.arange(22050)/22050;x=.1*np.sin(2*np.pi*440*t)
    maps=[b.logmel(x),itu.representation(itu.librosa.resample(x.astype(np.float32),orig_sr=22050,target_sr=16000,res_type='soxr_hq'))]
    for arch,count in [('Depth4',23665),('ITU',389314)]:
        m=network(arch).eval();req(sum(p.numel() for p in m.parameters())==count,'Parameter mismatch')
        with torch.inference_mode():
            for z in maps:req(margin(m,torch.from_numpy(z[None,None])).shape==(1,),'Output shape')
    rng=np.random.default_rng(42); f=np.repeat(np.arange(1,6),4); y=np.tile([False,True],10);g=np.array([f'{k}_{int(v)}' for k,v in zip(f,y)])
    X=rng.normal(size=(20,128,32)).astype(np.float32);device=torch.device('cpu')
    r=fit(X,y,g,f,1,'Depth4',device,1); X2=X.copy();X2[f==1]+=10;y2=y.copy();y2[f==1]=~y2[f==1]
    s=fit(X2,y2,g,f,1,'Depth4',device,1)
    req(r['center']==s['center'] and r['scale']==s['scale'] and torch.equal(r['cal'],s['cal']) and all(torch.equal(v,s['state'][k]) for k,v in r['state'].items()),'Held leakage')
    req(itu.thresh(np.array([1.,1.,0.]),np.array([False,False,True]),.02)==1.,'Strict ties')
    print('Matched CNN checks (shapes, parameter counts, held isolation, ties): PASS')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args()
    req(args.threads>0,'Invalid thread count');torch.set_num_threads(args.threads);selftest()
    if args.self_test:return
    req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device)
    paths=[Path(__file__),Path(b.__file__),Path(a.__file__),Path(itu.__file__),Path(a.o.__file__),Path(a.r.__file__),itu.MANIFEST,itu.FOLDS,itu.AUDIO/'SHA256SUMS']
    for folder,name in [('ml_cnn_validation','frozen_cnn_candidates.json'),('ml_itu_cnn_validation','frozen_itu_candidates.json')]:
        p=ROOT/'results'/folder/name;h=p.parent/'freeze.sha256';req(itu.sha(p)==h.read_text().strip(),'Frozen configuration mismatch');paths += [p,h,p.parent/'selection.json']
    hashes={str(p.relative_to(ROOT)):itu.sha(p) for p in paths}
    d=itu.load_meta();X,ah=load_maps(d);y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy()
    protocol=dict(scope='training-only exploratory matched factorial; not deployment selection',hashes=hashes,audio_hash=ah,epochs=EPOCHS,batch=BATCH,seed=SEED,limits=list(LIMITS),device=str(device),threads=args.threads,torch=str(torch.__version__),numpy=np.__version__,librosa=itu.librosa.__version__)
    pp=OUT/'protocol.json'
    if OUT.exists():req(args.resume and json.loads(pp.read_text())==protocol,'Existing output: use --resume with identical protocol')
    else:OUT.mkdir(parents=True);itu.write(pp,protocol)
    rows=[]; folds=[]; groups=[]; history=[]; costs=[]; roc=[]; decisions=d[['filename','label','group','outer_fold']].copy()
    for arch in ARCHS:
        for front in FRONTS:
            name=f'{arch}_{front}'; print(name,flush=True);costs.append(dict(model=name,**complexity(arch,X[front].shape[1:])))
            preds={l:np.zeros(len(y),bool) for l in LIMITS}; scores=np.full(len(y),np.nan); pa=[]
            for k in range(1,6):
                ca=f==k%5+1;he=f==k;p=OUT/f'{name}_fold{k}.pt'
                if p.exists():
                    r=torch.load(p,map_location='cpu',weights_only=True);req(r['protocol']==itu.sha(pp) and r['name']==name and r['fold']==k,'Checkpoint mismatch')
                else:
                    r=fit(X[front],y,g,f,k,arch,device);r.update(protocol=itu.sha(pp),name=name,fold=k);tmp=p.with_suffix('.tmp');torch.save(r,tmp);tmp.replace(p)
                cs=r['cal'].numpy();hs=r['held'].numpy();req(cs.shape==(ca.sum(),) and hs.shape==(he.sum(),),'Score shape');scores[he]=hs
                pa.append(roc_auc_score(y[he],hs,max_fpr=.05));fr,dr,_=roc_curve(y[he],hs);roc.extend(dict(model=name,fold=k,PFA=u,PD=v) for u,v in zip(fr,dr))
                history.extend(dict(model=name,fold=k,**v) for v in r['history'])
                for l in LIMITS:
                    threshold=itu.thresh(cs,y[ca],l);req(np.mean(cs[~y[ca]]>threshold)<=l+1e-12,'Calibration cap');pr=hs>threshold;preds[l][he]=pr
                    folds.append(dict(model=name,fold=k,limit=l,threshold=threshold,**itu.metrics(y[he],pr,g[he])))
                print(f'  fold {k}/5 complete',flush=True)
            req(np.isfinite(scores).all(),'Incomplete scores');decisions[name+'_logit']=scores
            for l,p in preds.items():
                rows.append(dict(model=name,architecture=arch,frontend=front,limit=l,mean_pAUC=float(np.mean(pa)),**itu.metrics(y,p,g)))
                decisions[f'{name}_cal{int(l*100)}']=p
                for gr in np.unique(g):
                    m=g==gr;groups.append(dict(model=name,limit=l,group=gr,label='drone' if y[m][0] else 'background',rate=float(p[m].mean())))
    req(all(itu.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed')
    m=pd.DataFrame(rows);cost=pd.DataFrame(costs);gr=pd.DataFrame(groups)
    for n,df in [('metrics',m),('fold_metrics',pd.DataFrame(folds)),('group_rates',gr),('learning_curves',pd.DataFrame(history)),('roc',pd.DataFrame(roc)),('complexity',cost),('outer_decisions',decisions)]:df.to_csv(OUT/f'{n}.csv',index=False)
    print('\nMATCHED FACTORIAL (exploratory)\n',m[['model','limit','PD','PFA','FN','FP','worst_PD','worst_PFA','mean_pAUC']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nSINGLE NETWORK CPU FORWARD ONLY (excludes frontend)\n',cost.to_string(index=False))
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name,q in m.groupby('model'):
        for z in q.itertuples():
            for aa,key in zip(ax,['PFA','worst_PFA']):aa.scatter(100*getattr(z,key),100*z.PD,marker='o' if z.limit==.02 else '^',label=f'{name} cal{int(z.limit*100)}')
    for aa,key,v in zip(ax,['Pooled PFA [%]','Worst group PFA [%]'],[5,10]):aa.axvline(v,color='k',ls='--');aa.set(xlabel=key,ylabel='PD [%]');aa.grid(alpha=.2)
    ax[1].legend(fontsize=7);fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for aa,label in zip(ax,['drone','background']):
        q=gr[(gr.limit==.02)&(gr.label==label)].pivot(index='group',columns='model',values='rate');q.index=[v.split('_')[-1] for v in q.index];q.mul(100).plot.bar(ax=aa);aa.set(title=label,ylabel='Rate [%]');aa.tick_params(axis='x',rotation=0)
    fig.savefig(OUT/'02_group_rates.png',dpi=150)
    print(f'Saved {OUT}. No validation/test audio or final fit. Frozen models unchanged.')
    if not args.no_show:plt.show()

if __name__=='__main__':main()
