"""Final bounded CNN-guided acoustic feature study. Run beside the corrected
 evaluate_cnn_feature_discovery.py. No downloads or changes to prior results.
All five domains are development-exposed; held-domain tests are exploratory.
"""
from pathlib import Path
import argparse, json, time, sys, platform, zipfile, tempfile
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as TF
from scipy.signal import stft
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluate_cnn_feature_discovery as c

OUT=c.ROOT/'results/domain_invariant_acoustic_features'
ARMS=('raw','normalized','normalized_aug','conditional_adversarial')
LOW=[(80,150),(150,220),(220,300)]
LOW_NAMES=[f'{a}-{b}Hz' for a,b in LOW]
LOW_CAND=[f'{b}:{k}' for b in LOW_NAMES for k in c.KINDS]
CAND=c.CAND+LOW_CAND
FREQ=c.FREQ['linear']
LAMBDA=.2
ORIGINAL_MAPS=c.maps_and_concepts

def expanded_maps(x):
    m,concept=ORIGINAL_MAPS(x)
    f,_,z=stft(x,c.FS,window='hann',nperseg=4096,noverlap=3072,boundary=None,padded=False)
    p=np.abs(z)**2; floor=median_filter(p,size=(15,1),mode='nearest'); total=p.sum(0)
    for (lo,hi),b in zip(LOW,LOW_NAMES):
        mask=(f>=lo)&(f<hi); e=p[mask].sum(0);log=10*np.log10(e+c.EPS)
        concept[b+':absolute']=float(np.median(log));concept[b+':relative']=float(np.median(e/(total+c.EPS)))
        concept[b+':contrast']=float(np.median(np.maximum(10*np.log10((p[mask]+c.EPS)/(floor[mask]+c.EPS)),0).mean(0)))
        concept[b+':variation']=float(np.std(log))
    c.require(np.isfinite(list(concept.values())).all(),'Invalid low-band features')
    return m,concept

def preprocess(x,arm):
    # Center each already clipped log-power map: approximate gain invariance,
    # not exact under clipping, flooring, quantization or microphone saturation.
    return x if arm=='raw' else x-x.mean(axis=(-2,-1),keepdims=True)

def perturb(x,rng):
    # Smooth frequency response in log-power units; digital proxy only.
    u=np.linspace(-1,1,x.shape[-2],dtype=np.float32)[None,None,:,None]
    n=len(x); shape=(n,1,1,1)
    gain=rng.uniform(-12,12,shape);tilt=rng.uniform(-6,6,shape)*u
    ripple=rng.uniform(-4,4,shape)*np.cos(np.pi*u+rng.uniform(-np.pi,np.pi,shape))
    return np.clip(x+(gain+tilt+ripple)/60,-1,1).astype(np.float32)

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,scale):ctx.scale=scale;return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):return -ctx.scale*grad,None

def train(x,q,tr,arm,epochs,device,seed):
    torch.manual_seed(seed);net=c.Net().to(device);rng=np.random.default_rng(seed);aug=np.random.default_rng(seed+100000)
    lab=q.label.eq('drone').to_numpy(np.float32);domains=q.domain.to_numpy();heads=nn.ModuleDict();targets={}
    if arm=='conditional_adversarial':
        for k in (0,1):
            ds=sorted(set(domains[tr][lab[tr]==k]));heads[str(k)]=nn.Linear(64,len(ds));targets[k]=np.array([ds.index(d) if d in ds else -1 for d in domains])
    heads.to(device);opt=torch.optim.AdamW(list(net.parameters())+list(heads.parameters()),lr=.002,weight_decay=.0001);w=c.weights(q.iloc[tr]);hist=[]
    for e in range(epochs):
        net.train();heads.train();losses=[];dl=[];sample=rng.choice(tr,len(tr),replace=True,p=w)
        for ix in np.array_split(sample,max(1,int(np.ceil(len(sample)/32)))):
            raw=x[ix]; raw=perturb(raw,aug) if arm in ('normalized_aug','conditional_adversarial') else raw
            xx=torch.from_numpy(preprocess(raw,arm)).to(device);yy=torch.from_numpy(lab[ix]).to(device)
            opt.zero_grad(set_to_none=True);s,emb,_=net(xx,True);loss=TF.binary_cross_entropy_with_logits(s,yy);domloss=loss.new_zeros(())
            if arm=='conditional_adversarial':
                terms=[]
                for k in (0,1):
                    mask=yy.eq(k)
                    if mask.any() and heads[str(k)].out_features>1:
                        y=torch.from_numpy(targets[k][ix][lab[ix]==k]).long().to(device)
                        terms.append(TF.cross_entropy(heads[str(k)](Reverse.apply(emb[mask],LAMBDA)),y))
                if terms:domloss=torch.stack(terms).mean()
            (loss+domloss).backward();opt.step();losses.append(loss.item());dl.append(domloss.item())
        hist.append((float(np.mean(losses)),float(np.mean(dl))))
    return net.eval(),heads,hist

def infer(net,x,arm,device):return c.infer(net,preprocess(x,arm),device)

def interventions(net,x,arm,device,ref,full=False):
    scores={}
    for (lo,hi),b in zip(c.BANDS,c.BN):
        mask=(FREQ>=lo)&(FREQ<hi)
        if mask.any():
            a=x.copy();a[:,:,mask,:]=ref[:,:,mask,:];scores[b]=infer(net,a,arm,device)[0]
    if full:
        u=np.linspace(-1,1,x.shape[-2],dtype=np.float32)[None,None,:,None]
        for g in (-12,12):scores[f'gain_{g:+d}dB']=infer(net,np.clip(x+g/60,-1,1),arm,device)[0]
        for g in (-12,12):scores[f'tilt_{g:+d}dB_end_to_end']=infer(net,np.clip(x+g*u/120,-1,1),arm,device)[0]
        scores['time_shuffle']=infer(net,x[:,:,:,np.random.default_rng(c.SEED).permutation(x.shape[-1])],arm,device)[0]
    return scores

def candidates(bands):
    return [v for v in CAND if v.split(':')[0] in bands or ('80-300Hz' in bands and v.split(':')[0] in LOW_NAMES)]

def run(q,x,out,epochs,device,seeds,only=None,reps=250):
    pred=[];hist=[];selection=[];attr=[];probes=[];splits=[];features=[];runtime=[]
    for si,(name,protocol,tr,ca,ev) in enumerate(c.partitions(q)):
        if only is not None and name not in only:continue
        c.validate_split(q,tr,ca,ev);cq=q.iloc[ca];eq=q.iloc[ev];ref=np.median(x[tr],axis=(0,3),keepdims=True).astype(np.float32)
        splits.append(dict(split=name,train=sorted(set(q.iloc[tr].group_key)),calibration=sorted(set(cq.group_key)),evaluation=sorted(set(eq.group_key))))
        # Same DSP control universe, same source calibration for every arm/seed.
        control=c.select_dsp(cq,CAND); low=c.select_dsp(cq,LOW_CAND+['80-300Hz:'+k for k in c.KINDS]);
        for col in LOW_CAND+['80-300Hz:'+k for k in c.KINDS]:
            for d,z in eq.groupby('domain'):
                features.append(dict(split=name,protocol=protocol,domain=d,feature=col,AUC_positive_direction=c.auc(z.label.eq('drone'),z[col])))
        for seed in seeds:
            for arm in ARMS:
                tag=f'{name}__s{seed}__{arm}';t=time.perf_counter();net,heads,loss=train(x,q,tr,arm,epochs,device,seed+si);runtime.append(dict(model=tag,train_seconds=time.perf_counter()-t));
                hist.extend(dict(model=tag,epoch=i+1,class_loss=v[0],domain_loss=v[1]) for i,v in enumerate(loss))
                torch.save({'net':net.state_dict(),'domain_heads':heads.state_dict(),'arm':arm,'seed':seed+si},out/(tag+'.pt'))
                sc,ec=infer(net,x[ca],arm,device);se,ee=infer(net,x[ev],arm,device)
                ac=interventions(net,x[ca],arm,device,ref);ae=interventions(net,x[ev],arm,device,ref,True)
                for role,z,s,alts in [('calibration',cq,sc,ac),('evaluation',eq,se,ae)]:
                    attr.extend(dict(split=name,protocol=protocol,seed=seed,arm=arm,role=role,**r) for r in c.attribution(z,s,alts))
                rank=sorted([(c.macro_auc(cq,sc)-c.macro_auc(cq,ac[b]),b) for b in ac],reverse=True);bands=[b for _,b in rank[:2]]
                guided=c.select_dsp(cq,candidates(bands));scores={'CNN':(sc,se)}
                for method,(_,col,sign) in [('guided_DSP',guided),('DSP_only',control),('low_only',low)]:
                    cs=sign*cq[col].to_numpy();es=sign*eq[col].to_numpy();scores[method]=(cs,es);fc,fe,pars=c.fuse_harmonic(cq,eq,col,sign);scores[method+'_harmonic']=(fc,fe)
                    selection.append(dict(model=tag,split=name,protocol=protocol,seed=seed,arm=arm,method=method,concept=col,sign=sign,calibration_AUC=c.macro_auc(cq,cs),fusion_calibration_AUC=c.macro_auc(cq,fc),bands=';'.join(bands),rank=json.dumps(rank),fusion_scale=json.dumps(pars)))
                for k in c.BASE:scores[k+'_frozen']=(cq[k].to_numpy(),eq[k].to_numpy());scores[k+'_calibrated']=(cq[k].to_numpy(),eq[k].to_numpy())
                for method,(cs,es) in scores.items():
                    th=0. if method.endswith('_frozen') else c.threshold(cq,cs)
                    z=eq[['domain','filename','group','group_key','label','stratum','fold']].copy();z=z.assign(split=name,protocol=protocol,seed=seed,arm=arm,method=method,score=es,threshold=th,decision=es>th);pred.append(z)
                if protocol=='pooled':probes.extend(dict(split=name,seed=seed,arm=arm,**r) for r in c.domain_probe(cq,eq,ec,ee))
                print(f'{tag}: class loss {loss[-1][0]:.3f}, domain loss {loss[-1][1]:.3f}; guided {guided[1]} ({guided[2]:+d}); {time.perf_counter()-t:.1f}s',flush=True)
    p=pd.concat(pred,ignore_index=True);c.write(out/'splits.json',splits)
    results=[];cond=[];boot=[];rng=np.random.default_rng(c.SEED)
    for keys,z in p.groupby(['protocol','seed','arm','domain','method']):
        proto,seed,arm,d,method=keys;c.require(z.filename.is_unique,'Duplicate prediction');y=z.label.eq('drone').to_numpy();dec=z.decision.to_numpy(bool);n=y.sum();m=(~y).sum();pd_=dec[y].mean() if n else np.nan;pf=dec[~y].mean() if m else np.nan
        aa=[];ww=[]
        for _,g in z.groupby('split'):
            yy=g.label.eq('drone');w=int(yy.sum()*(~yy).sum())
            if w:aa.append(c.auc(yy,g.score));ww.append(w)
        results.append(dict(protocol=proto,seed=seed,arm=arm,domain=d,method=method,PD=pd_,PFA=pf,BA=(pd_+1-pf)/2,AUC=np.average(aa,weights=ww) if ww else np.nan,TP=int(dec[y].sum()),FP=int(dec[~y].sum()),positive_windows=int(n),negative_windows=int(m),groups=z.group_key.nunique()))
        for st,g in z.groupby('stratum'):cond.append(dict(protocol=proto,seed=seed,arm=arm,domain=d,method=method,stratum=st,windows=len(g),groups=g.group_key.nunique(),positive_rate=g.decision.mean()))
    for (proto,seed,d),z in p.groupby(['protocol','seed','domain']):
        if d=='DDL':continue
        wide=z.pivot(index=['split','filename','group_key','label'],columns=['arm','method'],values='score').reset_index();y=wide['label'].eq('drone').to_numpy();f=wide['split'].to_numpy();groups=[v.index.to_numpy() for _,v in wide.groupby('group_key')];draws=[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(reps)]
        def delta(ix,a,b):
            av=[];wv=[]
            for k in np.unique(f[ix]):
                j=ix[f[ix]==k];yy=y[j];w=int(yy.sum()*(~yy).sum())
                if w:av.append(c.auc(yy,a[j])-c.auc(yy,b[j]));wv.append(w)
            return np.average(av,weights=wv) if wv else np.nan
        pairs=[((a,'CNN'),('raw','CNN')) for a in ARMS[1:]]+[((a,'guided_DSP'),(a,'DSP_only')) for a in ARMS]+[((a,'guided_DSP_harmonic'),(a,'DSP_only_harmonic')) for a in ARMS]+[(('conditional_adversarial','CNN'),('normalized_aug','CNN'))]
        for a,b in pairs:
            v=wide[a].to_numpy();w=wide[b].to_numpy();vals=np.array([delta(ix,v,w) for ix in draws]);vals=vals[np.isfinite(vals)];lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else (np.nan,np.nan);boot.append(dict(protocol=proto,seed=seed,domain=d,arm=':'.join(a),reference=':'.join(b),delta=delta(np.arange(len(y)),v,w),lo=lo,hi=hi,valid_replicates=len(vals),groups=len(groups)))
    tabs={k:pd.DataFrame(v) for k,v in [('metrics',results),('conditions',cond),('selection',selection),('interventions',attr),('domain_probe',probes),('loss',hist),('low_band_diagnostic',features),('bootstrap',boot),('timing',runtime)]};tabs['predictions']=p
    for k,v in tabs.items():v.to_csv(out/(k+'.csv'),index=False)
    figures(tabs,out);return tabs

def figures(t,out):
    m=t['metrics'];h=m[m.protocol=='leave_domain_out'];
    def save(fig,name):c.save(fig,out,name)
    fig,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,proto in enumerate(['pooled','leave_domain_out']):
        z=m[(m.protocol==proto)&(m.method=='CNN')]
        for j,k in enumerate(['AUC','PFA']):
            v=z.pivot_table(index='domain',columns='arm',values=k,aggfunc='mean').reindex(index=c.DOMAINS,columns=ARMS);v.plot.bar(ax=ax[i,j],ylim=(0,1),rot=15,title=f'{proto} | CNN {k} (seed mean)');ax[i,j].legend(fontsize=8)
    save(fig,'01_cnn_transfer.png')
    fig,ax=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for a,arm in zip(ax.ravel(),ARMS):
        z=h[h.arm==arm];v=z.pivot_table(index='domain',columns='method',values='AUC').reindex(index=c.BINARY,columns=['CNN','guided_DSP','DSP_only','low_only','guided_DSP_harmonic','DSP_only_harmonic','Harmonic_frozen']);v.plot.bar(ax=a,ylim=(0,1),rot=15,title=arm);a.legend(fontsize=7)
    save(fig,'02_dsp_transfer.png')
    fig,ax=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for a,arm in zip(ax.ravel(),ARMS):
        z=t['interventions'];z=z[(z.arm==arm)&(z.protocol=='leave_domain_out')&(z.role=='evaluation')];v=z.pivot_table(index='intervention',columns='domain',values='AUC_drop').reindex(columns=c.BINARY);im=a.imshow(v,vmin=-.4,vmax=.4,cmap='coolwarm',aspect='auto');a.set(xticks=range(4),xticklabels=c.BINARY,yticks=range(len(v)),yticklabels=v.index,title=arm);a.tick_params(labelsize=8)
    fig.colorbar(im,ax=ax);save(fig,'03_interventions.png')
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');z=t['domain_probe']
    if len(z):z.pivot_table(index='label',columns='arm',values='balanced_accuracy').reindex(columns=ARMS).plot.bar(ax=ax,ylim=(0,1),rot=0,title='Within-label held-group domain probe')
    save(fig,'04_domain_probe.png')
    fig,ax=plt.subplots(figsize=(10,7),layout='constrained');z=t['low_band_diagnostic'];v=z[z.protocol=='leave_domain_out'].pivot_table(index='feature',columns='domain',values='AUC_positive_direction').reindex(columns=c.BINARY);im=ax.imshow(v,vmin=0,vmax=1,cmap='coolwarm',aspect='auto');ax.set(xticks=range(4),xticklabels=c.BINARY,yticks=range(len(v)),yticklabels=v.index,title='Low-band diagnostic | positive direction (not target-selected)');fig.colorbar(im,ax=ax);save(fig,'05_low_bands.png')
    fig,ax=plt.subplots(2,2,figsize=(15,9),layout='constrained')
    for a,arm in zip(ax.ravel(),ARMS):
        z=h[(h.arm==arm)&h.method.isin(['CNN','guided_DSP','guided_DSP_harmonic','Harmonic_frozen','DSP_only_harmonic'])]
        for method,g in z.groupby('method'):a.scatter(g.PFA,g.PD,s=24,label=method,alpha=.7)
        a.axvline(.05,ls=':',color='gray');a.set(xlim=(0,1),ylim=(0,1),xlabel='PFA',ylabel='PD',title=arm);a.legend(fontsize=7)
    save(fig,'06_operating_points.png')
    fig,ax=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for a,dom in zip(ax.ravel(),c.BINARY):
        z=t['bootstrap'];z=z[(z.domain==dom)&(z.protocol=='leave_domain_out')].reset_index(drop=True)
        if len(z):
            yy=np.arange(len(z));a.hlines(yy,z.lo,z.hi);a.scatter(z.delta,yy,s=14);a.set_yticks(yy,[f'{r.arm} vs {r.reference} / {r.seed}' for r in z.itertuples()],fontsize=5.5);a.axvline(0,ls=':',color='gray')
        a.set_title(dom)
    save(fig,'07_bootstrap.png')

def selftest():
    rng=np.random.default_rng(c.SEED);rows=[];maps=[];t=np.arange(c.FS)/c.FS
    for d in c.DOMAINS:
        for f in range(3):
            for label in (['drone'] if d=='DDL' else ['drone','background']):
                for n in range(2):
                    x=rng.normal(0,.01,c.FS)+(0.02*np.sin(2*np.pi*190*t) if label=='drone' else 0);m,co=expanded_maps(x);maps.append(m['linear']);rows.append(dict(domain=d,filename=f'{d}_{f}_{label}_{n}',group=f'{f}_{label}',group_key=f'{d}|{f}_{label}',fold=f,label=label,stratum=label,V1=float(label=='drone'),Harmonic=float(label=='drone'),high_original=float(label=='drone'),**co))
    q=pd.DataFrame(rows);x=np.stack(maps)[:,None];a=np.array([[[[.2,.3],[.4,.5]]]],np.float32);c.require(np.allclose(preprocess(a,'normalized'),preprocess(a+.1,'normalized'),atol=1e-6),'Gain center');a=torch.tensor([1.],requires_grad=True);Reverse.apply(a,.2).sum().backward();c.require(abs(a.grad.item()+.2)<1e-6,'Gradient reversal');c.require(np.isfinite(list(expanded_maps(np.zeros(c.FS))[1].values())).all(),'Silence')
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);tabs=run(q,x,out,1,'cpu',[c.SEED],only={'pooled_fold0','held_SEU','held_DDL'},reps=10);c.require(tabs['metrics'].query("domain=='DDL'").AUC.isna().all(),'DDL AUC');c.require(len(list(out.glob('*.png')))==7,'Figures');c.require(len(list(out.glob('*.pt')))==12,'Checkpoints')
    print('Synthetic end-to-end: gain centering, gradient reversal, low bands, 12 models, splits, DDL, probes, interventions, bootstrap, figures: PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');ap.add_argument('--seeds',type=int,nargs='+',default=[c.SEED,c.SEED+1000]);ap.add_argument('--out',type=Path,default=OUT);ap.add_argument('--selftest',action='store_true');args=ap.parse_args();c.require(args.epochs>0 and args.threads>0 and len(set(args.seeds))==len(args.seeds) and len(args.seeds)>0,'Invalid settings');torch.set_num_threads(args.threads)
    if args.selftest:selftest();return
    start=time.perf_counter();device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device;c.require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');out=args.out.resolve();c.require(not out.exists() or not any(out.iterdir()),'Output must be empty; choose another --out to preserve results');out.mkdir(parents=True,exist_ok=True)
    c.maps_and_concepts=expanded_maps
    try:q,maps,h=c.load_real()
    finally:c.maps_and_concepts=ORIGINAL_MAPS
    c.check(__file__,h);q.to_csv(out/'feature_inventory.csv',index=False);x=maps.pop('linear');del maps
    tabs=run(q,x,out,args.epochs,device,args.seeds)
    for p,s in h.items():c.require(c.sha(p)==s,'Original input changed: '+str(p))
    m=tabs['metrics'];summary=m.groupby(['protocol','arm','domain','method'])[['AUC','PD','PFA','BA']].agg(['mean','min','max']);summary.columns=['_'.join(v) for v in summary.columns];summary.to_csv(out/'seed_summary.csv');txt=summary.reset_index();txt=txt[(txt.protocol=='leave_domain_out')&txt.method.isin(['CNN','guided_DSP','guided_DSP_harmonic','DSP_only','low_only','Harmonic_frozen'])];(out/'summary.txt').write_text(txt.round(4).to_string(index=False),encoding='utf-8')
    proto=dict(scope='Exploratory: all five domains development-exposed; no fresh independent test',arms=ARMS,seeds=args.seeds,epochs=args.epochs,device=device,torch=torch.__version__,python=sys.version,platform=platform.platform(),elapsed_seconds=time.perf_counter()-start,source='existing CNN loader, linear maps only, fixed architecture and matched weighted sampling',normalization='subtract clip mean in already clipped log-power maps; approximate digital gain invariance',augmentation='training only: random +/-12 dB gain, +/-6 dB endpoint tilt and +/-4 dB smooth ripple; synthetic digital frequency response proxy',adversarial='class-conditional domain heads, training domains only, gradient reversal 0.2; DDL contributes positives only',low_bands=LOW,low_features='4096-point STFT, absolute and relative power, local spectral contrast and log-energy temporal variation',selection='top 2 calibration macro-AUC loss bands; 80-300 expands to 3 subbands; same candidate universe for DSP-only control; direction and feature chosen on calibration only',threshold='worst calibration negative domain/stratum empirical 95% threshold strict >; fixed original thresholds retained',uncertainty='paired group bootstrap 250 resamples per seed; conditional on fit, not simultaneous intervals; seed summaries not independent datasets',inputs={str(p):s for p,s in h.items()},outputs={p.name:c.sha(p) for p in out.iterdir() if p.is_file()})
    c.write(out/'protocol.json',proto)
    with zipfile.ZipFile(out/'review_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.png','.csv','.json','.txt') and p.name not in ('predictions.csv','feature_inventory.csv'):z.write(p,p.name)
    print((out/'summary.txt').read_text(encoding='utf-8'));print(f'Saved {out}; elapsed {time.perf_counter()-start:.1f}s. Previous inputs unchanged.',flush=True)

if __name__=='__main__':main()
