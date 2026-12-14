"""ITU CustomCNN architecture adaptation to our fixed group-disjoint development folds.
Reference: Muhaci roglu & Akgul, SIU 2026, DOI 10.1109/SIU71813.2026.11636719.
Source: https://github.com/imm-hub/acoustic-drone-dcl/blob/main/run_paper_experiment_4models.py
Not a reproduction of their hybrid training dataset or published test result.
Run from project root: python benchmark_itu_cnn.py [--no-show] [--threads 4]
Use --resume to resume a matching interrupted run. No published val/test audio read.
"""
import argparse, copy, hashlib, io, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from scipy.io import wavfile
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'data/manifest.csv'
FOLDS=ROOT/'results/dsp_reference_v1/final_dsp_fusion/outer_decisions.csv'
AUDIO=ROOT/'data/itu'
OUT=ROOT/'results/ml_itu_cnn_benchmark'
CNN=ROOT/'results/ml_cnn_validation'
EPOCHS=30; BATCH=32; SEED=42; FS=16000; N=2048; H=512; M=128
POLICIES={'argmax':None,'cal2':.02,'cal4':.04}

def req(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)

def representation(x):
    x=np.asarray(x,dtype=np.float32)
    x=np.pad(x,(0,max(0,FS-len(x))))[:FS]
    p=librosa.feature.melspectrogram(y=x,sr=FS,n_fft=N,hop_length=H,n_mels=M,window='hann',center=True,pad_mode='constant',power=2.,htk=False,norm='slaney')
    z=librosa.power_to_db(p,ref=np.max,amin=1e-10,top_db=80)
    a=(z-z.min())/(z.max()-z.min()+1e-8)
    req(a.shape==(128,32) and np.isfinite(a).all(),'Invalid Mel representation')
    return a.astype(np.float32)

class ITUCNN(nn.Module):
    def __init__(self):
        super().__init__(); layers=[]
        for i,(a,b) in enumerate(zip([1,32,64,128],[32,64,128,256])):
            layers.extend([nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU()])
            if i<3: layers.append(nn.MaxPool2d(2))
        self.backbone=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.5),nn.Linear(256,2))
    def forward(self,x): return self.classifier(self.backbone(x))

def thresh(s,y,lim):
    bg=np.sort(s[~y])[::-1]; req(len(bg)>0 and 0<=lim<1,'Bad threshold inputs')
    return float(bg[int(np.floor(len(bg)*lim+1e-10))])

def metrics(y,p,g):
    tp=int((y&p).sum()); fn=int((y&~p).sum()); fp=int((~y&p).sum()); tn=int((~y&~p).sum())
    pd_=tp/(tp+fn); fa=fp/(fp+tn)
    dr=[]; bg=[]
    for k in np.unique(g):
        ix=g==k; req(np.unique(y[ix]).size==1,'Mixed label group'); (dr if y[ix][0] else bg).append(float(p[ix].mean()))
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,PD=pd_,PFA=fa,BA=(pd_+1-fa)/2,accuracy=(tp+tn)/len(y),F1=2*tp/(2*tp+fp+fn),macro_PD=float(np.mean(dr)),worst_PD=min(dr),worst_PFA=max(bg),pooled_ok=fa<=.05,worst_ok=max(bg)<=.10)

@torch.inference_mode()
def infer(model,x,y,device):
    model.eval(); logits=[]; loss=0
    for a,b in zip(x.split(BATCH),y.split(BATCH)):
        v=model(a.to(device)); loss+=float(nn.functional.cross_entropy(v,b.to(device),reduction='sum')); logits.append(v.cpu())
    z=torch.cat(logits).numpy(); s=z[:,1]-z[:,0]; req(np.isfinite(s).all(),'Nonfinite output')
    return s,loss/len(y)

def fit(X,y,f,k,device,epochs=EPOCHS):
    cal_k=k%5+1; a=(f!=k)&(f!=cal_k); c=f==cal_k; h=f==k
    req(not np.any(a&c|a&h|c&h) and all(np.unique(y[m]).size==2 for m in [a,c,h]),'Split error')
    torch.manual_seed(SEED)
    if device.type=='cuda': torch.cuda.manual_seed_all(SEED)
    model=ITUCNN().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    def t(m): return torch.from_numpy(X[m,None]),torch.from_numpy(y[m].astype(np.int64))
    xf,yf=t(a); xc,yc=t(c); xh,yh=t(h)
    loader=DataLoader(TensorDataset(xf,yf),batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    best=-1.; patience=0; hist=[]; state=None
    for ep in range(1,epochs+1):
        model.train(); total=0.; correct=0
        for x,b in loader:
            x,b=x.to(device),b.to(device); opt.zero_grad(); z=model(x); loss=nn.functional.cross_entropy(z,b); loss.backward(); opt.step()
            total+=float(loss.detach())*len(b); correct+=int((z.argmax(1)==b).sum())
        s,cl=infer(model,xc,yc,device); acc=float(np.mean((s>0)==y[c])); sch.step()
        hist.append(dict(epoch=ep,fit_loss=total/len(yf),fit_accuracy=correct/len(yf),cal_loss=cl,cal_accuracy=acc,cal_AUC=float(roc_auc_score(y[c],s))))
        print(f'  epoch {ep:2d}/{epochs} fit_loss={total/len(yf):.4f} cal_loss={cl:.4f} cal_acc={acc:.4f}',flush=True)
        if acc>best:
            best=acc; best_ep=ep; patience=0; state={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
        else: patience+=1
        if patience>=10: break
    model.load_state_dict(state); cs,_=infer(model,xc,yc,device); hs,_=infer(model,xh,yh,device)
    thresholds={p:0. if l is None else thresh(cs,y[c],l) for p,l in POLICIES.items()}
    for p,l in POLICIES.items():
        if l is not None: req(np.mean(cs[~y[c]]>thresholds[p])<=l+1e-12,'Calibration cap exceeded')
    return dict(state=state,best_epoch=best_ep,cal_scores=cs,held_scores=hs,thresholds=thresholds,history=hist,cal_fold=cal_k)

def selftest():
    z=representation(np.zeros(FS)); req(np.all(z==0),'Silence')
    t=np.arange(FS)/FS; s=np.sin(2*np.pi*440*t).astype(np.float32)*.1
    a=representation(s); b=representation(s*.5)
    req(np.allclose(a,b,atol=.002),'Relative amplitude invariance')
    freqs=librosa.mel_frequencies(n_mels=M+2,fmin=0,fmax=FS/2)[1:-1]
    req(abs(freqs[np.argmax(a[:,4:-4].mean(1))]-440)<70,'Tone mapping')
    m=ITUCNN(); req(sum(p.numel() for p in m.parameters())==389314,'Architecture size'); req(m(torch.zeros(2,1,128,32)).shape==(2,2),'Shape')
    req(thresh(np.array([1.,1.,0.]),np.array([False,False,True]),.1)==1.,'Ties')
    rng=np.random.default_rng(42); f=np.repeat(np.arange(1,6),4); y=np.tile([False,True],10); X=rng.random((20,128,32),dtype=np.float32)
    r=fit(X,y,f,1,torch.device('cpu'),1); req(r['held_scores'].shape==(4,) and r['best_epoch']==1,'Fit smoke')
    print('ITU CNN checks (silence, tone, gain, architecture, strict threshold, supervised fit): PASS')

def load_meta():
    meta=pd.read_csv(MANIFEST); folds=pd.read_csv(FOLDS)[['filename','label','group','outer_fold']]
    tr=meta.loc[meta.partition.eq('train'),['filename','label','group']].copy()
    req(len(tr)==3844 and tr.filename.is_unique and folds.filename.is_unique and set(tr.filename)==set(folds.filename),'IDs mismatch')
    d=tr.merge(folds,on=['filename','label','group'],validate='one_to_one').sort_values('filename').reset_index(drop=True)
    req(len(d)==3844 and d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Counts mismatch')
    req(not set(d.group)&set(meta.loc[~meta.partition.eq('train'),'group']),'Partition group leakage')
    req(set(d.outer_fold)==set(range(1,6)) and d.groupby('group').outer_fold.nunique().max()==1 and d.groupby('group').label.nunique().max()==1,'Group split mismatch')
    return d

def load_audio(d):
    X=np.empty((len(d),128,32),np.float32); hashes=[]
    for i,r in enumerate(d.itertuples()):
        p=(AUDIO/r.filename).resolve(); req(p.is_relative_to(AUDIO.resolve()),'Unsafe path'); raw=p.read_bytes(); hashes.append(hashlib.sha256(raw).hexdigest()); fs,x=wavfile.read(io.BytesIO(raw))
        req(fs==22050 and x.dtype==np.int16 and x.shape==(22050,),f'Bad WAV {r.filename}')
        # Same resampler as librosa.load in current librosa; decode PCM16 explicitly.
        z=librosa.resample(x.astype(np.float32)/32768,orig_sr=fs,target_sr=FS,res_type='soxr_hq')
        X[i]=representation(z)
        if (i+1)%400==0 or i+1==len(d): print(f'ITU Log-Mel {i+1}/{len(d)}',flush=True)
    return X,hashes

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--self-test',action='store_true'); ap.add_argument('--no-show',action='store_true'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); args=ap.parse_args()
    req(args.threads>0,'Invalid threads'); torch.set_num_threads(args.threads); selftest()
    if args.self_test: return
    req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable'); device=torch.device(args.device)
    start=time.perf_counter(); cpu=time.process_time()
    files=[MANIFEST,FOLDS,Path(__file__).resolve(),CNN/'frozen_cnn_candidates.json',CNN/'selection.json',CNN/'freeze.sha256']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}; req(sha(files[3])==files[5].read_text().strip(),'CNN freeze mismatch')
    req(not OUT.exists() or args.resume,'Output exists; use --resume or preserve/rename it')
    d=load_meta(); X,ah=load_audio(d); y=d.label.eq('drone').to_numpy(); f=d.outer_fold.to_numpy(); g=d.group.to_numpy()
    protocol=dict(scope='ITU architecture adaptation; training partition only; post-test exploratory',hashes=hashes,audio_hash=hashlib.sha256(''.join(ah).encode()).hexdigest(),epochs=EPOCHS,seed=SEED,device=str(device),threads=args.threads,torch=str(torch.__version__),librosa=librosa.__version__,numpy=np.__version__,policies=POLICIES)
    OUT.mkdir(exist_ok=True,parents=True); pp=OUT/'protocol.json'
    if pp.exists(): req(json.loads(pp.read_text())==protocol,'Resume protocol differs')
    else: write(pp,protocol)
    d['audio_sha256']=ah; d.to_csv(OUT/'training_ids.csv',index=False)
    scores=np.full(len(y),np.nan); decisions={p:np.zeros(len(y),bool) for p in POLICIES}; foldrows=[]; history=[]; rocs=[]
    for k in range(1,6):
        h=f==k; c=f==k%5+1; cp=OUT/f'fold_{k}.pt'
        if cp.exists():
            req(args.resume,'Existing checkpoint'); r=torch.load(cp,map_location='cpu',weights_only=False); req(r['protocol_sha256']==sha(pp),'Resume checkpoint protocol differs')
            m=ITUCNN(); m.load_state_dict(r['state']); m.to(device); s,_=infer(m,torch.from_numpy(X[h,None]),torch.from_numpy(y[h].astype(np.int64)),device); req(np.allclose(s,r['held_scores'],atol=1e-5,rtol=1e-5),'Resume held inference mismatch')
        else:
            print(f'Fold {k}/5; fit={int((~h&~c).sum())}, calibration={c.sum()}, held={h.sum()}',flush=True); r=fit(X,y,f,k,device); r['protocol_sha256']=sha(pp); tmp=cp.with_suffix('.tmp'); torch.save(r,tmp); tmp.replace(cp)
        scores[h]=r['held_scores']; history.extend(dict(fold=k,**v) for v in r['history'])
        for p,l in POLICIES.items():
            t=r['thresholds'][p]; decisions[p][h]=scores[h]>t
            foldrows.append(dict(fold=k,cal_fold=r['cal_fold'],best_epoch=r['best_epoch'],policy=p,threshold=t,cal_PFA=float(np.mean(r['cal_scores'][~y[c]]>t)),held_AUC=float(roc_auc_score(y[h],scores[h])),**metrics(y[h],decisions[p][h],g[h])))
        fx,fy,_=roc_curve(y[h],scores[h]); rocs.append((fx,fy))
    req(np.isfinite(scores).all() and all(sha(ROOT/p)==v for p,v in hashes.items()),'Input changed or missing scores')
    met=pd.DataFrame([dict(policy=p,**metrics(y,v,g)) for p,v in decisions.items()]); fm=pd.DataFrame(foldrows); hist=pd.DataFrame(history)
    groups=pd.DataFrame([dict(policy=p,group=k,label=d.loc[g==k,'label'].iloc[0],clips=int((g==k).sum()),rate=float(v[g==k].mean())) for p,v in decisions.items() for k in np.unique(g)])
    for n,t in [('metrics',met),('fold_metrics',fm),('history',hist),('group_rates',groups)]: t.to_csv(OUT/f'{n}.csv',index=False)
    d.assign(logit_margin=scores,**decisions).to_csv(OUT/'outer_decisions.csv',index=False)
    print('\nITU CNN — GROUP-HELD-OUT TRAINING (exploratory)\n'+met.to_string(index=False,float_format=lambda x:f'{x:.4f}')); print('\nFOLD METRICS\n'+fm.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,(a,b) in enumerate(rocs,1): ax[0].plot(a*100,b*100,label=f'Fold {i}')
    ax[0].set(xlim=(0,10),xlabel='PFA [%]',ylabel='PD [%]',title='Held ROC — descriptive only'); ax[0].axvline(5,ls='--',c='k'); ax[0].legend()
    for k,z in hist.groupby('fold'): ax[1].plot(z.epoch,z.cal_loss,label=f'Fold {k}')
    ax[1].set(xlabel='Epoch',ylabel='Calibration CE',title='Calibration loss'); ax[1].legend(); fig.savefig(OUT/'01_roc_learning.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for a,label in zip(ax,['drone','background']):
        groups[groups.label==label].pivot(index='group',columns='policy',values='rate').mul(100).plot.bar(ax=a); a.set(title=label,ylabel='Rate [%]',xlabel=''); a.tick_params(axis='x',labelrotation=45)
        if label=='background': a.axhline(10,ls=':',c='k'); a.axhline(5,ls='--',c='k')
    fig.savefig(OUT/'02_groups.png',dpi=150)
    print(f'Saved {OUT}; invocation wall {time.perf_counter()-start:.1f}s; process CPU {time.process_time()-cpu:.1f}s. No published validation/test audio or final fit.')
    if not args.no_show: plt.show()

if __name__=='__main__': main()
