"""Fixed CNN baseline, ITU training partition only (post-test extension).
Run from project root: python train_cnn_baseline.py [--no-show]
No engineered features, no validation/test audio, no architecture search.
Five rotations: three fit folds, one threshold-calibration fold, one held fold.
"""
import argparse, hashlib, io, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data/manifest.csv'
FOLDS = ROOT / 'results/dsp_reference_v1/final_dsp_fusion/outer_decisions.csv'
AUDIO = ROOT / 'data/itu'
OUT = ROOT / 'results/ml_cnn_baseline'
FS, N, H, M = 22050, 1024, 256, 128
FRAMES = (FS-N)//H+1
EPOCHS, BATCH, SEED, LIMIT = 12, 32, 2026, .04

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def melbank():
    # HTK mel scale, triangular filters; no area normalization.
    mel = lambda hz: 2595*np.log10(1+hz/700)
    hz = lambda m: 700*(10**(m/2595)-1)
    edges = hz(np.linspace(mel(0), mel(FS/2), M+2))
    f = np.fft.rfftfreq(N, 1/FS)
    w = np.maximum(0, np.minimum((f[None,:]-edges[:-2,None])/(edges[1:-1,None]-edges[:-2,None]), (edges[2:,None]-f[None,:])/(edges[2:,None]-edges[1:-1,None])))
    require(np.all(w.sum(1)>0), 'Empty Mel filter')
    return w, edges[1:-1]

BANK, CENTERS = melbank()
WIN = np.hanning(N+1)[:-1]  # periodic Hann

def logmel(x):
    require(x.shape==(FS,) and np.isfinite(x).all(), 'Bad waveform')
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::H]
    p = abs(np.fft.rfft(frames*WIN, axis=1))**2/(FS*np.sum(WIN**2))
    p[:,1:-1] *= 2
    energy = BANK @ p.T * (FS/N)
    z = 10*np.log10(np.maximum(energy, 1e-12))
    require(z.shape==(M,FRAMES) and np.isfinite(z).all(), 'Bad log-Mel output')
    return z.astype(np.float32)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,8,3,padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4,2)),nn.Flatten(),nn.Linear(256,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,x): return self.head(self.features(x)).squeeze(1)

def threshold(scores,y):
    bg=np.sort(scores[~y])[::-1]; require(len(bg)>0,'No calibration background')
    return float(bg[int(np.floor(LIMIT*len(bg)+1e-10))])

def metrics(y,p,g):
    tp=int(np.sum(y&p)); fn=int(np.sum(y&~p)); fp=int(np.sum(~y&p)); tn=int(np.sum(~y&~p))
    pd_=tp/(tp+fn); fa=fp/(fp+tn)
    rates=[(bool(y[g==k][0]),float(p[g==k].mean())) for k in np.unique(g)]
    dr=[r for c,r in rates if c]; bg=[r for c,r in rates if not c]
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,PD=pd_,PFA=fa,BA=(pd_+1-fa)/2,macro_PD=np.mean(dr),worst_PD=min(dr),worst_PFA=max(bg))

def score(model,X,device):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x.to(device)).cpu() for x in X.split(BATCH)]).numpy()

def fit_one(X,y,fit,cal,held,device,seed,epochs=EPOCHS):
    require(not np.any(fit&cal) and not np.any(fit&held) and not np.any(cal&held),'Fold leakage')
    torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    center=float(X[fit].mean(dtype=np.float64)); scale=max(float(X[fit].std(dtype=np.float64)),1e-6)
    def tensor(mask): return torch.from_numpy(((X[mask]-center)/scale)[:,None])
    xf,xc,xh=tensor(fit),tensor(cal),tensor(held)
    yf=torch.from_numpy(y[fit].astype(np.float32)); yc=torch.from_numpy(y[cal].astype(np.float32))
    model=CNN().to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y[fit]).sum()/y[fit].sum()),device=device))
    loader=DataLoader(TensorDataset(xf,yf),batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    history=[]
    for epoch in range(1,epochs+1):
        model.train(); total=0.
        for a,b in loader:
            a,b=a.to(device),b.to(device); opt.zero_grad(); v=loss(model(a),b); v.backward(); opt.step(); total+=float(v.detach())*len(b)
        cs=score(model,xc,device)
        with torch.no_grad(): cl=float(loss(torch.from_numpy(cs).to(device),yc.to(device)))
        history.append(dict(epoch=epoch,fit_loss=total/len(yf),cal_loss=cl,cal_auc=roc_auc_score(y[cal],cs)))
        print(f'  epoch {epoch:2d}/{epochs}: fit loss={total/len(yf):.4f}, calibration loss={cl:.4f}, calibration AUC={history[-1]["cal_auc"]:.4f}',flush=True)
    cs=score(model,xc,device); t=threshold(cs,y[cal]); hs=score(model,xh,device)
    require(np.isfinite(hs).all() and np.mean(cs[~y[cal]]>t)<=LIMIT+1e-12,'Invalid score/threshold')
    return model,center,scale,t,hs,history,cs

def load():
    meta=pd.read_csv(MANIFEST); folds=pd.read_csv(FOLDS)[['filename','label','group','outer_fold']]
    tr=meta.loc[meta.partition.eq('train'),['filename','label','group']].copy()
    require(len(tr)==3844 and tr.filename.is_unique and folds.filename.is_unique and len(folds)==3844,'Training ID count')
    require(set(tr.filename)==set(folds.filename),'Fold IDs differ')
    d=tr.merge(folds,on=['filename','label','group'],validate='one_to_one').sort_values('filename').reset_index(drop=True)
    require(len(d)==3844 and d.label.value_counts().to_dict()=={'drone':3144,'background':700},'Label mismatch')
    require(not set(d.group)&set(meta.loc[~meta.partition.eq('train'),'group']),'Partition group leakage')
    require(set(d.outer_fold)==set(range(1,6)) and d.groupby('group').outer_fold.nunique().max()==1 and d.groupby('group').label.nunique().max()==1,'Group fold mismatch')
    require(all(set(v.label)=={'drone','background'} for _,v in d.groupby('outer_fold')),'Missing fold class')
    X=np.empty((len(d),M,FRAMES),np.float32); hashes=[]
    for i,r in enumerate(d.itertuples()):
        path=(AUDIO/r.filename).resolve(); require(path.is_relative_to(AUDIO.resolve()),'Unsafe path')
        raw=path.read_bytes(); hashes.append(hashlib.sha256(raw).hexdigest()); fs,x=wavfile.read(io.BytesIO(raw))
        require(fs==FS and x.dtype==np.int16 and x.shape==(FS,),f'Bad WAV {r.filename}')
        X[i]=logmel(x.astype(np.float64)/32768)
        if (i+1)%400==0 or i+1==len(d): print(f'Log-Mel {i+1}/{len(d)}',flush=True)
    d['audio_sha256']=hashes
    return d,X

def self_test():
    x=np.sin(2*np.pi*440*np.arange(FS)/FS)*.2; z=logmel(x)
    require(np.allclose(logmel(np.zeros(FS)),-120),'Silence floor')
    require(abs(CENTERS[np.argmax(z.mean(1))]-440)<70,'Tone frequency mapping')
    require(np.allclose(logmel(x*.5)[z>-100]-z[z>-100],20*np.log10(.5),atol=.001),'Power scaling')
    require(threshold(np.array([1.,1.,0.]),np.array([False,False,True]))==1.,'Strict ties')
    rng=np.random.default_rng(42); a=rng.normal(size=(18,M,FRAMES)).astype(np.float32); y=np.tile([False,True],9); f=np.repeat([1,2,3],6)
    m,c,s,t,h,hist,cs=fit_one(a,y,f==1,f==2,f==3,torch.device('cpu'),SEED,1)
    require(h.shape==(6,) and len(hist)==1 and sum(p.numel() for p in m.parameters())>0,'Training smoke')
    print('CNN checks (silence, tone, amplitude, strict threshold, fit/holdout smoke): PASS')

def plots(d,X,y,history,fold_id,models,show):
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for a,i in zip(ax.ravel(),[np.flatnonzero(y)[0],np.flatnonzero(y)[-1],np.flatnonzero(~y)[0],np.flatnonzero(~y)[-1]]):
        im=a.pcolormesh((np.arange(FRAMES)*H+N/2)/FS,np.arange(M),X[i],vmin=-120,vmax=-40,shading='auto');a.set(title=Path(d.filename.iloc[i]).name,xlabel='Time [s]',ylabel='Mel band'); ticks=[0,24,48,72,96,127];a.set_yticks(ticks,[f'{CENTERS[k]:.0f} Hz' for k in ticks])
    fig.colorbar(im,ax=ax,label='Mel band power [dB re 1]');fig.savefig(OUT/'01_logmel_examples.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained'); q=history.groupby('epoch').mean(numeric_only=True)
    ax[0].plot(q.index,q.fit_loss,label='Fit (online)');ax[0].plot(q.index,q.cal_loss,label='Calibration (eval)');ax[0].legend();ax[0].set(xlabel='Epoch',ylabel='Weighted BCE',title='Fixed training schedule');ax[1].plot(q.index,q.cal_auc);ax[1].set(xlabel='Epoch',ylabel='ROC AUC',title='Calibration ranking (diagnostic)');fig.savefig(OUT/'02_learning.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(12,7),layout='constrained');q=d.groupby(['label','group']).decision.agg(['mean','size']).reset_index()
    for a,c in zip(ax,['drone','background']):
        z=q[q.label==c]; v=z['mean'] if c=='drone' else z['mean'];a.bar([i.split('_')[-1] for i in z.group],100*v);a.set(ylabel='Rate [%]',title=c);a.set_ylim(0,105 if c=='drone' else max(12,100*v.max()+2));
        if c=='background':a.axhline(5,ls='--',c='k');a.axhline(10,ls=':',c='k')
    fig.savefig(OUT/'03_group_rates.png',dpi=150)
    model,center,scale=models[0]; i=np.flatnonzero((fold_id==1)&y)[0];model.eval()
    with torch.inference_mode():
        a=torch.from_numpy(((X[i]-center)/scale)[None,None]);act=model.features[:3](a)[0].numpy()
    fig,ax=plt.subplots(2,4,figsize=(12,6),layout='constrained')
    for j,a in enumerate(ax.ravel()):a.imshow(act[j],origin='lower',aspect='auto');a.set_title(f'Channel {j+1}');a.set_xlabel('Frame');a.set_ylabel('Mel band')
    fig.suptitle('First convolutional block activations — one held drone clip');fig.savefig(OUT/'04_learned_activations.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args()
    torch.set_num_threads(4);self_test()
    if args.self_test:return
    require(not OUT.exists(),f'{OUT} exists; preserve or rename it before intentional rerun')
    require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device)
    start=time.perf_counter(); sources={str(p.relative_to(ROOT)):sha(p) for p in (MANIFEST,FOLDS,Path(__file__).resolve())};d,X=load();y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int)
    print(f'{len(d)} clips, {X.shape[1:]} log-Mel, {sum(p.numel() for p in CNN().parameters())} trainable parameters; device={device}',flush=True)
    OUT.mkdir(parents=True,exist_ok=False);dec=np.zeros(len(d),bool);logit=np.full(len(d),np.nan);margin=logit.copy();calrows=[];hist=[];models=[]
    for k in range(1,6):
        cal_id=k%5+1;held=f==k;cal=f==cal_id;fit=~(held|cal)
        print(f'\nHeld fold {k}: fit={fit.sum()}, calibration={cal.sum()}, held={held.sum()}',flush=True)
        model,c,s,t,h,rows,cs=fit_one(X,y,fit,cal,held,device,SEED+k)
        logit[held]=h;margin[held]=h-t;dec[held]=h>t
        hist.extend(dict(outer_fold=k,**r) for r in rows)
        calrows.append(dict(outer_fold=k,cal_fold=cal_id,fit_n=int(fit.sum()),cal_n=int(cal.sum()),threshold=t,cal_PFA=float(np.mean(cs[~y[cal]]>t)),held_AUC=roc_auc_score(y[held],h),**metrics(y[held],dec[held],g[held])))
        model.cpu();models.append((model,c,s));torch.save({'state_dict':model.state_dict(),'center':c,'scale':s,'threshold':t,'held_fold':k,'cal_fold':cal_id},OUT/f'fold_{k}.pt')
    require(np.isfinite(logit).all() and all(sha(ROOT/p)==v for p,v in sources.items()),'Missing score or modified source')
    d['logit']=logit;d['margin']=margin;d['decision']=dec;d.to_csv(OUT/'outer_decisions.csv',index=False)
    history=pd.DataFrame(hist);history.to_csv(OUT/'learning_curves.csv',index=False);folds=pd.DataFrame(calrows);folds.to_csv(OUT/'fold_metrics.csv',index=False)
    total=metrics(y,dec,g);pd.DataFrame([total]).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(sources=sources,seed=SEED,epochs=EPOCHS,batch=BATCH,limit=LIMIT,fs=FS,nfft=N,hop=H,mel=M,torch=str(torch.__version__),device=str(device),protocol='three fit folds, next fold calibration, held fold scoring; training only; fixed epochs'),indent=2))
    print('\nCNN BASELINE — GROUP-HELD-OUT TRAINING (exploratory)\n'+pd.DataFrame([total]).round(4).to_string(index=False));print('\nFOLD METRICS\n'+folds[['outer_fold','cal_fold','cal_PFA','PD','PFA','worst_PD','worst_PFA','held_AUC']].round(4).to_string(index=False));print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.1f}s. No validation/test audio or features read. No final fit.')
    plots(d,X,y,history,f,models,not args.no_show)

if __name__=='__main__':main()
