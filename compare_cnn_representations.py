"""CNN controlled representation and architecture experiment, training groups only.
Place beside train_cnn_baseline.py and optimize_cnn_training.py.
Existing regularized checkpoints reused; no validation/test audio or final fit.
"""
import argparse, io, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import train_cnn_baseline as b
import optimize_cnn_training as o

ROOT=b.ROOT; SRC=o.OUT; OUT=ROOT/'results/ml_cnn_representations'
# All alternatives use the regularized training recipe. No hyperparameter search.
SETTINGS={'Mel3':('mel','three'), 'LinearFull3':('linear_full','three'),
          'LinearLow3':('linear_low','three'), 'ACF3':('acf','three'),
          'Mel2':('mel','two'), 'MelWide3':('mel','wide')}
POLICIES={'cal4':(.04,None),'cal2':(.02,None),'group4':(.04,.04)}
LAGS=np.arange(3,131); EPS=1e-12

def require(ok,msg): b.require(ok,msg)

def representations(x):
    require(x.shape==(b.FS,) and np.isfinite(x).all(),'Invalid waveform')
    fr=np.lib.stride_tricks.sliding_window_view(x,b.N)[::b.H]
    p=abs(np.fft.rfft(fr*b.WIN,axis=1))**2/(b.FS*np.sum(b.WIN**2));p[:,1:-1]*=2
    # Equal-width bins: 4 FFT bins per band, last band includes Nyquist.
    full=p[:,:512].reshape(len(fr),128,4).sum(2);full[:,-1]+=p[:,512]
    low=p[:,:128]
    # Integrated power per band, then log. Low branch changes coverage and resolution.
    full=10*np.log10(np.maximum(full.T*(b.FS/b.N),EPS))
    low=10*np.log10(np.maximum(low.T*(b.FS/b.N),EPS))
    # Linear (not circular) ACF of demeaned frames; energy-normalized, no label or peak search.
    z=fr-fr.mean(1,keepdims=True)
    a=np.fft.irfft(abs(np.fft.rfft(z,n=2*b.N,axis=1))**2,n=2*b.N,axis=1)
    ac=np.divide(a[:,LAGS],a[:,0,None],out=np.zeros((len(fr),len(LAGS))),where=a[:,0,None]>EPS).T
    result=dict(linear_full=full,linear_low=low,acf=ac)
    require(all(v.shape==(b.M,b.FRAMES) and np.isfinite(v).all() for v in result.values()),'Invalid representation')
    return {k:v.astype(np.float32) for k,v in result.items()}

class Two(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.BatchNorm2d(8),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2))
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d((4,2)),nn.Flatten(),nn.Linear(128,32),nn.ReLU(),nn.Dropout(.4),nn.Linear(32,1))
    def forward(self,x):return self.head(self.features(x)).squeeze(1)

def network(arch):
    if arch=='two':return Two()
    m=b.CNN();m.head[4].p=.4
    if arch=='wide':m.features[0]=nn.Conv2d(1,8,(7,3),padding=(3,1))
    return m

def tensor(X,mask,c,sd):return torch.from_numpy(((X[mask]-c)/sd)[:,None])

def train(X,y,g,fi,ca,he,arch,device,seed,epochs=b.EPOCHS,verbose=True):
    require(np.all(fi.astype(int)+ca.astype(int)+he.astype(int)==1),'Mask leakage')
    gs=[set(g[m]) for m in (fi,ca,he)];require(not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]),'Group leakage')
    torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    c=float(X[fi].mean(dtype=np.float64));sd=max(float(X[fi].std(dtype=np.float64)),1e-6)
    xf,xc,xh=[tensor(X,m,c,sd) for m in (fi,ca,he)]
    yf=torch.from_numpy(y[fi].astype(np.float32));wf=torch.from_numpy(o.weights(y[fi],g[fi],False));yc=torch.from_numpy(y[ca].astype(np.float32))
    pos=float((~y[fi]).sum()/y[fi].sum());eval_loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    model=network(arch).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loader=DataLoader(TensorDataset(xf,yf,wf),batch_size=b.BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    hist=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for a,z,w in loader:
            a,z,w=a.to(device),z.to(device),w.to(device);opt.zero_grad();v=(nn.functional.binary_cross_entropy_with_logits(model(a),z,reduction='none')*w).mean();v.backward();opt.step();total+=float(v.detach())*len(z)
        cs=b.score(model,xc,device)
        hist.append(dict(epoch=epoch,fit_loss=total/len(yf),cal_loss=float(eval_loss(torch.from_numpy(cs),yc)),cal_auc=roc_auc_score(y[ca],cs)))
        if verbose and epoch in (1,4,8,epochs): print(f'  epoch {epoch}/{epochs}: fit={hist[-1]["fit_loss"]:.4f}, cal AUC={hist[-1]["cal_auc"]:.4f}',flush=True)
    hs=b.score(model,xh,device);require(np.isfinite(cs).all() and np.isfinite(hs).all(),'Nonfinite logits')
    return model.cpu(),c,sd,cs,hs,hist

def self_test():
    x=.2*np.sin(2*np.pi*220*np.arange(b.FS)/b.FS);z=representations(x);s=representations(np.zeros(b.FS));require(np.all(s['acf']==0) and np.all(s['linear_full']==-120),'Silence')
    require(abs(np.argmax(z['linear_low'].mean(1))*b.FS/b.N-220)<b.FS/b.N,'Linear tone mapping')
    require(abs(np.argmax(z['acf'].mean(1)[50:])+LAGS[50]-100)<=2,'ACF periodicity')
    require(np.allclose(z['acf'],representations(x*.5)['acf'],atol=1e-5),'ACF scale')
    require(np.allclose(z['linear_low'][z['linear_low']>-95]-representations(x*.5)['linear_low'][z['linear_low']>-95],6.0206,atol=.002),'Power scaling')
    y=np.tile([False,True],12);f=np.repeat([1,2,3],8);g=np.array([f'{k}_{int(v)}' for k,v in zip(f,y)]);X=np.random.default_rng(42).normal(size=(24,b.M,b.FRAMES)).astype(np.float32)
    for arch in ('three','two','wide'):
        m,c,sd,cs,hs,h=train(X,y,g,f==1,f==2,f==3,arch,torch.device('cpu'),42,1,False)
        require(hs.shape==(8,) and len(h)==1 and np.allclose(hs,b.score(m,tensor(X,f==3,c,sd),torch.device('cpu'))),'Inference parity')
    X2=X.copy();X2[f==3]+=100;y2=y.copy();y2[f==3]=~y2[f==3]
    a=train(X,y,g,f==1,f==2,f==3,'two',torch.device('cpu'),42,1,False);z=train(X2,y2,g,f==1,f==2,f==3,'two',torch.device('cpu'),42,1,False)
    require(a[1]==z[1] and a[2]==z[2] and np.array_equal(a[3],z[3]) and all(torch.equal(v,z[0].state_dict()[k]) for k,v in a[0].state_dict().items()),'Held perturbation leakage')
    print('CNN representation checks (tone, silence, scale, architectures, GT/held isolation): PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4);self_test()
    if args.self_test:return
    require(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');require(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device)
    start=time.perf_counter();cpu=time.process_time();proto=json.loads((SRC/'protocol.json').read_text());require(all(b.sha(ROOT/p)==v for p,v in proto['hashes'].items()),'Prior source hashes changed')
    inputs=[Path(__file__).resolve(),SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'logits.csv',SRC/'metrics.csv',SRC/'learning_curves.csv',*(SRC/f'Regularized_fold_{k}.pt' for k in range(1,6)),*(ROOT/p for p in proto['hashes'])];hashes={str(p.relative_to(ROOT)):b.sha(p) for p in inputs}
    d,mel=b.load();saved=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True);require(d.equals(saved[d.columns]),'Prior audio/fold parity')
    X={'mel':mel,**{k:np.empty_like(mel) for k in ('linear_full','linear_low','acf')}}
    for i,r in enumerate(d.itertuples()):
        raw=(b.AUDIO/r.filename).read_bytes();require(hashlib.sha256(raw).hexdigest()==r.audio_sha256,'Audio changed');fs,x=wavfile.read(io.BytesIO(raw));require(fs==b.FS and x.dtype==np.int16 and x.shape==(b.FS,),'Bad WAV')
        for k,v in representations(x.astype(np.float64)/32768).items():X[k][i]=v
        if (i+1)%400==0 or i+1==len(d):print(f'Alternative representations {i+1}/{len(d)}',flush=True)
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);old=pd.read_csv(SRC/'logits.csv');old=old[old.model=='Regularized'];hist0=pd.read_csv(SRC/'learning_curves.csv');hist0=hist0[hist0.model=='Regularized']
    OUT.mkdir(parents=True,exist_ok=False);folds=[];hist=[];scores=[];rocs=[];decisions={};times=[];groups=[];metrics=[];params={}
    for name,(rep,arch) in SETTINGS.items():
        params[name]=sum(p.numel() for p in network(arch).parameters());print(f'\n{name}: {rep}, {params[name]} parameters',flush=True)
        for policy in POLICIES:decisions[name,policy]=np.zeros(len(d),bool)
        for k in range(1,6):
            c0=time.process_time();t0=time.perf_counter();he=f==k;cid=k%5+1;ca=f==cid;fi=~(he|ca);print(f'  held {k}/5, calibration {cid}',flush=True)
            if name=='Mel3':
                ck=torch.load(SRC/f'Regularized_fold_{k}.pt',map_location='cpu',weights_only=True);require(ck['held_fold']==k and ck['cal_fold']==cid,'Checkpoint identity');c=float(ck['center']);sd=float(ck['scale']);require(np.isclose(c,X[rep][fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(sd,X[rep][fi].std(dtype=np.float64),atol=1e-5),'Normalization parity');m=network(arch).to(device);m.load_state_dict(ck['state_dict']);cs,hs=[b.score(m,tensor(X[rep],mask,c,sd),device) for mask in (ca,he)];m.cpu()
                for role,mask,s in [('calibration',ca,cs),('held',he,hs)]:
                    q=old[(old.outer_fold==k)&(old.role==role)].set_index('filename');require(q.index.is_unique and set(q.index)==set(d.filename[mask]),'Prior logit IDs');require(np.allclose(s,q.loc[d.filename[mask],'logit'].to_numpy(),atol=.002,rtol=.0001),'Regularized logit parity')
                for r in hist0[hist0.outer_fold==k].to_dict('records'):hist.append(dict(model=name,outer_fold=k,epoch=r['epoch'],fit_loss=r['fit_objective'],cal_loss=r['cal_loss'],cal_auc=r['cal_auc']))
            else:
                m,c,sd,cs,hs,h=train(X[rep],y,g,fi,ca,he,arch,device,b.SEED+k);hist.extend(dict(model=name,outer_fold=k,**r) for r in h)
            thresholds={};auc=roc_auc_score(y[he],hs);pauc=roc_auc_score(y[he],hs,max_fpr=.05);fa,pd_,_=roc_curve(y[he],hs);rocs.append((name,fa,pd_))
            for policy,(limit,cap) in POLICIES.items():
                t=o.calibrate(cs,y[ca],g[ca],limit,cap);p=hs>t;thresholds[policy]=t;decisions[name,policy][he]=p
                if name=='Mel3':require(np.array_equal(p,saved[f'Regularized:{policy}'].to_numpy()[he]),'Prior decision mismatch')
                folds.append(dict(model=name,policy=policy,outer_fold=k,cal_fold=cid,threshold=t,cal_PFA=float(np.mean(cs[~y[ca]]>t)),AUC=auc,pAUC=pauc,**b.metrics(y[he],p,g[he])))
            for role,mask,s in [('calibration',ca,cs),('held',he,hs)]:
                scores.extend(dict(model=name,outer_fold=k,role=role,filename=d.filename.iloc[i],label=d.label.iloc[i],group=g[i],logit=float(v)) for i,v in zip(np.flatnonzero(mask),s))
            torch.save(dict(state_dict=m.state_dict(),center=c,scale=sd,representation=rep,architecture=arch,held_fold=k,cal_fold=cid,thresholds=thresholds),OUT/f'{name}_fold_{k}.pt')
            times.append(dict(model=name,outer_fold=k,reused=name=='Mel3',process_CPU_seconds=time.process_time()-c0,wall_seconds=time.perf_counter()-t0))
    ff=pd.DataFrame(folds);ref=decisions['Mel3','cal2']
    for (name,policy),p in decisions.items():
        r=b.metrics(y,p,g);q=ff[(ff.model==name)&(ff.policy==policy)];metrics.append(dict(model=name,policy=policy,parameters=params[name],**r,mean_pAUC=q.pAUC.mean(),pooled_ok=r['PFA']<=.05,worst_ok=r['worst_PFA']<=.10,recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in np.unique(g):
            mask=g==k;groups.append(dict(model=name,policy=policy,group=k,label=d.label[mask].iloc[0],clips=int(mask.sum()),rate=float(p[mask].mean())))
    require(all(b.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed');mm=pd.DataFrame(metrics);gg=pd.DataFrame(groups);hh=pd.DataFrame(hist)
    for name,tab in [('metrics',mm),('group_rates',gg),('fold_metrics',ff),('learning_curves',hh),('logits',pd.DataFrame(scores)),('timing',pd.DataFrame(times))]:tab.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d,pd.DataFrame({f'{n}:{p}':v for (n,p),v in decisions.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(hashes=hashes,settings=SETTINGS,policies=POLICIES,epochs=b.EPOCHS,seed=b.SEED,device=str(device),torch=str(torch.__version__),scope='post-test extension, training only, no selection or final fit'),indent=2))
    cols=['model','policy','parameters','PD','PFA','FN','FP','worst_PD','worst_PFA','mean_pAUC','pooled_ok','worst_ok'];print('\nMATCHED CAL2\n'+mm[mm.policy=='cal2'][cols].round(4).to_string(index=False));print('\nALL FIXED CONTROLS\n'+mm[cols].round(4).to_string(index=False));print('\nB01 / D14 (cal2)\n'+gg[(gg.policy=='cal2')&gg.group.isin(['background_block_01','drone_interval_14'])].pivot(index='model',columns='group',values='rate').round(4).to_string());print('\nPAIRED VS MEL3 CAL2\n'+mm[mm.policy=='cal2'][['model','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False));print(f'\nSaved {OUT}; wall {time.perf_counter()-start:.1f}s; process CPU {time.process_time()-cpu:.1f}s. CPU time sums threads; wall time may include suspension. No validation/test audio or final fit.')
    plots(X,d,y,mm,gg,hh,rocs,not args.no_show)

def plots(X,d,y,mm,gg,hh,rocs,show):
    fig,ax=plt.subplots(2,4,figsize=(14,6),layout='constrained');ix=[np.flatnonzero(y)[0],np.flatnonzero(~y)[0]]
    for row,i in enumerate(ix):
        for a,(rep,z) in zip(ax[row],X.items()):
            extent=(0,b.FRAMES*b.H/b.FS,0,128);im=a.imshow(z[i],origin='lower',aspect='auto',extent=extent,vmin=-1 if rep=='acf' else -120,vmax=1 if rep=='acf' else -40);a.set(title=f'{rep}: {d.label.iloc[i]}',xlabel='Frame hop time [s]',ylabel='Band / lag index');fig.colorbar(im,ax=a,shrink=.75)
    fig.savefig(OUT/'01_representations.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained');markers={'cal4':'o','cal2':'s','group4':'v'}
    for j,(name,_) in enumerate(SETTINGS.items(),1):
        q=mm[mm.model==name];color=f'C{j-1}'
        for _,r in q.iterrows():
            for a,x in zip(ax,[r.PFA,r.worst_PFA]):a.scatter(x*100,r.PD*100,c=color,marker=markers[r.policy]);a.annotate(str(j),(x*100,r.PD*100),xytext=(4,3),textcoords='offset points',fontsize=8)
        ax[0].scatter([],[],c=color,label=f'{j}: {name}')
    for policy,marker in markers.items():ax[1].scatter([],[],c='gray',marker=marker,label=policy)
    for a,l,lab in zip(ax,[5,10],['Pooled PFA [%]','Worst group PFA [%]']):a.axvline(l,c='k',ls='--');a.set(xlabel=lab,ylabel='PD [%]');a.grid(alpha=.2);a.legend()
    fig.savefig(OUT/'02_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained');grid=np.linspace(0,.1,201)
    for name in SETTINGS:
        rr=[pd_[np.searchsorted(fa,grid,side='right')-1] for n,fa,pd_ in rocs if n==name];ax[0].plot(grid*100,np.mean(rr,axis=0)*100,label=name);h=hh[hh.model==name].groupby('epoch').cal_loss.mean();ax[1].plot(h.index,h,label=name)
    ax[0].axvline(5,c='k',ls='--');ax[0].set(xlabel='PFA [%]',ylabel='Mean fold PD [%]',title='Held ROC: descriptive only');ax[1].set(xlabel='Epoch',ylabel='Calibration BCE');[a.legend() for a in ax];fig.savefig(OUT/'03_roc_learning.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(14,7),layout='constrained')
    for a,label in zip(ax,['drone','background']):
        q=gg[(gg.policy=='cal2')&(gg.label==label)].pivot(index='group',columns='model',values='rate').reindex(columns=list(SETTINGS));q.index=[i.split('_')[-1] for i in q.index];q.mul(100).plot.bar(ax=a);a.set(title=label,xlabel='Group',ylabel='Rate [%]');a.tick_params(axis='x',rotation=0)
        if label=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.savefig(OUT/'04_groups.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

if __name__=='__main__':main()
