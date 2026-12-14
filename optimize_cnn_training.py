"""Controlled CNN regularization / group-weight experiment; ITU train only.
Place alongside unchanged train_cnn_baseline.py. No validation/test audio or model selection.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import train_cnn_baseline as b

ROOT=b.ROOT; SRC=b.OUT; OUT=ROOT/'results/ml_cnn_training_optimization'
SETTINGS={'Baseline':(.2,.0001,False),'Regularized':(.4,.01,False),
          'GroupBalanced':(.2,.0001,True),'Combined':(.4,.01,True)}
POLICIES={'cal4':(.04,None),'cal2':(.02,None),'cal1':(.01,None),
          'group6':(.04,.06),'group4':(.04,.04)}

def req(ok,msg): b.require(ok,msg)

def cut(bg,limit):
    bg=np.asarray(bg);req(len(bg)>0 and np.isfinite(bg).all() and 0<=limit<1,'Bad threshold data')
    return float(np.sort(bg)[::-1][int(np.floor(limit*len(bg)+1e-10))])

def calibrate(s,y,g,limit,cap):
    t=cut(s[~y],limit)
    if cap is not None:
        t=max(t,*(cut(s[(~y)&(g==k)],cap) for k in np.unique(g[~y])))
    req(np.mean(s[~y]>t)<=limit+1e-12,'Pooled calibration budget')
    if cap is not None:
        req(all(np.mean(s[(~y)&(g==k)]>t)<=cap+1e-12 for k in np.unique(g[~y])),'Group calibration budget')
    return t

def weights(y,g,balanced):
    # Match the original BCE's total weight for each class (n_background).
    # Group-balanced changes within-class weighting, not class loss mass.
    y=np.asarray(y,bool);g=np.asarray(g);n0=int((~y).sum());n1=int(y.sum());req(min(n0,n1)>0,'Missing class')
    w=np.where(y,n0/n1,1.).astype(np.float64)
    if balanced:
        for c in (False,True):
            groups=np.unique(g[y==c]);
            for k in groups:
                m=(y==c)&(g==k);w[m]=n0/(len(groups)*m.sum())
    req(np.isclose(w[y].sum(),n0) and np.isclose(w[~y].sum(),n0),'Weight mass')
    return w.astype(np.float32)

def fit(X,y,g,fi,ca,he,setting,device,seed,epochs=b.EPOCHS,verbose=True):
    req(np.all(fi.astype(int)+ca.astype(int)+he.astype(int)==1),'Fold partition')
    gs=[set(g[m]) for m in (fi,ca,he)];req(not(gs[0]&gs[1] or gs[0]&gs[2] or gs[1]&gs[2]),'Group leakage')
    dropout,decay,group=setting;torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    c=float(X[fi].mean(dtype=np.float64));sd=max(float(X[fi].std(dtype=np.float64)),1e-6)
    xf,xc,xh=[torch.from_numpy(((X[m]-c)/sd)[:,None]) for m in (fi,ca,he)]
    yf=torch.from_numpy(y[fi].astype(np.float32));wf=torch.from_numpy(weights(y[fi],g[fi],group))
    # Common evaluation weighting based on fit class ratio, for comparable loss curves.
    pos=float((~y[fi]).sum()/y[fi].sum()); eval_loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    yc=torch.from_numpy(y[ca].astype(np.float32));model=b.CNN().to(device);model.head[4].p=dropout
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=decay)
    loader=DataLoader(TensorDataset(xf,yf,wf),batch_size=b.BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    hist=[]
    for e in range(1,epochs+1):
        model.train();total=0.
        for a,z,w in loader:
            a,z,w=a.to(device),z.to(device),w.to(device);opt.zero_grad()
            v=(nn.functional.binary_cross_entropy_with_logits(model(a),z,reduction='none')*w).mean();v.backward();opt.step();total+=float(v.detach())*len(z)
        cs=b.score(model,xc,device)
        hist.append(dict(epoch=e,fit_objective=total/len(yf),cal_loss=float(eval_loss(torch.from_numpy(cs),yc)),cal_auc=roc_auc_score(y[ca],cs)))
        if verbose and e in (1,4,8,epochs):print(f'  epoch {e:2d}/{epochs} | fit={hist[-1]["fit_objective"]:.4f} cal BCE={hist[-1]["cal_loss"]:.4f} AUC={hist[-1]["cal_auc"]:.4f}',flush=True)
    hs=b.score(model,xh,device);req(np.isfinite(hs).all() and np.isfinite(cs).all(),'Nonfinite logits')
    return model.cpu(),c,sd,cs,hs,hist

def self_test():
    y=np.array([0,0,0,0,1,1,1,1],bool);g=np.array(['a','a','a','b','c','c','d','d']);w=weights(y,g,True)
    req(np.isclose(w[g=='a'].sum(),w[g=='b'].sum()),'Group weights');req(np.isclose(w[y].sum(),w[~y].sum()),'Class weights')
    s=np.array([3.,3.,1.,0.,5.,4.,6.,7.]);req(cut(s[~y],.25)==3 and calibrate(s,y,g,.25,0)==3,'Strict tied threshold')
    rng=np.random.default_rng(42);X=rng.normal(size=(24,b.M,b.FRAMES)).astype(np.float32);f=np.repeat([1,2,3],8);yy=np.tile(y,3);gg=np.array([f'{k}_{z}' for k,z in zip(f,np.tile(g,3))]);device=torch.device('cpu')
    m,c,sd,cs,hs,h=fit(X,yy,gg,f==1,f==2,f==3,SETTINGS['Combined'],device,42,epochs=1,verbose=False)
    req(len(cs)==len(hs)==8 and len(h)==1 and sum(p.numel() for p in m.parameters())==14257,'Training smoke')
    xx=torch.from_numpy(((X[f==3]-c)/sd)[:,None]);req(np.allclose(hs,b.score(m,xx,device)),'Checkpoint inference parity')
    # Perturb held data/labels only: the trained model and calibration must not change.
    X2=X.copy();X2[f==3]+=100;yy2=yy.copy();yy2[f==3]=~yy2[f==3]
    m2,c2,sd2,cs2,_,_=fit(X2,yy2,gg,f==1,f==2,f==3,SETTINGS['Combined'],device,42,epochs=1,verbose=False)
    req(c==c2 and sd==sd2 and np.allclose(cs,cs2,atol=1e-6) and all(torch.equal(v,m2.state_dict()[k]) for k,v in m.state_dict().items()),'Held perturbation leaked')
    print('CNN optimization checks (group loss, strict ties, fit isolation, inference): PASS',flush=True)

def run(d,X,saved,device):
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();f=d.outer_fold.to_numpy(int);n=len(d)
    rows=[];hist=[];scores=[];rocs=[];decisions={};checkpoints={}
    for name,setting in SETTINGS.items():
        for policy in POLICIES:decisions[(name,policy)]=np.zeros(n,bool)
        for k in range(1,6):
            he=f==k;cid=k%5+1;ca=f==cid;fi=~(he|ca)
            print(f'\n{name} | held {k}/5 | cal {cid}',flush=True)
            if name=='Baseline':
                ck=torch.load(SRC/f'fold_{k}.pt',map_location='cpu',weights_only=True);req(ck['held_fold']==k and ck['cal_fold']==cid,'Checkpoint fold')
                c,sd=float(ck['center']),float(ck['scale']);req(np.isclose(c,X[fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(sd,X[fi].std(dtype=np.float64),atol=1e-5),'Normalization parity')
                model=b.CNN().to(device);model.load_state_dict(ck['state_dict']);cs,hs=[b.score(model,torch.from_numpy(((X[m]-c)/sd)[:,None]),device) for m in (ca,he)];model.cpu()
                t=float(ck['threshold']);req(np.allclose(hs,saved.logit.to_numpy()[he],atol=.002,rtol=.0001) and np.array_equal(hs>t,saved.decision.to_numpy()[he]),'Baseline held parity')
                req(np.isclose(calibrate(cs,y[ca],g[ca],.04,None),t,atol=.002,rtol=.0001),'Baseline calibration parity')
            else:
                model,c,sd,cs,hs,h=fit(X,y,g,fi,ca,he,setting,device,b.SEED+k)
                hist.extend(dict(model=name,outer_fold=k,**r) for r in h)
                checkpoints[(name,k)]={'state_dict':model.state_dict(),'center':c,'scale':sd,'held_fold':k,'cal_fold':cid,'dropout':setting[0],'weight_decay':setting[1],'group_balanced':setting[2]}
            auc=roc_auc_score(y[he],hs);pauc=roc_auc_score(y[he],hs,max_fpr=.05);fa,pd_,_=roc_curve(y[he],hs);rocs.append((name,k,fa,pd_))
            for role,m,s in [('calibration',ca,cs),('held',he,hs)]:
                for i,z in zip(np.flatnonzero(m),s):scores.append(dict(model=name,outer_fold=k,role=role,filename=d.filename.iloc[i],label=d.label.iloc[i],group=g[i],logit=float(z)))
            for policy,(limit,cap) in POLICIES.items():
                t=calibrate(cs,y[ca],g[ca],limit,cap)
                if name=='Baseline' and policy=='cal4':req(np.array_equal(hs>t,saved.decision.to_numpy()[he]),'Baseline strict threshold decision drift')
                p=hs>t;decisions[(name,policy)][he]=p
                if name!='Baseline':checkpoints[(name,k)].setdefault('thresholds',{})[policy]=t
                rows.append(dict(model=name,policy=policy,outer_fold=k,cal_fold=cid,threshold=t,cal_PFA=np.mean(cs[~y[ca]]>t),cal_worst_PFA=max(np.mean(cs[(~y[ca])&(g[ca]==q)]>t) for q in np.unique(g[ca&~y])),held_AUC=auc,held_pAUC=pauc,**b.metrics(y[he],p,g[he])))
    return pd.DataFrame(rows),pd.DataFrame(hist),pd.DataFrame(scores),decisions,rocs,checkpoints

def summarize(d,folds,decisions):
    y=d.label.eq('drone').to_numpy();g=d.group.to_numpy();ref=decisions[('Baseline','cal4')];rows=[];groups=[]
    for (name,policy),p in decisions.items():
        r=b.metrics(y,p,g);q=folds[(folds.model==name)&(folds.policy==policy)]
        rows.append(dict(model=name,policy=policy,**r,mean_AUC=q.held_AUC.mean(),mean_pAUC=q.held_pAUC.mean(),pooled_ok=r['PFA']<=.05,worst_ok=r['worst_PFA']<=.10,recovered_FN=int((y&~ref&p).sum()),lost_TP=int((y&ref&~p).sum()),new_FP=int((~y&~ref&p).sum()),removed_FP=int((~y&ref&~p).sum())))
        for k in np.unique(g):
            m=g==k;groups.append(dict(model=name,policy=policy,group=k,label=d.label[m].iloc[0],clips=int(m.sum()),rate=float(p[m].mean())))
    return pd.DataFrame(rows),pd.DataFrame(groups)

def plots(m,groups,hist,rocs,show):
    colors=dict(zip(SETTINGS,['tab:blue','tab:orange','tab:green','tab:purple']));markers=dict(zip(POLICIES,['o','s','^','D','v']))
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name,c in colors.items():
        for policy,marker in markers.items():
            q=m[(m.model==name)&(m.policy==policy)].iloc[0]
            for a,x in zip(ax,[q.PFA,q.worst_PFA]):a.scatter(x*100,q.PD*100,c=c,marker=marker,s=55)
        ax[0].scatter([],[],c=c,label=name)
    for policy,marker in markers.items():ax[1].scatter([],[],c='gray',marker=marker,label=policy)
    for a,limit,label in zip(ax,[5,10],['Pooled PFA [%]','Worst group PFA [%]']):a.axvline(limit,c='k',ls='--');a.set(xlabel=label,ylabel='PD [%]');a.grid(alpha=.2);a.legend()
    fig.suptitle('Fixed CNN training and calibration controls — exploratory');fig.savefig(OUT/'01_operating_points.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained');grid=np.linspace(0,.1,201)
    for name,c in colors.items():
        rr=[]
        for nm,k,fa,pd_ in rocs:
            if nm==name:rr.append(pd_[np.searchsorted(fa,grid,side='right')-1])
        ax[0].plot(grid*100,np.mean(rr,axis=0)*100,label=name,c=c)
        q=m[(m.model==name)&(m.policy=='cal4')].iloc[0];ax[1].bar(name,q.mean_pAUC,color=c)
    ax[0].axvline(5,c='k',ls='--');ax[0].set(xlabel='PFA [%]',ylabel='Mean fold PD [%]',title='Held ROC (descriptive only)');ax[0].legend();ax[1].set(ylabel='Standardized partial AUC',title='Low-PFA ranking',ylim=(0,1.02));ax[1].tick_params(axis='x',rotation=20);fig.savefig(OUT/'02_ranking.png',dpi=150)
    fig,ax=plt.subplots(2,1,figsize=(13,7),layout='constrained')
    q=groups[groups.policy=='cal4'];
    for a,label in zip(ax,['drone','background']):
        z=q[q.label==label].pivot(index='group',columns='model',values='rate').reindex(columns=list(SETTINGS));z.index=[i.split('_')[-1] for i in z.index];z.mul(100).plot.bar(ax=a,color=[colors[i] for i in z.columns]);a.set(title=label,ylabel='Rate [%]',xlabel='Group');a.tick_params(axis='x',rotation=0)
        if label=='background':a.axhline(5,c='k',ls='--');a.axhline(10,c='k',ls=':')
    fig.suptitle('Matched 4% calibration — group performance');fig.savefig(OUT/'03_group_rates.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name,c in colors.items():
        z=hist[hist.model==name].groupby('epoch').mean(numeric_only=True);ax[0].plot(z.index,z.cal_loss,label=name,c=c);ax[1].plot(z.index,z.cal_auc,label=name,c=c)
    for a,title in zip(ax,['Calibration BCE (common class weighting)','Calibration ROC AUC']):a.set(xlabel='Epoch',title=title);a.legend();a.grid(alpha=.2)
    fig.savefig(OUT/'04_learning.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4);self_test()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device);start=time.perf_counter()
    proto=json.loads((SRC/'protocol.json').read_text());req(all(b.sha(ROOT/p)==v for p,v in proto['sources'].items()),'Baseline source hashes changed')
    files=[SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'fold_metrics.csv',SRC/'learning_curves.csv',*(SRC/f'fold_{k}.pt' for k in range(1,6)),Path(__file__).resolve(),*(ROOT/p for p in proto['sources'])];hashes={str(p.relative_to(ROOT)):b.sha(p) for p in files}
    d,X=b.load();saved=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True);req(d.equals(saved[d.columns]) and saved.decision.dtype==bool,'Training ID/audio/fold mismatch')
    folds,hist,scores,decisions,rocs,checkpoints=run(d,X,saved,device)
    old=pd.read_csv(SRC/'learning_curves.csv');old['model']='Baseline';hist=pd.concat([old,hist],ignore_index=True);m,groups=summarize(d,folds,decisions)
    req(all(b.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed');OUT.mkdir(parents=True,exist_ok=False)
    for name,table in [('metrics',m),('fold_metrics',folds),('group_rates',groups),('learning_curves',hist),('logits',scores)]:table.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d,pd.DataFrame({f'{a}:{z}':p for (a,z),p in decisions.items()})],axis=1).to_csv(OUT/'outer_decisions.csv',index=False)
    for (name,k),ck in checkpoints.items():torch.save(ck,OUT/f'{name}_fold_{k}.pt')
    (OUT/'protocol.json').write_text(json.dumps(dict(hashes=hashes,settings=SETTINGS,policies=POLICIES,epochs=b.EPOCHS,seed=b.SEED,device=str(device),torch=str(torch.__version__),scope='post-test extension; fixed development controls; training only; no selection or final fit'),indent=2))
    cols=['model','policy','PD','PFA','BA','FN','FP','worst_PD','worst_PFA','mean_pAUC','pooled_ok','worst_ok']
    print('\nMATCHED TRAINING (same calibration policy)\n'+m[m.policy=='cal4'][cols].round(4).to_string(index=False))
    print('\nALL FIXED CALIBRATION CONTROLS (exploratory)\n'+m[cols].round(4).to_string(index=False))
    print('\nPAIRED VS ORIGINAL CNN (cal4)\n'+m[['model','policy','recovered_FN','lost_TP','new_FP','removed_FP']].to_string(index=False))
    print('\nB01/B03/B08 AND D14 (all policies saved in group_rates.csv)\n'+groups[(groups.policy=='cal4')&groups.group.isin(['background_block_01','background_block_03','background_block_08','drone_interval_14'])].pivot(index='group',columns='model',values='rate').round(4).to_string())
    print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.1f}s. No validation/test audio or features read. No final fit or model selection.');plots(m,groups,hist,rocs,not args.no_show)

if __name__=='__main__':main()
