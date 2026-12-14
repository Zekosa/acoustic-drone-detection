"""Frozen CNN diagnostics; run beside train_cnn_baseline.py. Training only.
No optimization, refitting, validation/test audio, or changes to saved models.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import torch
import train_cnn_baseline as b

ROOT=b.ROOT; SRC=b.OUT; OUT=ROOT/'results/ml_cnn_diagnostics'
BANDS=[(0,500),(500,1500),(1500,2500),(2500,4500),(4500,6500),(6500,b.FS/2+1)]

def req(ok,msg): b.require(ok,msg)

def cut(s,y,limit):
    v=np.sort(s[~y])[::-1]; req(len(v)>0 and 0<=limit<1,'Bad threshold inputs')
    return float(v[int(np.floor(limit*len(v)+1e-10))])

def blocked_score(model,X,device,channel):
    def hook(module,inputs,out):
        q=out.clone(); q[:,channel]=0; return q
    handle=model.features[2].register_forward_hook(hook)
    try: return b.score(model,X,device)
    finally: handle.remove()

def stats(y,g,s,t):
    return b.metrics(y,s>t,g)

def cdf(ax,s,**kw):
    q=np.sort(s); ax.step(q,np.arange(1,len(q)+1)/len(q),where='post',**kw)

def self_test():
    s=np.array([3.,3.,1.,0.,4.]); y=np.array([0,0,0,0,1],bool)
    req(cut(s,y,.25)==3 and np.sum(s[~y]>cut(s,y,.25))==0,'Tie handling')
    m=b.CNN().eval(); x=torch.randn(4,1,b.M,b.FRAMES); dev=torch.device('cpu')
    p=b.score(m,x,dev); q=blocked_score(m,x,dev,0)
    req(q.shape==p.shape and np.isfinite(q).all() and np.array_equal(p,b.score(m,x,dev)),'Ablation hook cleanup')
    req(sum(np.sum((b.CENTERS>=a)&(b.CENTERS<z)) for a,z in BANDS)==b.M,'Frequency band partition')
    print('CNN diagnostics checks (strict ties, channel intervention, hook cleanup, frequency masks): PASS')

def run(d,X,saved,device):
    y=d.label.eq('drone').to_numpy(); f=d.outer_fold.to_numpy(int); g=d.group.to_numpy(); n=len(d)
    rows=[]; distributions=[]; group_rows=[]; act_rows=[]; interventions={}; kernels=[]; cal_plot=[]; roc_plot=[]
    for key in ['baseline']+[f'channel_{i+1}' for i in range(8)]+[f'band_{a}_{min(z,b.FS/2):g}' for a,z in BANDS]:
        interventions[key]=np.full(n,np.nan)
    for k in range(1,6):
        ck=torch.load(SRC/f'fold_{k}.pt',map_location='cpu',weights_only=True)
        cid=k%5+1; req(ck['held_fold']==k and ck['cal_fold']==cid,'Checkpoint fold mismatch')
        he=f==k; ca=f==cid; fi=~(he|ca); t=float(ck['threshold']); c=float(ck['center']); sd=float(ck['scale'])
        req(np.isfinite([t,c,sd]).all() and sd>0,'Bad checkpoint normalization')
        req(np.isclose(c,X[fi].mean(dtype=np.float64),atol=1e-5) and np.isclose(sd,X[fi].std(dtype=np.float64),atol=1e-5),'Fit normalization mismatch')
        m=b.CNN().to(device); m.load_state_dict(ck['state_dict']); m.eval()
        xx=torch.from_numpy(((X-c)/sd)[:,None]); s=np.empty(n,np.float32)
        # Preserve the baseline's separate calibration/held batching.
        for mask in (fi,ca,he): s[mask]=b.score(m,xx[mask],device)
        err=float(np.max(np.abs(s[he]-saved.logit.to_numpy()[he])))
        req(np.allclose(s[he],saved.logit.to_numpy()[he],atol=2e-3,rtol=1e-4),f'Fold {k} score parity failed: {err}')
        req(np.array_equal(s[he]>t,saved.decision.to_numpy()[he]),f'Fold {k} decision parity failed')
        req(np.isclose(cut(s[ca],y[ca],b.LIMIT),t,atol=2e-3,rtol=1e-4),'Saved calibration threshold mismatch')
        interventions['baseline'][he]=s[he]-t
        for name,mask in [('fit',fi),('calibration',ca),('held',he)]:
            v=s[mask]; yy=y[mask]; gg=g[mask]
            for i in np.flatnonzero(mask): distributions.append(dict(model_fold=k,role=name,filename=d.filename.iloc[i],label=d.label.iloc[i],group=g[i],logit=s[i],threshold=t,margin=s[i]-t))
            for group in np.unique(gg):
                mm=gg==group; a=v[mm]; group_rows.append(dict(model_fold=k,role=name,group=group,label='drone' if yy[mm][0] else 'background',n=len(a),rate=np.mean(a>t),q05=np.quantile(a,.05),median=np.median(a),q95=np.quantile(a,.95),minimum=a.min(),maximum=a.max(),threshold=t))
        # These are descriptive controls only. Never transfer held-derived thresholds into a model.
        for name,tt in [('saved_cal4',t),('fit4_control',cut(s[fi],y[fi],.04)),('cal2_control',cut(s[ca],y[ca],.02)),('cal1_control',cut(s[ca],y[ca],.01)),('held5_oracle_DIAGNOSTIC',cut(s[he],y[he],.05))]:
            rows.append(dict(fold=k,policy=name,threshold=tt,cal_PFA=np.mean(s[ca&~y]>tt),fit_PFA=np.mean(s[fi&~y]>tt),held_AUC=roc_auc_score(y[he],s[he]),**stats(y[he],g[he],s[he],tt)))
        cal_plot.append((k,t,s[ca&~y],s[he&~y],s[ca&y],s[he&y]))
        roc_plot.append((k,*roc_curve(y[he],s[he])[:2],np.mean(s[he&~y]>t),np.mean(s[he&y]>t)))
        kernels.append(m.features[0].weight.detach().cpu().numpy()[:,0])
        xh=xx[he]; yh=y[he]; gh=g[he]
        # Mean activation per clip by channel (spatial mean after first ReLU).
        with torch.inference_mode():
            a=torch.cat([m.features[:3](v.to(device)).mean((2,3)).cpu() for v in xh.split(b.BATCH)]).numpy()
        for j,i in enumerate(np.flatnonzero(he)):
            act_rows.append(dict(filename=d.filename.iloc[i],outer_fold=k,label=d.label.iloc[i],group=g[i],decision=bool(s[i]>t),**{f'channel_{h+1}':float(a[j,h]) for h in range(8)}))
        for j in range(8): interventions[f'channel_{j+1}'][he]=blocked_score(m,xh,device,j)-t
        for lo,hi in BANDS:
            masked=xh.clone(); bands=(b.CENTERS>=lo)&(b.CENTERS<hi); masked[:,:,bands,:]=0 # replace log-Mel values by fit scalar mean
            interventions[f'band_{lo}_{min(hi,b.FS/2):g}'][he]=b.score(m,masked,device)-t
        print(f'Fold {k}/5: checkpoint parity max error {err:.6g}; score distributions and interventions complete',flush=True)
    ref=interventions['baseline']>0; result=[]; intergroups=[]
    for name,v in interventions.items():
        req(np.isfinite(v).all(),f'Missing scores {name}'); p=v>0
        result.append(dict(intervention=name,**b.metrics(y,p,g),recovered_FN=int(np.sum(y&~ref&p)),lost_TP=int(np.sum(y&ref&~p)),new_FP=int(np.sum(~y&~ref&p)),removed_FP=int(np.sum(~y&ref&~p))))
        for group in np.unique(g):
            mm=g==group; intergroups.append(dict(intervention=name,group=group,label=d.label[mm].iloc[0],n=mm.sum(),rate=p[mm].mean()))
    return pd.DataFrame(rows),pd.DataFrame(distributions),pd.DataFrame(group_rows),pd.DataFrame(act_rows),pd.DataFrame(result),pd.DataFrame(intergroups),interventions,kernels,cal_plot,roc_plot

def plots(rows,groups,inter,kernels,cal,rocs,show):
    fig,ax=plt.subplots(2,5,figsize=(17,6),layout='constrained',sharey=True)
    for j,(k,t,cb,hb,cd,hd) in enumerate(cal):
        for i,(a,z) in enumerate([(cb,hb),(cd,hd)]):
            p=ax[i,j];cdf(p,a,label='Calibration');cdf(p,z,label='Held');p.axvline(t,color='k',ls='--');p.set(title=f'Fold {k} | '+('background' if i==0 else 'drone'),xlabel='Logit');p.grid(alpha=.2)
    ax[0,0].set_ylabel('Empirical CDF');ax[1,0].set_ylabel('Empirical CDF');ax[0,0].legend();fig.savefig(OUT/'01_score_transfer.png',dpi=150)
    fig,ax=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for k,fa,pd_,of,od in rocs:ax[0].step(100*fa,100*pd_,where='post',label=f'Fold {k}');ax[0].scatter(100*of,100*od,marker='x',s=65)
    ax[0].set(xlim=(0,22),ylim=(45,101),xlabel='PFA [%]',ylabel='PD [%]',title='Held ROC and frozen points (x)');ax[0].axvline(5,ls='--',c='k');ax[0].legend()
    r=rows[rows.policy.isin(['saved_cal4','held5_oracle_DIAGNOSTIC'])];p=r.pivot(index='fold',columns='policy',values='PD');p.mul(100).plot.bar(ax=ax[1]);ax[1].set(ylabel='PD [%]',title='Oracle diagnostic only — not a deployable threshold',ylim=(45,101));fig.savefig(OUT/'02_ranking_vs_threshold.png',dpi=150)
    h=groups[(groups.role=='held')&(groups.label=='background')].sort_values('rate',ascending=False);fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(len(h));ax.bar(x,100*h.rate);ax.set_xticks(x,[f'{g.split("_")[-1]} / F{k}' for g,k in zip(h.group,h.model_fold)],rotation=45);ax.axhline(5,ls='--',c='k');ax.axhline(10,ls=':',c='k');ax.set(ylabel='PFA [%]',title='Held background groups (Bxx / model fold)');fig.savefig(OUT/'03_background_groups.png',dpi=150)
    q=inter[inter.intervention!='baseline'];fig,ax=plt.subplots(1,2,figsize=(13,7),layout='constrained');x=np.arange(len(q));ax[0].barh(x-.18,q.recovered_FN,.36,label='Recovered FN');ax[0].barh(x+.18,q.lost_TP,.36,label='Lost TP');ax[1].barh(x-.18,q.removed_FP,.36,label='Removed FP');ax[1].barh(x+.18,q.new_FP,.36,label='New FP')
    for a in ax:a.set_yticks(x,q.intervention);a.invert_yaxis();a.legend();a.set_xlabel('Held clips')
    fig.suptitle('Frozen interventions — no retraining or threshold changes');fig.savefig(OUT/'04_interventions.png',dpi=150)
    fig,ax=plt.subplots(5,8,figsize=(11,7),layout='constrained');v=max(np.max(np.abs(k)) for k in kernels)
    for i,k in enumerate(kernels):
        for j,a in enumerate(ax[i]):
            im=a.imshow(k[j],cmap='coolwarm',vmin=-v,vmax=v);a.set_xticks([]);a.set_yticks([])
            if i==0:a.set_title(f'Ch {j+1}')
            if j==0:a.set_ylabel(f'Fold {i+1}')
    fig.colorbar(im,ax=ax,label='Conv weight');fig.suptitle('First-layer 3×3 weights — channel order not aligned across folds');fig.savefig(OUT/'05_kernels.png',dpi=150)
    if show:plt.show()
    else:plt.close('all')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-show',action='store_true');ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4);self_test()
    if args.self_test:return
    req(not OUT.exists(),f'{OUT} exists; preserve or rename before rerunning');req(args.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');device=torch.device(args.device);start=time.perf_counter()
    proto=json.loads((SRC/'protocol.json').read_text());req(all(b.sha(ROOT/p)==v for p,v in proto['sources'].items()),'Baseline source hashes changed')
    files=[SRC/'protocol.json',SRC/'outer_decisions.csv',SRC/'fold_metrics.csv',*(SRC/f'fold_{k}.pt' for k in range(1,6)),Path(__file__).resolve(),*(ROOT/p for p in proto['sources'])];hashes={str(p.relative_to(ROOT)):b.sha(p) for p in files}
    d,X=b.load();saved=pd.read_csv(SRC/'outer_decisions.csv').sort_values('filename').reset_index(drop=True)
    req(d.equals(saved[d.columns]),'Training identity, group, fold or audio hash mismatch');req(saved.decision.dtype==bool,'Unexpected decision type')
    req(np.allclose(saved.margin,saved.logit-saved.outer_fold.map(pd.read_csv(SRC/'fold_metrics.csv').set_index('outer_fold').threshold),atol=1e-5),'Saved margin mismatch');req(np.array_equal(saved.margin>0,saved.decision),'Saved decision mismatch')
    rows,dist,groups,acts,inter,ig,iv,kernels,cal,rocs=run(d,X,saved,device)
    req(all(b.sha(ROOT/p)==v for p,v in hashes.items()),'Source changed');OUT.mkdir(parents=True,exist_ok=False)
    for name,table in [('threshold_controls',rows),('score_distributions',dist),('group_scores',groups),('first_block_activations',acts),('intervention_metrics',inter),('intervention_group_rates',ig)]:table.to_csv(OUT/f'{name}.csv',index=False)
    pd.concat([d,pd.DataFrame(iv).add_prefix('margin:')],axis=1).to_csv(OUT/'held_intervention_margins.csv',index=False)
    np.save(OUT/'first_conv_weights.npy',np.stack(kernels));(OUT/'protocol.json').write_text(json.dumps(dict(hashes=hashes,scope='training only; frozen models; diagnostics only; no selection',device=str(device),bands=BANDS),indent=2))
    print('\nFROZEN THRESHOLD VS HELD ROC (oracle diagnostic only)');print(rows[rows.policy.isin(['saved_cal4','held5_oracle_DIAGNOSTIC'])][['fold','policy','PD','PFA','FN','FP','worst_PD','worst_PFA','held_AUC']].round(4).to_string(index=False))
    print('\nPOOLED THRESHOLD CONTROLS (not model selection)');q=rows.groupby('policy')[['TP','FN','FP','TN']].sum();q['PD']=q.TP/(q.TP+q.FN);q['PFA']=q.FP/(q.FP+q.TN);print(q.round(4).to_string())
    print('\nHELD BACKGROUND SCORE TAILS');print(groups[(groups.role=='held')&(groups.label=='background')][['model_fold','group','rate','median','q95','threshold']].sort_values('rate',ascending=False).round(3).to_string(index=False))
    print('\nFROZEN INTERVENTIONS');print(inter[['intervention','PD','PFA','worst_PD','worst_PFA','recovered_FN','lost_TP','new_FP','removed_FP']].round(4).to_string(index=False))
    print(f'\nSaved: {OUT}; elapsed {time.perf_counter()-start:.1f}s. No refit, no validation/test access. Frozen inputs unchanged.');plots(rows,groups,inter,kernels,cal,rocs,not args.no_show)

if __name__=='__main__':main()
