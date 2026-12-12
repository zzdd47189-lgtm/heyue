"""V3 phase 1: reproduce V2 gates, diagnose rejections and compare
predeclared estimator variants. Historical research only; no executable model.
The source cohort and time split were previously inspected, so all results
are exploratory and require new unseen dates for confirmation.
"""
import argparse, gzip, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import strategy as s
import research as r
import round2 as base

# (name, bandwidth, neighbors, minimum ESS, uncertainty multiplier, exit mode)
VARIANTS=[
    ('baseline',.85,150,25,1.64,'dynamic'),
    ('wider_kernel',1.25,250,25,1.64,'dynamic'),
    ('wider_kernel_fixed',1.25,250,25,1.64,'fixed'),
    ('baseline_fixed',.85,150,25,1.64,'fixed'),
]
MIN_RANK=.0002
PURGE=(s.H+2)*5000

def load(root):
    cov=pd.concat([pd.read_csv(root/f'range-shard-{g}'/'coverage.csv',dtype={'day':str}) for g in range(len(base.GROUPS))],ignore_index=True)
    if len(cov)!=900 or cov[['symbol','day']].duplicated().any():
        raise ValueError('coverage manifest invalid')
    keep=set(cov.groupby('symbol').status.apply(lambda v:len(v)==30 and (v=='OK').all()).loc[lambda v:v].index)
    if len(keep)<20: raise ValueError('inadequate complete coverage')
    banks={w:[] for w in r.WEIGHTS}
    for g in range(len(base.GROUPS)):
        with gzip.open(root/f'range-shard-{g}'/'events.json.gz','rt') as f: data=json.load(f)
        for w in banks:
            for t,sym,c,y in data[str(w)]:
                if sym in keep:
                    c['x']=np.asarray(c['x'],float)
                    banks[w].append((t,sym,c,np.asarray(y,float)))
    return banks,sorted(keep)

def inspect(model,c,variant):
    name,bw,k,ess_min,zcrit,mode=variant
    X,Y,scale=model
    dist=np.sqrt(np.sum(s.SW*((X-c['x'])/scale)**2,axis=1))
    idx=np.argsort(dist)[:k]; ds=dist[idx]; w0=np.exp(-.5*(ds/bw)**2)
    if not len(ds) or ds[0]>2 or w0.sum()<3:
        return None,'similarity',None
    entry=c['p']*(1+c['d']*s.SLIP)
    gates=Counter(); options=[]
    for z,g in enumerate(s.GRID):
        v=Y[idx,z]; col=0 if mode=='dynamic' else 5
        ok=np.isfinite(v[:,col]); v=v[ok]; w=w0[ok]
        if not len(w) or not w.sum(): continue
        gates['labels']+=1
        ess=w.sum()**2/(w@w)
        if ess<ess_min: continue
        gates['ess']+=1
        D,stop,target=s.levels(c,entry,g)
        if D/entry>s.MAXSTOP: continue
        gates['risk']+=1
        if c['d']*(target-entry)<=1.1*D: continue
        gates['geometry']+=1
        vals=v[:,col]; mean=float(np.average(vals,weights=w))
        sd=float(np.sqrt(np.average((vals-mean)**2,weights=w)))
        rank=mean-zcrit*sd/np.sqrt(ess)
        options.append(dict(grid=z,entry=entry,stop=stop,target=target,ess=float(ess),net=mean,rank=float(rank),mode=mode))
    if not options:
        reason=next((n for n in ['labels','ess','risk','geometry'] if not gates[n]),'geometry')
        return None,reason,None
    best=max(options,key=lambda x:x['rank'])
    if best['rank']<MIN_RANK:
        return None,('negative_mean' if max(o['net'] for o in options)<=0 else 'uncertainty_or_edge'),best
    return best,'pass',best

def diagnostics(rows,model,variant):
    counts=Counter(); rec=[]
    for t,sym,c,y in rows:
        o,reason,best=inspect(model,c,variant)
        counts[reason]+=1
        rec.append(dict(t=t,symbol=sym,reason=reason,net=best['net'] if best else np.nan,rank=best['rank'] if best else np.nan,ess=best['ess'] if best else np.nan))
    df=pd.DataFrame(rec); q=df[['net','rank','ess']].dropna()
    stats=dict(events=len(rows),gates=dict(counts),geometry_eligible=len(q))
    if len(q):
        stats.update(median_predicted_net=float(q.net.median()),max_predicted_net=float(q.net.max()),max_rank=float(q['rank'].max()),median_ess=float(q.ess.median()))
    return df,stats

def evaluate_portfolio(rows,model,variant):
    groups={}
    for t,sym,c,y in rows: groups.setdefault(t,[]).append((sym,c,y))
    until=-1; records=[]; signals=0; rejected=0
    for t,group in sorted(groups.items()):
        if t<until: continue
        options=[]
        for sym,c,y in group:
            o,_,_=inspect(model,c,variant)
            if o: options.append((o['rank'],sym,c,y,o))
        if not options: continue
        _,sym,c,y,o=max(options,key=lambda x:(x[0],x[1]))
        signals+=1
        ret=y[o['grid'],0 if o['mode']=='dynamic' else 5]
        if not np.isfinite(ret):
            rejected+=1
            # conservative reservation of slot; do not use future label to free it
            until=t+(s.H+1)*5000
            continue
        until=t+(s.H+1)*5000
        records.append(dict(time_utc=pd.Timestamp(t,unit='ms',tz='UTC').isoformat(),symbol=sym,side='LONG' if c['d']==1 else 'SHORT',**o,actual_net=float(ret)))
    df=pd.DataFrame(records)
    st=dict(signals=signals,trades=len(df),entry_rejected=rejected)
    if len(df):
        v=df.actual_net.to_numpy(); eq=np.r_[0,np.cumsum(v)]; daily=df.groupby(df.time_utc.str[:10]).actual_net.sum()
        st.update(mean_net=float(v.mean()),sum_net=float(v.sum()),win_rate=float((v>0).mean()),max_additive_drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),active_days=len(daily),positive_active_days=int((daily>0).sum()))
    return df,st

def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    banks,keep=load(root)
    # Freeze the exact previous split, rather than tune it on this run.
    cut1=int(pd.Timestamp('2026-11-28T22:53:11Z').timestamp()*1000)
    cut2=int(pd.Timestamp('2026-12-04T21:52:23Z').timestamp()*1000)
    summary={'source_run':48950154449,'scope':'exploratory_only','included_symbols':keep,'validation':[],'split_utc':['2026-11-28T22:53:11Z','2026-12-04T21:52:23Z']}
    sets={}
    for w,rows in banks.items():
        r.weights(w)
        tr=[e for e in rows if e[0]+PURGE<cut1]; va=[e for e in rows if cut1<=e[0] and e[0]+PURGE<cut2]; te=[e for e in rows if e[0]>=cut2]
        if len(tr)<60 or len(va)<20: raise ValueError('insufficient events')
        sets[w]=(tr,va,te)
        model=s.fit(tr)
        for variant in VARIANTS:
            # Baseline across all five weights; alternate estimators at the agreed 50%.
            if w!=.5 and variant[0]!='baseline': continue
            d,stats=diagnostics(va,model,variant)
            d.to_csv(out/f'gates_{w}_{variant[0]}.csv',index=False)
            df,st=evaluate_portfolio(va,model,variant)
            df.to_csv(out/f'validation_{w}_{variant[0]}.csv',index=False)
            rec=dict(weight=w,variant=variant[0],**stats,**st)
            rec['eligible']=st['trades']>=15 and st.get('sum_net',0)>0 and st.get('active_days',0)>=3
            summary['validation'].append(rec)
            print(json.dumps(rec),flush=True)
    pd.DataFrame(summary['validation']).to_csv(out/'validation_summary.csv',index=False)
    # Descriptive trade-cost sensitivity: fixed predeclared middle grid,
    # no selection using future outcomes; per-event labels are NOT portfolio returns.
    tr,va,te=sets[.5]
    labels=np.array([e[3][3] for e in va])
    cost=[]
    for col,mode in [(0,'dynamic'),(5,'fixed')]:
        v=labels[:,col]; v=v[np.isfinite(v)]
        for delta in [-.0004,0,.0004]:
            cost.append(dict(mode=mode,assumed_roundtrip_cost_change=delta,events=len(v),mean_event_net=float(np.mean(v-delta)) if len(v) else None))
    summary['descriptive_cost_sensitivity']=cost
    valid=[v for v in summary['validation'] if v['eligible']]
    if not valid: summary['status']='NO_VALIDATED_MODEL'
    else:
        winner=max(valid,key=lambda v:(v['sum_net'],-v['max_additive_drawdown'],-abs(v['weight']-.5)))
        w=winner['weight']; r.weights(w); tr,va,te=sets[w]; variant=next(v for v in VARIANTS if v[0]==winner['variant'])
        df,st=evaluate_portfolio(te,s.fit(tr+va),variant)
        df.to_csv(out/'exploratory_holdout.csv',index=False)
        summary.update(status='EXPLORATORY_ONLY',selected=dict(weight=w,variant=variant[0]),holdout=st)
    (out/'report.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); main(a.root,a.out)
