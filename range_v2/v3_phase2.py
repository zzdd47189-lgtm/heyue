"""V3 phase 2: exploratory historical research only. No order APIs.
Freeze the universe and chronological split from V3 phase 1.
All data through Dec 10 were already inspected; no independent confirmation claim.
"""
import argparse, gzip, json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import strategy as s
import research as r

GROUPS=[
'DOGEUSDT XRPUSDT SOLUSDT ADAUSDT LINKUSDT',
'BTCUSDT ETHUSDT BNBUSDT AVAXUSDT DOTUSDT',
'LTCUSDT BCHUSDT TRXUSDT XLMUSDT',
'NEARUSDT AAVEUSDT UNIUSDT FILUSDT',
'APTUSDT SUIUSDT ARBUSDT OPUSDT INJUSDT',
'HBARUSDT FETUSDT']
START=date(2026,11,11); END=date(2026,12,10)
HORIZONS=(3,5,10,15,20,30)
GRID=np.asarray(s.GRID)
# 50% shared among acceleration level, persistence, turn; other features sum to 50%.
W=np.array([.25,.15,.10,.12,.08,.07,.04,.04,.06,.05,.04])
FLOOR=np.array([.1,.1,.1,.1,.2,.1,.1,.1,.002,.08,.00003])
C1=int(pd.Timestamp('2026-11-28T22:53:11Z').timestamp()*1000)
C2=int(pd.Timestamp('2026-12-04T21:52:23Z').timestamp()*1000)
PURGE=(30*12+2)*5000
MIN_RANK=.0002

def candidates(b,f):
    mins=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last'})
    mt=mins.index.to_numpy(); mv=mins.to_numpy()
    ts=b.index.to_numpy(); p=b.close.to_numpy(); hi=b.high.to_numpy(); lo=b.low.to_numpy()
    q=b.quote.to_numpy(); cache={}; last=-10**20
    for i in range(360,len(b)-30*12-1,3):
        if ts[i]<last+600000: continue
        j=np.searchsorted(mt,ts[i]//60000*60000)
        if j<10: continue
        if j not in cache: cache[j]=s.ranges(mv[max(0,j-30):j])
        if cache[j] is None: continue
        _,L,U,n=cache[j]; width=U-L
        a,v,v5,rv,flow,eff,sig=f[i]
        if not np.isfinite(f[i-9:i+1]).all() or q[i-2:i+1].sum()<1000: continue
        for d in (1,-1):
            boundary=L if d==1 else U
            loc=d*(p[i]-boundary)/width
            if not -.10<=loc<=.20: continue
            # Require a recent touch and an adverse approach; use only completed bars.
            touch=(np.min(lo[i-5:i+1]) if d==1 else np.max(hi[i-5:i+1]))
            if d*(touch-boundary)>.10*width: continue
            prev=d*(np.log(p[i-3])-np.log(p[i-9]))/(6*sig)
            if prev>=-.10: continue
            pers=float(np.mean(d*f[i-2:i+1,0]>0))
            turn=d*(v-f[i-3,1])
            if d*a<=.05 or pers<2/3 or turn<=.10 or d*v5<=0: continue
            # Adverse aggressive flow with poor adverse price progress can indicate absorption.
            approach_flow=float(np.mean(d*f[i-5:i-2,4]))
            approach_eff=float(np.mean(d*f[i-5:i-2,5]))
            absorption=max(0,-approach_flow)*max(0,1-max(0,-approach_eff))
            x=np.array([d*a,pers,turn,d*v,rv,d*flow,d*eff,absorption,width/p[i],loc,sig])
            yield dict(i=i,t=int(ts[i]+5000),d=d,L=L,U=U,n=n,p=float(p[i]),x=x)
            last=ts[i]; break

def sim(a,f,c,g,horizon,mode):
    j=c['i']+1; end=j+horizon*12; d=c['d']; width=c['U']-c['L']
    if end>len(a): return None
    entry=a[j,0]*(1+d*s.SLIP)
    D,stop,target=s.levels(c,entry,g)
    if D/entry>s.MAXSTOP or d*(target-entry)<=1.1*D: return None
    remaining=1.; net=-s.FEE; partial=False; pending=None; peak=entry
    adverse=0; breakout=False; hard=0; reason='timeout'
    def ret(px,qty):
        fill=px*(1-d*s.SLIP)
        return qty*(d*(fill-entry)/entry-s.FEE*fill/entry)
    for k in range(j,end):
        o,h,l,p=a[k,:4]
        # Gaps and existing stop first. Stop takes priority for ambiguous intrabar path.
        if d*(o-stop)<=0:
            net+=ret(o,remaining); hard=int(not partial); reason='gap_stop'; remaining=0; break
        if pending:
            if pending=='half':
                net+=ret(o,.5); remaining=.5; partial=True; peak=o
                # Only tighten protection if it is below (long) / above (short) execution.
                protect=entry+d*(2*s.FEE+2*s.SLIP)*entry
                if d*(o-protect)>0:
                    stop=max(stop,protect) if d==1 else min(stop,protect)
            else:
                net+=ret(o,remaining); reason=pending; remaining=0; break
            pending=None
        bad=l if d==1 else h; good=h if d==1 else l
        if d*(bad-stop)<=0:
            net+=ret(stop,remaining); hard=int(not partial); reason='trailing' if partial else 'hard_stop'; remaining=0; break
        if not partial and d*(good-target)>=0:
            if mode=='fixed':
                net+=ret(target,remaining); reason='target'; remaining=0; break
            score=s.score(f[k],d)
            pending='half' if np.isfinite(score) and score>=60 else 'weak_target'
        elif partial:
            boundary=c['U'] if d==1 else c['L']
            breakout=breakout or d*(p-boundary)>.05*width
            if d*(p-peak)>0: peak=p
            trail=peak-d*.30*width
            stop=max(stop,trail) if d==1 else min(stop,trail)
            if breakout and d*(p-boundary)<-.05*width: pending='failed_breakout'
        elif mode=='dynamic':
            score=s.score(f[k],d)
            adverse=adverse+1 if score<30 and d*(p-entry)<0 else 0
            if adverse>=3: pending='momentum_stop'
    if remaining: net+=ret(a[end-1,3],remaining)
    return [float(net),int(hard),int(net>0),int(breakout)]

def labels(b,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy()
    rows=[]
    for c in candidates(b,f):
        y=np.full((len(HORIZONS),len(GRID),2,4),np.nan)
        for h,horizon in enumerate(HORIZONS):
            for z,g in enumerate(GRID):
                for m,mode in enumerate(('dynamic','fixed')):
                    v=sim(a,f,c,g,horizon,mode)
                    if v is not None: y[h,z,m]=v
        rows.append([c['t'],symbol,{**c,'x':c['x'].tolist()},y.tolist()])
    return rows

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    records=[]; cov=[]; day=START
    while day<=END:
        for symbol in GROUPS[group].split():
            path=archives/f'{symbol}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(symbol,day,archives,False)
                if not verified: raise ValueError('checksum unavailable')
                result=labels(b,symbol); records.extend(result)
                rec=dict(symbol=symbol,day=str(day),status='OK',sha256=sha,events=len(result))
            except Exception as e: rec=dict(symbol=symbol,day=str(day),status='INVALID',error=str(e))
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False); print(rec,flush=True)
        day+=timedelta(days=1)
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f)
    print('SHARD_COMPLETE',group,len(records),flush=True)

def fit(rows):
    X=np.array([c['x'] for _,_,c,_ in rows]); Y=np.array([y for _,_,_,y in rows])
    scale=np.maximum(np.percentile(X,75,axis=0)-np.percentile(X,25,axis=0),FLOOR)
    return X,Y,scale

def predict(model,c):
    X,Y,scale=model
    ds=np.sqrt(np.sum(W*((X-c['x'])/scale)**2,axis=1))
    idx=np.argsort(ds)[:150]; weights=np.exp(-.5*(ds[idx]/.85)**2)
    result={}; gates={}
    if not len(idx) or ds[idx[0]]>2 or weights.sum()<3: return result,{'similarity':12}
    entry=c['p']*(1+c['d']*s.SLIP)
    for h in range(len(HORIZONS)):
        for m in range(2):
            opts=[]; stage=0
            for z,g in enumerate(GRID):
                v=Y[idx,h,z,m]; ok=np.isfinite(v[:,0]); v=v[ok]; w=weights[ok]
                if not len(w) or not w.sum(): continue
                stage=max(stage,1)
                ess=w.sum()**2/(w@w)
                if ess<25: continue
                stage=max(stage,2)
                D,stop,target=s.levels(c,entry,g)
                if D/entry>s.MAXSTOP or c['d']*(target-entry)<=1.1*D: continue
                stage=max(stage,3)
                means=np.average(v,axis=0,weights=w)
                sd=np.sqrt(np.average((v[:,0]-means[0])**2,weights=w))
                rank=float(means[0]-1.64*sd/np.sqrt(ess))
                opts.append(dict(h=h,m=m,z=z,rank=rank,net=float(means[0]),ess=float(ess),stop_prob=float(means[1]),profit_prob=float(means[2]),entry=entry,stop=stop,target=target))
            key=(h,m)
            if not opts: gates[key]=['labels','ess','risk','risk'][stage]; continue
            best=max(opts,key=lambda x:x['rank'])
            if best['rank']<MIN_RANK:
                gates[key]='negative_mean' if max(x['net'] for x in opts)<=0 else 'uncertainty_or_edge'
            else: result[key]=best; gates[key]='pass'
    return result,gates

def evaluate(rows,model):
    keys=[(h,m) for h in range(len(HORIZONS)) for m in range(2)]
    entries={k:[] for k in keys}; gates={k:Counter() for k in keys}; groups={}
    for t,sym,c,y in rows:
        opts,reasons=predict(model,c)
        for k in keys: gates[k][reasons.get(k,'similarity')]+=1
        if opts: groups.setdefault(t,[]).append((sym,c,y,opts))
    for k in keys:
        until=-1
        for t,group in sorted(groups.items()):
            if t<until: continue
            possible=[(opts[k]['rank'],sym,c,y,opts[k]) for sym,c,y,opts in group if k in opts]
            if not possible: continue
            _,sym,c,y,o=max(possible,key=lambda x:(x[0],x[1]))
            until=t+(HORIZONS[k[0]]*12+1)*5000
            v=y[k[0],o['z'],k[1]]
            entries[k].append(dict(time_utc=pd.Timestamp(t,unit='ms',tz='UTC').isoformat(),symbol=sym,side='LONG' if c['d']==1 else 'SHORT',**o,actual_net=float(v[0]) if np.isfinite(v[0]) else np.nan,actual_stop=float(v[1]) if np.isfinite(v[1]) else np.nan))
    result={}
    for k in keys:
        df=pd.DataFrame(entries[k]); actual=df.dropna(subset=['actual_net']) if len(df) else df
        st=dict(horizon=HORIZONS[k[0]],mode=('dynamic','fixed')[k[1]],events=len(rows),gates=dict(gates[k]),signals=len(df),trades=len(actual))
        if len(actual):
            v=actual.actual_net.to_numpy(); eq=np.r_[0,np.cumsum(v)]; daily=actual.groupby(actual.time_utc.str[:10]).actual_net.sum()
            st.update(sum_net=float(v.sum()),mean_net=float(v.mean()),win_rate=float(np.mean(v>0)),max_additive_drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),active_days=len(daily),actual_stop_rate=float(actual.actual_stop.mean()),stop_brier=float(np.mean((actual.stop_prob-actual.actual_stop)**2)))
        st['eligible']=st['trades']>=15 and st.get('sum_net',0)>0 and st.get('active_days',0)>=3
        result[k]=(df,st)
    return result

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); cov=[]; rows=[]
    for i in range(len(GROUPS)):
        p=root/f'phase2-shard-{i}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: data=json.load(f)
        for t,sym,c,y in data:
            c['x']=np.asarray(c['x'],float); rows.append((t,sym,c,np.asarray(y,float)))
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym,str(START+timedelta(days=i))) for group in GROUPS for sym in group.split() for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected or not (cov.status=='OK').all(): raise ValueError('incomplete data; no model')
    tr=[e for e in rows if e[0]+PURGE<C1]; va=[e for e in rows if C1<=e[0] and e[0]+PURGE<C2]; te=[e for e in rows if e[0]>=C2]
    print('EVENTS',len(rows),len(tr),len(va),len(te),flush=True)
    if len(tr)<60 or len(va)<20 or len(te)<20: raise ValueError('insufficient events')
    res=evaluate(va,fit(tr))
    summary=dict(scope='EXPLORATORY_ONLY',weight_acceleration=.5,events=len(rows),train_events=len(tr),validation_events=len(va),test_events=len(te),validation=[st for _,st in res.values()],status='NO_VALIDATED_MODEL')
    for (h,m),(df,st) in res.items():
        df.to_csv(out/f'validation_{HORIZONS[h]}_{m}.csv',index=False)
        print(json.dumps(st),flush=True)
    valid=[k for k,(_,st) in res.items() if st['eligible']]
    if valid:
        key=max(valid,key=lambda k:(res[k][1]['sum_net'],-res[k][1]['max_additive_drawdown'],-HORIZONS[k[0]]))
        df,st=evaluate(te,fit(tr+va))[key]
        df.to_csv(out/'exploratory_test.csv',index=False)
        summary.update(status='EXPLORATORY_CANDIDATE',selected=res[key][1],exploratory_test=st)
    # Unfiltered per-event labels for each duration; not strategy or portfolio performance.
    y=np.array([e[3] for e in va]); middle=len(GRID)//2
    summary['descriptive_event_returns']=[dict(horizon=h,mode=m,events=int(np.isfinite(y[:,i,middle,j,0]).sum()),mean_net=float(np.nanmean(y[:,i,middle,j,0])) if np.isfinite(y[:,i,middle,j,0]).any() else None) for i,h in enumerate(HORIZONS) for j,m in enumerate(('dynamic','fixed'))]
    (out/'report.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(6),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='shard': shard(a.group,a.out)
    else: merge(a.root,a.out)
