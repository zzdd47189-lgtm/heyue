"""V5 deterministic range/breakout research. No fitting, no private API/orders.
Prior 30-day dataset, exploratory only. All rules frozen in source.
"""
import argparse, json, gzip, math
from pathlib import Path
from collections import Counter
from datetime import timedelta
import numpy as np
import pandas as pd
import strategy as s
import research as r
import v3_phase2 as v
from v4_adaptive import momentum, next_stop

DIR_THRESHOLD=70
ENTRY_THRESHOLD=55
MIN_RR=1.1
MAX_HOLD=360 # 30 minutes, 5s bars
COST=2*(s.FEE+s.SLIP)
W=np.array([.50,.20,.15,.10,.05])

def trend(m,period):
    # m includes only completed minute candles. Discard incomplete larger bucket.
    if len(m)<period*3: return None
    cut=(int(m.index[-1])+60000)//(period*60000)*(period*60000)
    x=m[m.index<cut].close.groupby(m[m.index<cut].index//(period*60000)).last().to_numpy()
    if len(x)<3: return None
    return float(np.tanh(np.log(x[-1]/x[-3])/(.004*np.sqrt(period/15))))

def context(m,L,U,n):
    width=U-L; a=m.iloc[-n:]
    half=len(a)//2
    structure=np.tanh(((a.low.iloc[half:].median()-a.low.iloc[:half].median())+(a.high.iloc[half:].median()-a.high.iloc[:half].median()))/(.5*width))
    ts=[trend(m,k) for k in (60,15,240,1440)]
    if any(x is None for x in ts): return None
    # Previous 60 minutes define older support/resistance, excluding latest 15m.
    old=m.iloc[-75:-15]; recent=m.iloc[-15:]
    if len(old)<60: return None
    sup=float(old.low.quantile(.15)); res=float(old.high.quantile(.85))
    price=float(recent.close.iloc[-1])
    tol=.15*width
    # A breach and reclaim, or a confirmed breakout with a recent successful retest.
    def reclaim(d,level):
        extreme=recent.low.to_numpy() if d==1 else recent.high.to_numpy()
        close=recent.close.to_numpy()
        signed=d*(close-level)
        for j in range(len(recent)-1):
            if d*(extreme[j]-level)<-tol and signed[j+1:].max()>tol and signed[-1]>0:
                return True
        return False
    def retest(d,level):
        signed=d*(recent.close.to_numpy()-level)
        extreme=recent.low.to_numpy() if d==1 else recent.high.to_numpy()
        for j in range(len(recent)-2):
            if signed[j]>tol and np.any(np.abs(extreme[j+1:]-level)<=tol) and signed[-1]>tol and signed[j+1:].min()>=-tol:
                return True
        return False
    bull=reclaim(1,sup) or retest(1,res)
    bear=reclaim(-1,res) or retest(-1,sup)
    sr=float(bull)-float(bear)
    # Signed actual aggressive trade notional; no inferred OI/order-book/whale identities.
    q=float(a.quote.sum()); flow=float((2*a.buy.sum()-q)/max(q,1))
    move=float(a.close.iloc[-1]-a.close.iloc[0])/width
    # Large opposing flow with little opposite price progress is an absorption proxy.
    absorb=-flow*(1-min(1,abs(move))) if flow*move<=0 else flow
    pressure=float(np.clip(.5*flow+.5*absorb,-1,1))
    score=50+50*(.25*structure+.20*ts[0]+.15*ts[1]+.15*sr+.15*pressure+.07*ts[2]+.03*ts[3])
    return dict(direction=float(score),structure=float(structure),hour=ts[0],m15=ts[1],h4=ts[2],daily=ts[3],retest=sr,flow=pressure,support=sup,resistance=res)

def weight_inputs(f,a,k,d,depth,width):
    # compare at the same observable state: reentry/decision bar
    rebound=max(0.,d*(a[k,3]-(a[k,2] if d==1 else a[k,1]))/width)
    return np.array([d*f[k,0],d*f[k,1],f[k,3],rebound],float)

def stop_candidates(depths,weights,opportunity,buffer):
    depths=np.asarray(depths,float); weights=np.asarray(weights,float)
    vals=np.unique(depths)
    # Coverage uses a strict boundary buffer; all observations retain positive weight.
    return [(float(x+buffer),float(weights[depths<=x].sum()),float(x+buffer+opportunity*(1-weights[depths<=x].sum()))) for x in vals]

def local_stop(a,f,ts,i,c,tick_proxy):
    d=c['d']; L,U=c['L'],c['U']; width=U-L; boundary=L if d==1 else U
    start=max(0,int(np.searchsorted(ts,ts[i]//60000*60000-c['n']*60000)))
    episodes=[]; active=None
    for k in range(start,i+1):
        extreme=a[k,2] if d==1 else a[k,1]
        depth=max(0.,-d*(extreme-boundary))
        if depth>0:
            if active is None: active=[depth,k]
            elif depth>active[0]: active=[depth,k]
        # End an independent excursion only after price has reentered the range.
        if active is not None and d*(a[k,3]-boundary)>=.04*width:
            if k<i and np.isfinite(f[k]).all():
                episodes.append((active[0],k,weight_inputs(f,a,k,d,active[0],width)))
            active=None
    if len(episodes)<2: return None,'few_wicks'
    x=weight_inputs(f,a,i,d,0,width)
    X=np.array([e[2] for e in episodes])
    scale=np.array([.75,.75,1.,.08])
    ds=np.sum(W[:4]*((X-x)/scale)**2,axis=1)+W[4]*((ts[i]-np.array([ts[e[1]] for e in episodes]))/(c['n']*60000))**2
    logw=-.5*ds; w=np.exp(logw-logw.max()); w/=w.sum()
    # Fixed uniform mixture avoids letting one event control the estimate.
    w=.75*w+.25/len(w)
    ess=1/float(w@w)
    if ess<1.5: return None,'few_effective_wicks'
    price=c['p']; center=(L+U)/2
    opportunity=max(0.,d*(center-price)-COST*price)
    if opportunity<=0: return None,'no_space'
    depths=np.array([e[0] for e in episodes])
    opts=stop_candidates(depths,w,opportunity,tick_proxy)
    depth,coverage,objective=min(opts,key=lambda z:(z[2],z[0]))
    stop=boundary-d*depth
    risk=d*(price-stop)
    # Do not open after a stop has already been crossed by the current excursion.
    recent=a[max(start,i-5):i+1,2 if d==1 else 1]
    if np.any(d*(recent-stop)<=0): return None,'already_crossed'
    if risk<=0 or risk/price>s.MAXSTOP: return None,'risk'
    rr=opportunity/(risk+COST*price)
    if rr<MIN_RR: return None,'rr'
    return dict(stop=float(stop),rr=float(rr),coverage=coverage,ess=ess,wicks=len(episodes),depth=depth,objective=objective,depths=depths.tolist(),weights=w.tolist()),'pass'

def simulate(a,f,ts,c):
    i=c['i']; j=i+1; end=min(j+MAX_HOLD,len(a)); d=c['d']; stop=c['stop']
    if j>=end: return dict(reason='no_next_bar',net=None)
    entry=float(a[j,0]*(1+d*s.SLIP)); center=(c['L']+c['U'])/2
    risk=d*(entry-stop); opportunity=d*(center-entry)-COST*entry
    if risk<=0 or risk/entry>s.MAXSTOP or opportunity/(risk+COST*entry)<MIN_RR:
        return dict(reason='entry_gap_reject',net=None)
    strong=c['momentum']>=60 and c['forward']; trailing=False; pending=None; adverse_count=0; breakout=False
    initial=stop; breakeven=entry*(1+d*s.FEE)/(1-d*s.FEE)/(1-d*s.SLIP)
    boundary=c['L'] if d==1 else c['U']; opposite=c['U'] if d==1 else c['L']
    width=c['U']-c['L']; mfe=0.; mae=0.
    def finish(px,k,reason):
        fill=float(px*(1-d*s.SLIP)); net=d*(fill-entry)/entry-s.FEE*(1+fill/entry)
        return dict(entry=entry,exit=fill,exit_time=int(ts[k]+5000),net=float(net),reason=reason,breakout=bool(breakout),initial_stop=initial,final_stop=stop,mfe=mfe,mae=mae)
    for k in range(j,end):
        o,h,l,p=a[k,:4]
        if d*(o-stop)<=0: return finish(o,k,'gap_trail' if trailing else 'gap_initial_stop')
        if pending: return finish(o,k,pending)
        bad=l if d==1 else h; good=h if d==1 else l
        if d*(bad-stop)<=0: return finish(stop,k,'trail' if trailing else 'initial_stop')
        if not strong and not trailing and d*(good-center)>=0:
            return finish(center,k,'midpoint')
        mfe=max(mfe,d*(good-entry)/entry); mae=max(mae,-d*(bad-entry)/entry)
        breakout=breakout or d*(p-opposite)>0
        score,forward=momentum(f,k,d)
        strong=forward and score>=(50 if strong else 60)
        # Structural invalidation: repeated outward velocity/acceleration, with sell/buy pressure.
        a0,v0,_,rv,flow,_,_=f[k]
        fail=d*(p-boundary)<-.05*width and d*v0<-.5 and d*a0<-.1 and d*flow<-.15
        adverse_count=adverse_count+1 if fail else 0
        if adverse_count>=2: pending='structure_failure'
        # Use only a completed 1m candle entirely after entry.
        if ts[k]%60000==55000 and k-11>=j and ts[k]-ts[k-11]==55000 and strong:
            mid=(float(a[k-11:k+1,1].max())+float(a[k-11:k+1,2].min()))/2
            if d*(mid-breakeven)>0:
                proposed=next_stop(stop,mid,d)
                if d*(p-proposed)<=0: pending=pending or 'trail_cross_at_close'
                else: stop=proposed; trailing=True
        if not strong and not trailing and d*(p-center)>=0: pending=pending or 'weak_after_midpoint'
    return finish(a[end-1,3],end-1,'timeout')

def events(b,history,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy(); ts=b.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    records=[]; counters=Counter(); cache={}; last={1:None,-1:None}
    for i in range(360,len(b)-MAX_HOLD-1,3):
        if not np.isfinite(f[i-9:i+1]).all(): continue
        minute=ts[i]//60000*60000; j=int(np.searchsorted(mt,minute))
        if j<4320: continue
        if j not in cache:
            band=s.ranges(mv[j-30:j])
            if band is None: cache[j]=None
            else:
                _,L,U,n=band
                ctx=context(allm.iloc[max(0,j-1440*6):j],L,U,n)
                cache[j]=(L,U,n,ctx) if ctx else None
        if cache[j] is None: continue
        L,U,n,ctx=cache[j]; width=U-L; p=float(a[i,3])
        for d in (1,-1):
            if last[d] is not None and int(ts[i])-last[d]<60000: continue
            boundary=L if d==1 else U; loc=d*(p-boundary)/width
            if not -.1<=loc<=.2: continue
            touch=np.min(a[i-5:i+1,2]) if d==1 else np.max(a[i-5:i+1,1])
            if d*(touch-boundary)>.1*width: continue
            if a[i-2:i+1,4].sum()<1000: continue
            prev=d*np.log(a[i-3,3]/a[i-9,3])/(6*f[i,6])
            score,forward=momentum(f,i,d)
            if prev>=-.1 or d*f[i,0]<=.05 or d*f[i,2]<=0 or score<ENTRY_THRESHOLD: continue
            counters['reversal_candidates']+=1
            c=dict(i=i,t=int(ts[i]+5000),d=d,L=L,U=U,n=n,p=p,momentum=score,forward=bool(forward),**ctx)
            stop,reason=local_stop(a,f,ts,i,c,max(p*.0001,width*.01))
            counters[reason]+=1
            if stop is None: continue
            last[d]=int(ts[i])
            c.update(stop); c['symbol']=symbol; c['direction_pass']=bool(ctx['direction']>=DIR_THRESHOLD if d==1 else ctx['direction']<=100-DIR_THRESHOLD)
            c.update(simulate(a,f,ts,c)); records.append(c)
    return records,counters,m

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    syms=v.GROUPS[group].split(); history={sym:pd.DataFrame() for sym in syms}
    records=[]; counts=Counter(); cov=[]; day=v.START
    while day<=v.END:
        for sym in syms:
            path=archives/f'{sym}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(sym,day,archives,False)
                if not verified: raise ValueError('checksum missing')
                rows,st,m=events(b,history[sym],sym); records.extend(rows); counts.update(st)
                history[sym]=pd.concat([history[sym],m]).iloc[-6*1440:]
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha,events=len(rows))
            except Exception as e:
                rec=dict(symbol=sym,day=str(day),status='INVALID',error=str(e))
                history[sym]=pd.DataFrame()
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
        day+=timedelta(days=1)
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(counts))
    print('V5_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)

def portfolio(rows,directional):
    groups={}
    for x in rows:
        if directional and not x['direction_pass']: continue
        groups.setdefault(x['t'],[]).append(x)
    until=-1; trades=[]; rejected=0
    for t,group in sorted(groups.items()):
        if t<until: continue
        # Select with signal-time data only. Never pick using realized return.
        def rank(x):
            directional_strength=x['d']*(x['direction']-50) if directional else 0
            return (directional_strength,x['momentum'],x['rr'],x['symbol'])
        x=max(group,key=rank)
        if x['net'] is None: rejected+=1; continue
        until=x['exit_time']; trades.append(x)
    df=pd.DataFrame(trades)
    st=dict(trades=len(df),rejected_at_entry=rejected)
    if len(df):
        z=df.net.to_numpy(); wins=z[z>0]; losses=z[z<0]; eq=np.r_[0,np.cumsum(z)]
        st.update(win_rate=float(np.mean(z>0)),mean_net=float(z.mean()),sum_net=float(z.sum()),avg_win=float(wins.mean()) if len(wins) else None,avg_loss=float(-losses.mean()) if len(losses) else None,payoff=float(wins.mean()/-losses.mean()) if len(wins) and len(losses) else None,profit_factor=float(wins.sum()/-losses.sum()) if len(losses) else None,max_additive_drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),exit_reasons=dict(Counter(df.reason)),breakout_trades=int(df.breakout.sum()),long_trades=int((df.d==1).sum()),short_trades=int((df.d==-1).sum()))
    return df,st

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts=Counter()
    for g in range(6):
        p=root/f'v5-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        counts.update(json.loads((p/'counts.json').read_text()))
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym,str(v.START+timedelta(days=i))) for group in v.GROUPS for sym in group.split() for i in range((v.END-v.START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected or not (cov.status=='OK').all():
        raise ValueError('incomplete coverage; no reported result')
    summary=dict(scope='EXPLORATORY_FIXED_RULES_NO_ML',events=len(rows),counts=dict(counts),results={})
    # Same rules throughout; previously inspected dates are not independent.
    for name,directional in [('directional',True),('symmetric_control',False)]:
        for window,subset in [('all',rows),('late',[x for x in rows if x['t']>=v.C2])]:
            df,st=portfolio(subset,directional)
            df.to_csv(out/f'{name}_{window}_trades.csv',index=False)
            summary['results'][name+'_'+window]=st
    (out/'report.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(6),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
