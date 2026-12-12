"""V12 reverse signal and entry unchanged; reversal pivot plus causal weighted volatility buffer, research only."""
import argparse,gzip,json
from collections import Counter
from datetime import date,timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import strategy as s
import research as r
import v5_rules as v
from v4_adaptive import momentum,next_stop

SYMS=('DOGE XRP SOL ADA LINK BTC ETH BNB AVAX DOT LTC BCH TRX XLM NEAR AAVE UNI FIL APT SUI ARB OP INJ HBAR FET '
      '1000PEPE 1000BONK 1000SHIB 1000FLOKI WIF SEI TIA JUP RENDER WLD TON ETC ATOM ALGO CRV').split()
GROUPS=[SYMS[i:i+2] for i in range(0,len(SYMS),2)]
START=date(2026,9,12); END=date(2026,12,10)
CUT1=int(pd.Timestamp('2026-10-12',tz='UTC').timestamp()*1000)
CUT2=int(pd.Timestamp('2026-11-11',tz='UTC').timestamp()*1000)
H=360; COST=v.COST

def ranges(o):
    best=None
    for n in (30,45,60):
        if len(o)<n: continue
        h,l,c=o[-n:].T
        U=float(np.quantile(h,.85)); L=float(np.quantile(l,.15)); w=U-L
        if not .008<=w/((U+L)/2)<=.03: continue
        if np.mean((c>=L)&(c<=U))<.75: continue
        if abs(np.polyfit(np.arange(n),c,1)[0])*(n-1)>.35*w: continue
        half=n//2
        if max(abs(np.quantile(h[:half],.85)-np.quantile(h[half:],.85)),abs(np.quantile(l[:half],.15)-np.quantile(l[half:],.15)))>.25*w: continue
        def touches(x): return int(np.sum(x&~np.r_[False,x[:-1]]))
        up=touches(h>=U-.10*w); down=touches(l<=L+.10*w)
        if min(up,down)<4: continue
        rank=min(up,down)+.01*n
        if best is None or rank>best[0]: best=(rank,L,U,n)
    return best

def context(m,L,U,n):
    x=v.context(m,L,U,n)
    if x is None: return None
    a=m.iloc[-n:]; w=U-L
    # Fixed structure: lows rising into resistance or highs falling into support.
    half=len(a)//2
    low_shift=(a.low.iloc[half:].median()-a.low.iloc[:half].median())/w
    high_shift=(a.high.iloc[half:].median()-a.high.iloc[:half].median())/w
    structure=float(np.tanh(2*(low_shift+high_shift)))
    x['structure']=structure
    x['direction']=float(50+50*(.25*x['retest']+.25*structure+.20*x['flow']+.15*x['hour']+.10*x['m15']+.03*x['h4']+.02*x['daily']))
    return x

def breakout(m,when,L,U):
    # First two consecutive completed minute closes beyond frozen rails + 5% width.
    start=((int(when)+59999)//60000)*60000
    sub=m[(m.index>=start)&(m.index<start+30*60000)]
    if len(sub)!=30 or np.any(np.diff(sub.index.to_numpy())!=60000): return None
    w=U-L; p=sub.close.to_numpy()
    a=np.where(p>U+.05*w,1,np.where(p<L-.05*w,-1,0))
    for j in range(1,len(a)):
        if a[j]!=0 and a[j]==a[j-1]: return int(a[j])
    return 0

def direction_support(score):
    # Fixed weighted indicator score, not a calibrated probability.
    up=float(np.clip(score/100.,0.,1.))
    return dict(up_support=up,down_support=1.-up)

def choose_side(score):
    # No minimum advantage threshold. Exactly neutral permits either candidate.
    return 1 if score>50 else -1 if score<50 else 0

def edge_strength(a,ts,i,L,U,n,d):
    """Completed, independent touch episodes only; no future samples."""
    width=U-L; boundary=L if d==1 else U
    start=int(np.searchsorted(ts,ts[i]//60000*60000-n*60000))
    # Last touch cannot be scored before its full 60-second response is observed.
    extreme=a[:,2 if d==1 else 1]
    episodes=[]; armed=True; k=start
    while k<=i-12:
        if not armed:
            if d*(a[k,3]-boundary)>=.18*width: armed=True
            k+=1; continue
        if d*(extreme[k]-boundary)>.10*width:
            k+=1; continue
        z=a[k:k+13]; adverse=z[:,2 if d==1 else 1]
        base=float(np.min(d*(adverse[:4]-boundary)))
        # Response measured after the first 15 seconds of the touch.
        signed=d*(z[:,3]-boundary)
        height=max(0.,float(np.max(signed[3:]))-base)/width
        speed=max(0.,float(np.max(signed[3:7]))-base)/width
        attack=z[:4]; q=float(attack[:,4].sum())
        imbalance=float(d*(2*attack[:,5].sum()-q)/max(q,1.))
        # Relative rebound per adverse aggressive flow, bounded proxy.
        resistance=height/(.25+max(0.,-imbalance))
        episodes.append((int(ts[k]),height,speed,resistance))
        armed=False; k+=13
    if len(episodes)<2: return 0.,len(episodes)
    recent=np.array(episodes[-1][1:]); prior=np.median(np.array([e[1:] for e in episodes[-4:-1]]),axis=0)
    changes=np.tanh(np.log((recent+.02)/(prior+.02)))
    height,speed,absorb=map(float,changes)
    timing=0.
    if len(episodes)>=3:
        gap=episodes[-1][0]-episodes[-2][0]
        old=np.median(np.diff([e[0] for e in episodes[-5:-1]]))
        if old>0: timing=float(np.tanh(np.log(max(gap,5000)/old)))
    return float(.40*height+.25*speed+.20*absorb+.15*timing),len(episodes)

def fast_evidence(a,f,i,width):
    # Signed price progress and executed aggressive notional (15/30/60 seconds).
    moves=[]; flows=[]
    for n in (3,6,12):
        z=a[i-n+1:i+1]; q=float(z[:,4].sum())
        flows.append(float((2*z[:,5].sum()-q)/max(q,1.)))
        moves.append(float(np.tanh((a[i,3]-a[i-n,3])/(.10*width))))
    weights=np.array([.5,.3,.2])
    progress=float(weights@moves); flow=float(weights@flows)
    return float(.50*progress+.30*flow+.20*np.tanh(f[i,0])),progress,flow

def confirm_structure(a,i,L,U,d):
    # Reclaim range, two closes in the intended direction, break recent 15s extreme.
    width=U-L; boundary=L if d==1 else U
    p=float(a[i,3])
    trigger=float(np.max(a[i-3:i,1])) if d==1 else float(np.min(a[i-3:i,2]))
    return bool(d*(p-boundary)>=.03*width and d*(p-trigger)>0 and
                d*(p-a[i-1,3])>0 and d*(a[i-1,3]-a[i-2,3])>0)

def current_direction(a,f,ts,i,L,U,n,ctx):
    support,sn=edge_strength(a,ts,i,L,U,n,1)
    resistance,rn=edge_strength(a,ts,i,L,U,n,-1)
    decay=(support-resistance)/2.
    fast,progress,flow=fast_evidence(a,f,i,U-L)
    slow=(ctx['direction']-50)/50.
    score=50+50*(.40*decay+.35*fast+.25*slow)
    return dict(direction=float(score),slow_direction=float(ctx['direction']),support_strength=support,
                resistance_strength=resistance,support_episodes=sn,resistance_episodes=rn,
                decay_edge=decay,fast_evidence=fast,fast_progress=progress,fast_flow=flow)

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
                episodes.append((active[0],k,v.weight_inputs(f,a,k,d,active[0],width)))
            active=None
    if len(episodes)<2: return None,'few_wicks'
    x=v.weight_inputs(f,a,i,d,0,width)
    X=np.array([e[2] for e in episodes])
    scale=np.array([.75,.75,1.,.08])
    ds=np.sum(v.W[:4]*((X-x)/scale)**2,axis=1)+v.W[4]*((ts[i]-np.array([ts[e[1]] for e in episodes]))/(c['n']*60000))**2
    logw=-.5*ds; w=np.exp(logw-logw.max()); w/=w.sum()
    # Fixed uniform mixture avoids letting one event control the estimate.
    w=.75*w+.25/len(w)
    ess=1/float(w@w)
    if ess<1.5: return None,'few_effective_wicks'
    price=c['p']; center=(L+U)/2
    opportunity=max(0.,d*(center-price)-COST*price)
    if opportunity<=0: return None,'no_space'
    depths=np.array([e[0] for e in episodes])
    opts=v.stop_candidates(depths,w,opportunity,tick_proxy)
    depth,coverage,objective=min(opts,key=lambda z:(z[2],z[0]))
    stop=boundary-d*depth
    risk=d*(price-stop)
    # A past wick crossing the proposed stop is not an entry rejection.
    # Only the signal price and simulated execution must have valid prospective risk.
    if risk<=0 or risk/price>s.MAXSTOP: return None,'risk'
    rr=opportunity/(risk+COST*price)
    if rr<v.MIN_RR: return None,'rr'
    return dict(stop=float(stop),rr=float(rr),coverage=coverage,ess=ess,wicks=len(episodes),depth=depth,objective=objective,depths=depths.tolist(),weights=w.tolist()),'pass'

def reverse_signal(c):
    # Preserve signal time and original qualification. Flip side and support.
    return {**c,'original_d':c['d'],'original_direction':c['direction'],
            'original_stop':c['stop'],'d':-c['d'],'direction':100.-c['direction']}

def reverse_entry(raw_open,c):
    original_d=c['original_d']; d=c['d']
    original_entry=float(raw_open*(1+original_d*s.SLIP))
    original_risk=original_d*(original_entry-c['original_stop'])
    opportunity=original_d*((c['L']+c['U'])/2-original_entry)-COST*original_entry
    # Original signal execution must qualify, just as it did in V7.
    if original_risk<=0 or original_risk/original_entry>s.MAXSTOP or opportunity/(original_risk+COST*original_entry)<v.MIN_RR:
        return None
    entry=float(raw_open*(1+d*s.SLIP))
    # Equal prospective percentage price risk, reflected around the new fill.
    risk=entry*original_risk/original_entry
    return entry,entry-d*risk

WAIT=360  # 30 minutes from the original signal, no future direction fitting.

def reversal_stop(a,ts,k,entry,pivot,width,d):
    # Only completed candles at or before the entry decision are used.
    # All four components are expressed in price units, never mixed units.
    if k<179 or ts[k]%60000!=55000 or ts[k]-ts[k-179]!=179*5000:
        return None
    bars=a[k-179:k+1,:4].reshape(15,12,4)
    opens=bars[:,0,0]; highs=bars[:,:,1].max(axis=1)
    lows=bars[:,:,2].min(axis=1); closes=bars[:,-1,3]
    tr=np.maximum(highs[1:]-lows[1:],np.maximum(abs(highs[1:]-closes[:-1]),abs(lows[1:]-closes[:-1])))
    volatility=float(np.median(tr[-5:]))
    wick=np.minimum(opens,closes)-lows if d==1 else highs-np.maximum(opens,closes)
    wick_depth=float(np.quantile(np.maximum(wick,0),.75))
    recent=a[k-14:k+1,3]
    adverse=float(max(0.,np.max(-d*(recent[3:]-recent[:-3]))))
    buffer=max(.0002*entry,.50*(.10*width)+.25*volatility+.15*wick_depth+.10*adverse)
    stop=float(pivot-d*buffer)
    risk=d*(entry-stop)/entry
    # Never clip a stop inside the reversal structure; reject excessive risk.
    if not 0<risk<=s.MAXSTOP: return None
    return stop

def wait_entry(a,ts,c):
    i=c['i']; d=c['d']; width=c['U']-c['L']; rail=c['U'] if d==1 else c['L']
    outside=0; confirmed=False; touch=None
    # Scan completed candles in chronological order; entry only at next 5s open.
    for k in range(i+1,min(i+WAIT+1,len(a)-1)):
        if ts[k]%60000!=55000 or k-11<=i or ts[k]-ts[k-11]!=55000: continue
        p=float(a[k,3]); signed=d*(p-rail)
        if not confirmed:
            outside=outside+1 if signed>.05*width else 0
            if outside>=2: confirmed=True
            continue
        extreme=float(a[k-11:k+1,2].min()) if d==1 else float(a[k-11:k+1,1].max())
        distance=d*(extreme-rail)
        if signed<-.20*width: return None,'breakout_failed_before_entry'
        if -.10*width<=distance<=.10*width:
            touch=extreme if touch is None else (min(touch,extreme) if d==1 else max(touch,extreme))
        elif distance<-.10*width:
            touch=None
        if touch is None or signed<=.05*width or d*(p-a[k-12,3])<=0: continue
        j=k+1; entry=float(a[j,0]*(1+d*s.SLIP))
        if not .0<=d*(entry-rail)<=.30*width: return None,'retest_entry_gap_or_chase'
        stop=reversal_stop(a,ts,k,entry,touch,width,d)
        if stop is None: return None,'structural_risk_reject'
        return (j,entry,stop),'pass'
    return None,'no_retest' if confirmed else 'no_confirmed_breakout'

def simulate(a,f,ts,c,trail=True):
    d=c['d']
    fill,why=wait_entry(a,ts,c)
    if fill is None: return dict(net=None,reason=why)
    j,entry,stop=fill; end=j+H
    if end>len(a): return dict(net=None,reason='incomplete')
    initial=stop; trailing=False; pending=None
    mfe=mae=0.; broke=True; outside=inside=0; minutes=[]
    width=c['U']-c['L']; rail=c['U'] if d==1 else c['L']
    be=entry*(1+d*s.FEE)/(1-d*s.FEE)/(1-d*s.SLIP)
    buffer=max(.05*width,.0002*entry)
    def finish(px,k,reason,at_open=False):
        fill=float(px*(1-d*s.SLIP))
        net=d*(fill-entry)/entry-s.FEE*(1+fill/entry)
        return dict(entry=entry,entry_time=int(ts[j]),exit=fill,exit_time=int(ts[k] if at_open else ts[k]+5000),
                    net=float(net),reason=reason,breakout=bool(broke),initial_stop=initial,
                    final_stop=stop,mfe=mfe,mae=mae)
    for k in range(j,end):
        o,h,l,p=a[k,:4]
        if d*(o-stop)<=0: return finish(o,k,'gap_trail' if trailing else 'gap_initial_stop',True)
        if pending: return finish(o,k,pending,True)
        bad=l if d==1 else h; good=h if d==1 else l
        if d*(bad-stop)<=0: return finish(stop,k,'trail' if trailing else 'initial_stop')
        mfe=max(mfe,d*(good-entry)/entry); mae=max(mae,-d*(bad-entry)/entry)
        # Only complete 1-minute candles entirely after entry affect structure.
        if ts[k]%60000!=55000 or k-11<j or ts[k]-ts[k-11]!=55000: continue
        high=float(a[k-11:k+1,1].max()); low=float(a[k-11:k+1,2].min())
        minutes.append((high,low))
        signed=d*(p-rail)
        outside=outside+1 if signed>.05*width else 0
        broke=broke or outside>=2
        # Prior to breakout, deeper return to range invalidates the attempt.
        # After breakout, two closes back inside the rail invalidate it.
        threshold=-.05*width if broke else -.20*width
        inside=inside+1 if signed<threshold else 0
        if inside>=2:
            pending='failed_breakout' if broke else 'structure_failure'
            continue
        # No seconds-level reversal exit. After confirmed breakout, trail
        # behind 3 complete minute extremes, with buffer, only above breakeven.
        if trail and broke and len(minutes)>=3:
            extreme=min(z[1] for z in minutes[-3:]) if d==1 else max(z[0] for z in minutes[-3:])
            proposed=extreme-d*buffer
            if d*(proposed-be)>0 and d*(proposed-stop)>0:
                if d*(p-proposed)<=0: pending='trail_cross_at_close'
                else: stop=proposed; trailing=True
    return finish(a[end-1,3],end-1,'timeout')

def events(b,history,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy(); ts=b.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    # Drop minute candles with fewer than 12 bars at archive edges.
    sizes=b.groupby(b.index//60000*60000).size()
    m=m[sizes==12]
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    records=[]; counts=Counter(); cache={}; ctxcache={}; last={1:None,-1:None}
    for i in range(720,len(b)-2*H-WAIT-12):
        if not np.isfinite(f[i-9:i+1]).all(): continue
        minute=int(ts[i]//60000*60000); j=int(np.searchsorted(mt,minute))
        if j<4320: continue
        if j not in cache: cache[j]=ranges(mv[j-60:j])
        band=cache[j]
        if band is None: continue
        _,L,U,n=band; width=U-L; p=float(a[i,3])
        for d in (1,-1):
            if last[d] is not None and int(ts[i])-last[d]<60000: continue
            boundary=L if d==1 else U; loc=d*(p-boundary)/width
            if not -.1<=loc<=.2: continue
            touch=np.min(a[i-5:i+1,2]) if d==1 else np.max(a[i-5:i+1,1])
            if d*(touch-boundary)>.1*width or a[i-2:i+1,4].sum()<1000: continue
            prev=d*np.log(a[i-3,3]/a[i-9,3])/(6*f[i,6])
            if prev>=-.1 or d*f[i,0]<=.05 or d*f[i,2]<=0: continue
            score,forward=momentum(f,i,d)
            if score<v.ENTRY_THRESHOLD: continue
            counts['reversal_candidates']+=1
            if not confirm_structure(a,i,L,U,d):
                counts['structure_unconfirmed']+=1; continue
            if j not in ctxcache: ctxcache[j]=context(allm.iloc[max(0,j-6*1440):j],L,U,n)
            ctx=ctxcache[j]
            if ctx is None: counts['no_context']+=1; continue
            evidence=current_direction(a,f,ts,i,L,U,n,ctx)
            c=dict(i=i,t=int(ts[i]+5000),d=d,L=L,U=U,n=n,p=p,momentum=score,forward=bool(forward),symbol=symbol,**{**ctx,**evidence})
            if choose_side(c['direction']) not in (0,d):
                counts['direction_mismatch']+=1; continue
            stop,reason=local_stop(a,f,ts,i,c,max(p*.0001,width*.01)); counts[reason]+=1
            if stop is None: continue
            last[d]=int(ts[i]); c.update(stop)
            c['label']=breakout(m,c['t'],L,U)
            c=reverse_signal(c)
            outcomes={}
            for name,fn in [('reversal_trail',lambda:simulate(a,f,ts,c,True))]:
                x=fn()
                if x['net'] is not None:
                    x['post_exit_break']=breakout(m,x['exit_time'],L,U)
                    x['entry_label']=breakout(m,x['entry_time'],L,U)
                outcomes[name]=x
            c['outcomes']=outcomes; records.append(c)
    return records,counts,m

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    records=[]; cov=[]; counts=Counter()
    for base in GROUPS[group]:
        sym=base+'USDT'; history=pd.DataFrame(); day=START
        while day<=END:
            path=archives/f'{sym}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(sym,day,archives,False)
                if not verified: raise ValueError('checksum missing')
                rows,st,m=events(b,history,sym); records.extend(rows); counts.update(st)
                history=pd.concat([history,m]).iloc[-6*1440:]
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha,events=len(rows))
            except Exception as e:
                rec=dict(symbol=sym,day=str(day),status='INVALID',error=str(e)); history=pd.DataFrame()
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(counts))
    print('V12_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)

def portfolio(rows,mode,directional):
    selected=[]
    for c in rows:
        outcome=c['outcomes'][mode]
        if outcome['net'] is None: continue
        p=direction_support(c['direction']); side=choose_side(c['direction'])
        if directional and side not in (0,c['d']): continue
        x={k:z for k,z in c.items() if k!='outcomes'}; x.update(p); x['preferred_side']=side
        x.update(outcome)
        x['signal_time']=c['t']; x['signal_label']=c['label']
        x['t']=outcome['entry_time']; x['label']=outcome['entry_label']
        x['direction_pass']=True; selected.append(x)
    df,st=v.portfolio(selected,directional)
    st['eligible_fills']=len(selected)
    st['overlap_skipped']=len(selected)-len(df)
    if len(df):
        st['after_exit_same_direction_break']=int((df.post_exit_break==df.d).sum())
        st['after_exit_opposite_break']=int((df.post_exit_break==-df.d).sum())
        st['initial_stop_then_same_break']=int(((df.reason.isin(['initial_stop','gap_initial_stop']))&(df.post_exit_break==df.d)).sum())
        st['mean_wait_seconds']=float(np.mean((df.t-df.signal_time)/1000.))
    return df,st

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counters=Counter()
    for g in range(len(GROUPS)):
        p=root/f'v12-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        counters.update(json.loads((p/'counts.json').read_text()))
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.80*len(expected): raise ValueError('less than 80% archive coverage; no performance summary')
    report=dict(scope='V12_RESEARCH_ONLY_REVERSAL_PIVOT_STOP',expected_files=len(expected),verified_files=ok,invalid_files=len(expected)-ok,events=len(rows),counts=dict(counters),results={})
    # All 90 days are evaluated. Subperiods are reporting only, never used to select parameters.
    windows=[('all_90d',rows),('sep_oct',[c for c in rows if c['t']<CUT1]),
             ('oct_nov',[c for c in rows if CUT1<=c['t']<CUT2]),
             ('nov_dec',[c for c in rows if c['t']>=CUT2])]
    for window,subset in windows:
        labeled=[c for c in subset if c['label'] is not None]
        breaks=[c for c in labeled if c['label']!=0]
        nonneutral=[c for c in breaks if choose_side(c['direction'])!=0]
        correct=sum(choose_side(c['direction'])==c['label'] for c in nonneutral)
        report[window+'_direction_eval']=dict(events=len(labeled),up=sum(c['label']==1 for c in labeled),down=sum(c['label']==-1 for c in labeled),no_break=sum(c['label']==0 for c in labeled),breaks=len(breaks),nonneutral_breaks=len(nonneutral),correct=correct,accuracy=correct/len(nonneutral) if nonneutral else None)
        name=window+'_pivot_stop_reverse'
        df,st=portfolio(subset,'reversal_trail',True)
        st['candidate_rejections']=dict(Counter(c['outcomes']['reversal_trail']['reason'] for c in subset if c['outcomes']['reversal_trail']['net'] is None))
        if len(df):
            st['entry_same_direction_break']=int((df.label==df.d).sum())
            st['entry_opposite_break']=int((df.label==-df.d).sum())
            st['entry_no_break']=int((df.label==0).sum())
            st['entry_label_missing']=int(df.label.isna().sum())
            st['median_holding_seconds']=float(np.median((df.exit_time-df.t)/1000.))
            st['mean_holding_seconds']=float(np.mean((df.exit_time-df.t)/1000.))
            risk=df.d*(df.entry-df.initial_stop)/df.entry
            st['mean_initial_risk']=float(risk.mean())
            st['median_initial_risk']=float(risk.median())
            st['risk_cap_trades']=int((risk>=s.MAXSTOP-1e-10).sum())
        df.to_csv(out/(name+'.csv'),index=False); report['results'][name]=st
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
