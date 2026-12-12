"""V6 fixed rules research, no ML, no live orders.
Probabilities are chronological empirical counts in predeclared score bins.
"""
import argparse,gzip,json
from collections import Counter,defaultdict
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

def scorebin(score): return min(9,max(0,int(score//10)))

def calibration(rows):
    # Count outcomes, not fit weights; one observation per symbol per 30 minutes.
    counts=defaultdict(lambda:[0,0,0]); last={}
    for x in sorted(rows,key=lambda a:(a['t'],a['symbol'])):
        if x['t']+30*60000>CUT1 or x['t']<0 or x['label'] is None: continue
        sym=x['symbol']
        if x['t']-last.get(sym,-10**15)<30*60000: continue
        last[sym]=x['t']; counts[scorebin(x['direction'])][x['label']+1]+=1
    return dict(counts)

def probs(counts,score):
    # Symmetric Dirichlet(1,1,1) smoothing; sparse bins disclosed, never discard
    # for being near 50/50. Conditional probabilities sum to 1 on breakthrough.
    down,none,up=counts.get(scorebin(score),[0,0,0])
    total=down+none+up; denom=total+3
    return dict(p_up=(up+1)/denom,p_down=(down+1)/denom,p_none=(none+1)/denom,
                p_up_given_break=(up+1)/(up+down+2),calibration_n=total)

def choose_side(p,score):
    if p['p_up']>p['p_down']: return 1
    if p['p_down']>p['p_up']: return -1
    return 1 if score>=50 else -1

def simulate(a,f,ts,c,trail=True):
    i=c['i']; j=i+1; end=j+H; d=c['d']; stop=c['stop']
    if end>len(a): return dict(net=None,reason='incomplete')
    entry=float(a[j,0]*(1+d*s.SLIP)); center=(c['L']+c['U'])/2
    risk=d*(entry-stop); opportunity=d*(center-entry)-COST*entry
    if risk<=0 or risk/entry>s.MAXSTOP or opportunity/(risk+COST*entry)<v.MIN_RR:
        return dict(net=None,reason='entry_gap_reject')
    initial=stop; trailing=False; pending=None; mfe=mae=0.; broke=False
    be=entry*(1+d*s.FEE)/(1-d*s.FEE)/(1-d*s.SLIP)
    opposite=c['U'] if d==1 else c['L']
    def finish(px,k,reason,at_open=False):
        fill=float(px*(1-d*s.SLIP)); net=d*(fill-entry)/entry-s.FEE*(1+fill/entry)
        return dict(entry=entry,exit=fill,exit_time=int(ts[k] if at_open else ts[k]+5000),net=float(net),reason=reason,breakout=bool(broke),initial_stop=initial,final_stop=stop,mfe=mfe,mae=mae)
    for k in range(j,end):
        o,h,l,p=a[k,:4]
        if d*(o-stop)<=0: return finish(o,k,'gap_trail' if trailing else 'gap_initial_stop',True)
        if pending: return finish(o,k,pending,True)
        bad=l if d==1 else h; good=h if d==1 else l
        if d*(bad-stop)<=0: return finish(stop,k,'trail' if trailing else 'initial_stop')
        mfe=max(mfe,d*(good-entry)/entry); mae=max(mae,-d*(bad-entry)/entry)
        broke=broke or d*(p-opposite)>0
        acc,vel,v5,rv,flow,eff,sigma=f[k]
        # Fixed reversal rule: 5s and 15s move against position, acceleration
        # negative, at least two consecutive adverse 5s moves, next-open exit.
        if d*acc<-.05 and d*vel<0 and d*v5<0 and d*f[k-1,2]<0:
            pending='reversal_exit' if d*(p-be)>0 else 'reversal_reduce'
        score,forward=momentum(f,k,d)
        if trail and score>=60 and forward and ts[k]%60000==55000 and k-11>=j and ts[k]-ts[k-11]==55000:
            mid=(float(a[k-11:k+1,1].max())+float(a[k-11:k+1,2].min()))/2
            if d*(mid-be)>0:
                proposed=next_stop(stop,mid,d)
                if d*(p-proposed)<=0: pending=pending or 'trail_cross_at_close'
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
    for i in range(720,len(b)-2*H-12):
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
            if j not in ctxcache: ctxcache[j]=context(allm.iloc[max(0,j-6*1440):j],L,U,n)
            ctx=ctxcache[j]
            if ctx is None: counts['no_context']+=1; continue
            c=dict(i=i,t=int(ts[i]+5000),d=d,L=L,U=U,n=n,p=p,momentum=score,forward=bool(forward),symbol=symbol,**ctx)
            stop,reason=v.local_stop(a,f,ts,i,c,max(p*.0001,width*.01)); counts[reason]+=1
            if stop is None: continue
            last[d]=int(ts[i]); c.update(stop)
            c['label']=breakout(m,c['t'],L,U)
            outcomes={}
            for name,fn in [('reversal_trail',lambda:simulate(a,f,ts,c,True)),('reversal_only',lambda:simulate(a,f,ts,c,False)),('v5_exit',lambda:v.simulate(a,f,ts,c))]:
                x=fn()
                if x['net'] is not None: x['post_exit_break']=breakout(m,x['exit_time'],L,U)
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
    print('V6_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)

def portfolio(rows,counts,mode,directional):
    selected=[]
    for c in rows:
        p=probs(counts,c['direction']); side=choose_side(p,c['direction'])
        if directional and side!=c['d']: continue
        x={k:z for k,z in c.items() if k!='outcomes'}; x.update(p); x['preferred_side']=side
        x.update(c['outcomes'][mode])
        # Reuse V5 single-position portfolio, but rank by empirical probability edge.
        x['direction']=50+50*(p['p_up']-p['p_down']) if directional else 50.
        x['direction_pass']=True; selected.append(x)
    df,st=v.portfolio(selected,directional)
    if len(df):
        st['after_exit_same_direction_break']=int((df.post_exit_break==df.d).sum())
        st['after_exit_opposite_break']=int((df.post_exit_break==-df.d).sum())
        st['initial_stop_then_same_break']=int(((df.reason.isin(['initial_stop','gap_initial_stop']))&(df.post_exit_break==df.d)).sum())
    return df,st

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counters=Counter()
    for g in range(len(GROUPS)):
        p=root/f'v6-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        counters.update(json.loads((p/'counts.json').read_text()))
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.80*len(expected): raise ValueError('less than 80% archive coverage; no performance summary')
    counts=calibration(rows)
    report=dict(scope='RESEARCH_ONLY_NO_ML',expected_files=len(expected),verified_files=ok,invalid_files=len(expected)-ok,events=len(rows),counts=dict(counters),
                calibration={str(k):dict(down=z[0],none=z[1],up=z[2]) for k,z in counts.items()},results={})
    for window,subset in [('new_holdout',[c for c in rows if CUT1<=c['t'] and c['t']+60*60000<CUT2]),('previously_explored',[c for c in rows if c['t']>=CUT2])]:
        labeled=[c for c in subset if c['label'] is not None]
        breaks=[c for c in labeled if c['label']!=0]
        report[window+'_direction_eval']=dict(events=len(labeled),breaks=len(breaks),correct=sum(choose_side(probs(counts,c['direction']),c['direction'])==c['label'] for c in breaks),brier=float(np.mean([sum((probs(counts,c['direction'])[key]-float(c['label']==d))**2 for key,d in [('p_up',1),('p_down',-1),('p_none',0)]) for c in labeled])) if labeled else None)
        for mode in ('reversal_trail','reversal_only','v5_exit'):
            for directional in (True,False):
                name=window+'_'+mode+('_prob' if directional else '_control')
                df,st=portfolio(subset,counts,mode,directional); df.to_csv(out/(name+'.csv'),index=False); report['results'][name]=st
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
