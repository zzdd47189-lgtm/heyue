"""V23 long-only altcoin trend: >=16 bullish candles in 20 minutes and >=2% rise, unchanged wick stop and 25% trail. Research only."""
from v21_rules import SYMS,GROUPS,START,END,OLD_START,OLD_CUT,s,r
from collections import Counter
from datetime import timedelta
from pathlib import Path
import argparse,gzip,json
import numpy as np
import pandas as pd

STREAK=20
MIN_BULLISH=16
MIN_RISE=.02
WICK_MULT=1.20
MIN_RISK=.0002
ALPHA=.25

class Position:
    def __init__(self,raw,t,wick,signal):
        self.raw=float(raw); self.entry=float(raw*(1+s.SLIP)); self.t=int(t)
        self.wick=float(wick); self.risk=max(WICK_MULT*wick,MIN_RISK*raw)
        self.stop=float(raw-self.risk); self.initial_stop=self.stop
        self.signal=signal; self.trailing=False; self.pending=False
        self.last_price=raw; self.last_time=t; self.updates=0

    def finish(self,price,t,reason,censored=False):
        fill=float(price*(1-s.SLIP))
        gross=float((price-self.raw)/self.raw)
        net=float((fill-self.entry-s.FEE*(self.entry+fill))/self.entry)
        return dict(t=self.t,exit_time=int(t),entry=self.entry,raw_entry=self.raw,exit=fill,
                    raw_exit=float(price),gross=None if censored else gross,net=None if censored else net,
                    marked_net=net,censored=censored,reason=reason,initial_stop=self.initial_stop,
                    final_stop=self.stop,initial_risk=float(self.risk/self.raw),mean_lower_wick=self.wick,
                    trail_updates=self.updates,**self.signal)

    def step(self,a,ts,k):
        o,h,l,p=map(float,a[k,:4]); t=int(ts[k])
        self.last_price=p; self.last_time=t+5000
        if o<=self.stop: return self.finish(o,t,'gap_trail' if self.trailing else 'gap_initial_stop')
        if self.pending: return self.finish(o,t,'trail_cross_at_close')
        if l<=self.stop: return self.finish(self.stop,t+5000,'trail_stop' if self.trailing else 'initial_stop')
        if k>=11 and t%60000==55000 and t-ts[k-11]==55000 and ts[k-11]>=self.t:
            if p>a[k-11,0] and k>=12 and p>a[k-12,3]:
                low=float(a[k-11:k+1,2].min()); high=float(a[k-11:k+1,1].max())
                proposal=low+ALPHA*(high-low)
                if proposal>self.stop:
                    self.updates+=1
                    if p<=proposal: self.pending=True
                    else: self.stop=proposal; self.trailing=True
        return None

def signals(b,tail,history):
    z=pd.concat([tail,b]) if len(tail) else b
    a=z[s.COLS].to_numpy(); ts=z.index.to_numpy()
    g=b.groupby(b.index//60000*60000)
    m=g.agg({'open':'first','high':'max','low':'min','close':'last'})
    m=m[g.size()==12]
    allm=pd.concat([history,m]); times=allm.index.to_numpy(); vals=allm[['open','high','low','close']].to_numpy()
    up=vals[:,3]>vals[:,0]; streak=0; candidates={}; max_streak=0
    was_qualified=False; contiguous=0
    for j in range(len(vals)):
        if j and times[j]-times[j-1]!=60000:
            streak=0; contiguous=0; was_qualified=False
        contiguous+=1
        streak=streak+1 if up[j] else 0
        in_day=times[j]>=int(b.index[0]//60000*60000)
        if in_day: max_streak=max(max_streak,streak)
        if contiguous<STREAK: continue
        candles=vals[j-STREAK+1:j+1]
        rise=float(candles[-1,3]/candles[0,0]-1)
        bullish=int(np.sum(up[j-STREAK+1:j+1]))
        qualified=bullish>=MIN_BULLISH and rise>=MIN_RISE-1e-12
        fresh=qualified and not was_qualified
        was_qualified=qualified
        if not in_day or not fresh: continue
        k=int(np.searchsorted(ts,times[j]+55000))
        if k>=len(ts) or ts[k]!=times[j]+55000: continue
        wick=float(np.mean(np.maximum(np.minimum(candles[:,0],candles[:,3])-candles[:,2],0.)))
        signal=dict(signal_time=int(ts[k]+5000),streak=STREAK,bullish_count=bullish,
                    streak_return=rise,all_closes_rising=bool(np.all(np.diff(candles[:,3])>0)))
        candidates[k]=(wick,signal)
    return a,ts,m,z.iloc[-12:].copy(),candidates,max_streak

def process(b,tail,history,state,symbol):
    a,ts,m,newtail,candidates,max_streak=signals(b,tail,history)
    pos,pending=state; rows=[]; counts=Counter(signals=len(candidates),max_streak=max_streak)
    def add(x):
        x['symbol']=symbol; rows.append(x)
    for k in range(len(tail),len(a)):
        t=int(ts[k])
        if k and t-ts[k-1]!=5000:
            if pos is not None:
                add(pos.finish(pos.last_price,pos.last_time,'data_gap_censored',True)); pos=None
            pending=None
        if pending is not None and pos is None:
            wick,signal=pending; pending=None; raw=float(a[k,0])
            if raw-max(WICK_MULT*wick,MIN_RISK*raw)>0:
                pos=Position(raw,t,wick,signal); counts['entries']+=1
            else: counts['invalid_stop']+=1
        if pos is not None:
            result=pos.step(a,ts,k)
            if result is not None: add(result); pos=None
        if k in candidates:
            if pos is None: pending=candidates[k]
            else: counts['overlap_skipped']+=1
    return rows,counts,m,newtail,(pos,pending)

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    records=[]; cov=[]; counts=Counter(); longest=0
    for base in GROUPS[group]:
        sym=base+'USDT'; history=pd.DataFrame(); tail=pd.DataFrame(); state=(None,None); day=START
        while day<=END:
            path=archives/f'{sym}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(sym,day,archives,False)
                if not verified: raise ValueError('checksum missing')
            except Exception as e:
                rec=dict(symbol=sym,day=str(day),status='INVALID',error=str(e))
                if state[0] is not None:
                    x=state[0].finish(state[0].last_price,state[0].last_time,'data_gap_censored',True)
                    x['symbol']=sym; records.append(x)
                state=(None,None); history=pd.DataFrame(); tail=pd.DataFrame()
            else:
                rows,ct,m,tail,state=process(b,tail,history,state,sym)
                longest=max(longest,ct.pop('max_streak',0)); counts.update(ct); records.extend(rows)
                # Preserve prior window qualification across midnight.
                history=pd.concat([history,m]).iloc[-1440:]
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha,signals=ct['signals'],entries=ct['entries'])
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
        if state[0] is not None:
            x=state[0].finish(state[0].last_price,state[0].last_time,'sample_end_censored',True)
            x['symbol']=sym; records.append(x)
    counts['max_streak']=longest
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(counts))
    print('V23_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)

def metrics(rows):
    done=[x for x in rows if not x['censored']]
    a=np.array([x['net'] for x in done]); g=np.array([x['gross'] for x in done])
    w=a[a>0]; l=a[a<0]
    return dict(started=len(rows),completed=len(done),censored=len(rows)-len(done),
        net_mean=float(a.mean()) if len(a) else None,gross_mean=float(g.mean()) if len(g) else None,
        win_rate=float(np.mean(a>0)) if len(a) else None,gross_win_rate=float(np.mean(g>0)) if len(g) else None,
        avg_win=float(w.mean()) if len(w) else None,avg_loss=float(-l.mean()) if len(l) else None,
        payoff=float(w.mean()/-l.mean()) if len(w) and len(l) else None,
        profit_factor=float(w.sum()/-l.sum()) if len(l) else None,
        median_initial_risk=float(np.median([x['initial_risk'] for x in done])) if done else None,
        median_hold_seconds=float(np.median([(x['exit_time']-x['t'])/1000 for x in done])) if done else None,
        all_closes_rising=sum(x['all_closes_rising'] for x in done),
        exit_reasons=dict(Counter(x['reason'] for x in done)),
        marked_mean=float(np.mean([x['marked_net'] for x in rows])) if rows else None)

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts=Counter(); longest=0
    for g in range(len(GROUPS)):
        p=root/f'v23-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        ct=json.loads((p/'counts.json').read_text()); longest=max(longest,ct.pop('max_streak',0)); counts.update(ct)
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.8*len(expected): raise ValueError('less than 80% archive coverage')
    rows.sort(key=lambda x:(x['t'],x['symbol']))
    report=dict(scope='V23_LONG_ONLY_16_OF_20_RISE_2_PERCENT',verified_files=ok,invalid_files=len(expected)-ok,
        counts=dict(counts,max_streak=longest),rules=dict(window_minutes=STREAK,min_bullish=MIN_BULLISH,min_rise=MIN_RISE,wick_multiplier=WICK_MULT,minimum_risk=MIN_RISK,alpha=ALPHA),
        caveat='research only; first qualification of rolling 20 complete minutes with >=16 close>open and >=2% rise; doji counts as nonbullish; independent symbols; no funding/liquidation; no fixed time exit; reused historical period',
        all_150d=metrics(rows),earlier_60d=metrics([x for x in rows if x['t']<OLD_CUT]),original_90d=metrics([x for x in rows if x['t']>=OLD_CUT]),
        trades=rows if len(rows)<=30 else None)
    pd.DataFrame(rows).to_csv(out/'trades.csv',index=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
