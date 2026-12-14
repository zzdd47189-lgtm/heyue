"""V24 controlled five-way wick stop comparison, identical V23 entry and 25% trail. Research only."""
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

MULTS=(1.2,2.,3.,4.,5.)
from v23_rules import Position as BasePosition, signals, metrics

class Position(BasePosition):
    def __init__(self,raw,t,wick,signal,mult):
        super().__init__(raw,t,wick,signal)
        self.mult=mult
        self.risk=max(mult*wick,MIN_RISK*raw)
        self.stop=self.initial_stop=float(raw-self.risk)
    def finish(self,price,t,reason,censored=False):
        x=super().finish(price,t,reason,censored)
        x['mult']=self.mult
        return x

def process(prep,tail,state,symbol,mult):
    a,ts,m,newtail,candidates,max_streak=prep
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
            if raw-max(mult*wick,MIN_RISK*raw)>0:
                pos=Position(raw,t,wick,signal,mult); counts['entries']+=1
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
    records=[]; cov=[]; counts={str(mult):Counter() for mult in MULTS}; longest=0
    for base in GROUPS[group]:
        sym=base+'USDT'; history=pd.DataFrame(); tail=pd.DataFrame(); states={mult:(None,None) for mult in MULTS}; day=START
        while day<=END:
            path=archives/f'{sym}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(sym,day,archives,False)
                if not verified: raise ValueError('checksum missing')
            except Exception as e:
                rec=dict(symbol=sym,day=str(day),status='INVALID',error=str(e))
                for mult,state in states.items():
                    if state[0] is not None:
                        x=state[0].finish(state[0].last_price,state[0].last_time,'data_gap_censored',True)
                        x['symbol']=sym; records.append(x)
                states={mult:(None,None) for mult in MULTS}; history=pd.DataFrame(); tail=pd.DataFrame()
            else:
                prep=signals(b,tail,history)
                for mult in MULTS:
                    rows,ct,m,newtail,states[mult]=process(prep,tail,states[mult],sym,mult)
                    longest=max(longest,ct.pop('max_streak',0)); counts[str(mult)].update(ct); records.extend(rows)
                history=pd.concat([history,m]).iloc[-1440:]; tail=newtail
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha,signals=len(prep[4]))
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
        for mult,state in states.items():
            if state[0] is not None:
                x=state[0].finish(state[0].last_price,state[0].last_time,'sample_end_censored',True)
                x['symbol']=sym; records.append(x)
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(dict(max_streak=longest,by_mult=counts)))
    print('V24_SHARD_COMPLETE',group,len(records),flush=True)

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts={str(mult):Counter() for mult in MULTS}; longest=0
    for g in range(len(GROUPS)):
        p=root/f'v24-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        ct=json.loads((p/'counts.json').read_text()); longest=max(longest,ct['max_streak'])
        for mult in MULTS: counts[str(mult)].update(ct['by_mult'][str(mult)])
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.8*len(expected): raise ValueError('less than 80% archive coverage')
    rows.sort(key=lambda x:(x['t'],x['symbol']))
    results=[]
    for mult in MULTS:
        z=[x for x in rows if x['mult']==mult]
        results.append(dict(mult=mult,counts=dict(counts[str(mult)]),all_150d=metrics(z),
            earlier_60d=metrics([x for x in z if x['t']<OLD_CUT]),
            original_90d=metrics([x for x in z if x['t']>=OLD_CUT])))
    # Paired diagnostics: only signals actually completed by every variant.
    lookup={mult:{(x['symbol'],x['signal_time']):x for x in rows if x['mult']==mult and not x['censored']} for mult in MULTS}
    common=set.intersection(*(set(x) for x in lookup.values()))
    paired=[dict(mult=mult,metrics=metrics([lookup[mult][k] for k in sorted(common)])) for mult in MULTS]
    report=dict(scope='V24_WICK_STOP_MULTIPLIER_COMPARISON',verified_files=ok,invalid_files=len(expected)-ok,max_streak=longest,
        rules=dict(window_minutes=STREAK,min_bullish=MIN_BULLISH,min_rise=MIN_RISE,wick_multipliers=MULTS,minimum_risk=MIN_RISK,alpha=ALPHA),
        caveat='same 150 days as V23; independent symbol states per multiplier; no funding or liquidation; common-signal subset is diagnostic only',
        results=results,common_completed_signals=len(common),paired=paired)
    pd.DataFrame(rows).to_csv(out/'trades.csv',index=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
