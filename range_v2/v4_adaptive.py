"""V4: user-defined adaptive midpoint exit and completed 1m candle trailing.
Research only. No private endpoints, executable models, or live orders.
Compare against prior fixed opposite-rail exit on identical candidate entries.
"""
import argparse
from pathlib import Path
import numpy as np
import v3_phase2 as v
import strategy as s

HORIZON=30  # administrative cap for historical comparisons, not a price target
STRONG_ON=60
STRONG_OFF=50

def momentum(f,k,d):
    a,speed,v5,rv,flow,eff,sigma=f[k]
    if not np.isfinite(f[max(0,k-2):k+1]).all(): return 0.,False
    pers=2*np.mean(d*f[max(0,k-2):k+1,0]>0)-1
    turn=d*(speed-f[max(0,k-3),1])
    vals=np.tanh([d*a,pers,turn,d*speed,np.sign(d*speed)*max(rv,0),d*flow/.5,d*eff/.7])
    score=float(50+50*np.dot([.25,.15,.10,.20,.10,.10,.10],vals))
    return score,d*speed>0

def next_stop(old,mid,d):
    return max(old,mid) if d==1 else min(old,mid)

def adaptive(a,f,ts,c,g,horizon=HORIZON):
    j=c['i']+1; end=j+horizon*12; d=c['d']
    if end>len(a): return None
    entry=a[j,0]*(1+d*s.SLIP)
    D,stop,target=s.levels(c,entry,g)
    # Keep the original maximum initial risk and outer-rail geometry screen.
    if D/entry>s.MAXSTOP or d*(target-entry)<=1.1*D: return None
    center=(c['L']+c['U'])/2
    # Exit reference that approximately covers both fees and exit slippage.
    breakeven=entry*(1+d*s.FEE)/(1-d*s.FEE)/(1-d*s.SLIP)
    score,forward=momentum(f,j-1,d)
    strong=score>=STRONG_ON and forward
    trailing=False; pending=False; hard=0; breakout=False
    def finish(px,initial_stop=False):
        fill=px*(1-d*s.SLIP)
        net=d*(fill-entry)/entry-s.FEE*(1+fill/entry)
        return [float(net),int(initial_stop),int(net>0),int(breakout)]
    for k in range(j,end):
        o,h,l,p=a[k,:4]
        # Stop is set before this bar. Gap fills use the open; stop priority
        # for ambiguous intrabar price paths.
        if d*(o-stop)<=0: return finish(o,not trailing)
        if pending: return finish(o)
        adverse=l if d==1 else h; favorable=h if d==1 else l
        if d*(adverse-stop)<=0: return finish(stop,not trailing)
        # Only prior completed-bar momentum controls the standing midpoint exit.
        if not strong and not trailing and d*(favorable-center)>=0:
            return finish(o if d*(o-center)>=0 else center)
        boundary=c['U'] if d==1 else c['L']
        breakout=breakout or d*(p-boundary)>0
        # Momentum calculated at bar close, valid only for the next bar.
        score,forward=momentum(f,k,d)
        strong=forward and score>=(STRONG_OFF if strong else STRONG_ON)
        # 5s candle open timestamps; require an entire completed 1m candle
        # after the actual entry, never use the partial entry minute.
        if ts[k]%60000==55000 and k-11>=j and ts[k]-ts[k-11]==55000:
            mid=(float(np.max(a[k-11:k+1,1]))+float(np.min(a[k-11:k+1,2])))/2
            if strong and d*(mid-breakeven)>0:
                proposed=next_stop(stop,mid,d)
                if d*(p-proposed)<=0:
                    pending=True  # midpoint already crossed at close; next open
                else:
                    stop=proposed
                    trailing=True
        # If momentum becomes weak after the midpoint and no profitable
        # trailing stop is armed yet, exit on next open, not retroactively.
        if not strong and not trailing and d*(p-center)>=0:
            pending=True
    return finish(a[end-1,3])

def labels(b,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy(); ts=b.index.to_numpy()
    rows=[]
    for c in v.candidates(b,f):
        y=np.full((1,len(v.GRID),2,4),np.nan)
        for z,g in enumerate(v.GRID):
            for m,fn in enumerate((lambda:adaptive(a,f,ts,c,g),lambda:v.sim(a,f,c,g,HORIZON,'fixed'))):
                result=fn()
                if result is not None: y[0,z,m]=result
        rows.append([c['t'],symbol,{**c,'x':c['x'].tolist()},y.tolist()])
    return rows

def configure():
    v.HORIZONS=(HORIZON,)
    v.PURGE=(HORIZON*12+2)*5000
    v.labels=labels
    # v.merge identifies mode 0 as dynamic (here V4 adaptive); mode 1 is old fixed.
    # No model file is emitted. Existing temporal splits remain exploratory.

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(6),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); configure()
    if args.cmd=='shard': v.shard(args.group,args.out)
    else: v.merge(args.root,args.out)

if __name__=='__main__': main()
