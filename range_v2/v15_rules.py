"""V15 paper research: center hedge, momentum-confirmed breakout unlock, 50% candle midpoint trail."""
from v14_rules import *
from v14_rules import s,r,v

def momentum_break(a,f,ts,k,L,U,d):
    # Two completed outside closes; current candle must extend the move with volume.
    if k<131 or ts[k]%60000!=55000 or ts[k]-ts[k-131]!=131*5000: return False
    rail=U if d==1 else L; w=U-L
    p=float(a[k,3]); prev=float(a[k-12,3])
    if min(d*(p-rail),d*(prev-rail))<=.05*w or d*(p-prev)<=0: return False
    if not np.isfinite(f[k-2:k+1]).all(): return False
    score,forward=momentum(f,k,d)
    volume=float(a[k-11:k+1,4].sum())
    baseline=float(np.median(a[k-131:k-11,4].reshape(10,12).sum(axis=1)))
    return bool(forward and score>=60 and baseline>0 and volume>=1.2*baseline)

def simulate_center(a,f,ts,i,L,U):
    j=i+1; w=U-L; mid=(L+U)/2
    if j+2*H>=len(a): return None
    raw=float(a[j,0])
    if abs(raw-mid)>.10*w: return None
    legs={d:raw*(1+d*s.SLIP) for d in (1,-1)}
    closed={}; winner=None; unlock_time=None; unlock_raw=None; initial_stop=None
    stop=None; pending=None; trailing=False; deadline=j+H
    def close(side,price,k,at_open=True):
        fill=float(price*(1-side*s.SLIP)); e=legs[side]
        closed[side]=dict(entry=e,exit=fill,net=float((side*(fill-e)-s.FEE*(e+fill))/raw),exit_time=int(ts[k]+(0 if at_open else 5000)))
    def finish(k,reason,price,at_open=True):
        for side in legs:
            if side not in closed: close(side,price,k,at_open)
        return dict(t=int(ts[j]),exit_time=max(x['exit_time'] for x in closed.values()),d=winner or 0,
                    first_entry=raw,second_time=int(ts[j]),paired=True,unlocked=winner is not None,
                    unlock_side=winner,unlock_time=unlock_time,unlock_raw=unlock_raw,
                    initial_stop=initial_stop,final_stop=stop,locked_spread=float((legs[-1]-legs[1])/raw),
                    net=float(sum(x['net'] for x in closed.values())),reason=reason,
                    legs={str(k):v for k,v in closed.items()})
    for k in range(j,j+2*H+1):
        o,h,l,p=map(float,a[k,:4])
        if winner is None:
            if k>=deadline: return finish(k,'locked_timeout',o)
            if pending in (1,-1):
                side=pending; pending=None; rail=U if side==1 else L
                if side*(o-rail)>.05*w:
                    pivot=float(a[k-24:k,2].min() if side==1 else a[k-24:k,1].max())
                    proposal=reversal_stop(a,ts,k-1,o,pivot,w,side)
                    if proposal is not None:
                        close(-side,o,k); winner=side; unlock_time=int(ts[k]); unlock_raw=o
                        stop=initial_stop=proposal; deadline=k+H
            if winner is None:
                if k-23>=j and ts[k]%60000==55000:
                    for side in (1,-1):
                        if momentum_break(a,f,ts,k,L,U,side): pending=side; break
                continue
        side=winner
        if side*(o-stop)<=0: return finish(k,'gap_midpoint_trail' if trailing else 'gap_initial_stop',o)
        if pending=='midpoint_cross': return finish(k,'midpoint_cross',o)
        if side*((l if side==1 else h)-stop)<=0:
            return finish(k,'midpoint_trail' if trailing else 'initial_stop',stop,False)
        if k>=deadline: return finish(k,'unlocked_timeout',o)
        if k-11>=j and ts[k]%60000==55000 and ts[k]-ts[k-11]==55000 and ts[k-11]>=unlock_time:
            midpoint=float((a[k-11:k+1,1].max()+a[k-11:k+1,2].min())/2)
            if side*(midpoint-stop)>0:
                # Stop update after candle closes, never retrospectively applied.
                if side*(p-midpoint)<=0: pending='midpoint_cross'
                else: stop=midpoint; trailing=True
    return finish(j+2*H,'campaign_timeout',float(a[j+2*H,0]))

def events(b,history,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy(); ts=b.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    m=m[b.groupby(b.index//60000*60000).size()==12]
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    records=[]; counts=Counter(); until=-1
    for i in range(720,len(b)-2*H-2):
        if ts[i]<until or ts[i]%60000!=55000: continue
        minute=int(ts[i]//60000*60000); j=int(np.searchsorted(mt,minute))
        if j<4320: continue
        band=ranges(mv[j-60:j])
        if band is None: continue
        _,L,U,n=band
        if abs(float(a[i,3])-(L+U)/2)>.10*(U-L): continue
        counts['center_signals']+=1
        stability=range_stability(mv[j-n:j],L,U) if np.all(np.diff(mt[j-n:j])==60000) else None
        if stability is None: counts['unstable_range_reject']+=1; continue
        x=simulate_center(a,f,ts,i,L,U)
        if x is None: counts['entry_reject']+=1; continue
        x.update(symbol=symbol,L=L,U=U,n=n,**stability)
        records.append(x); counts['campaigns']+=1; until=x['exit_time']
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
    print('V15_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)


def center_stats(rows):
    st=stats(rows)
    if rows:
        u=[x['net'] for x in rows if x['unlocked']]; l=[x['net'] for x in rows if not x['unlocked']]
        st['unlocked_mean_net']=float(np.mean(u)) if u else None
        st['locked_only_mean_net']=float(np.mean(l)) if l else None
    return st

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts=Counter()
    for g in range(len(GROUPS)):
        p=root/f'v15-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
        counts.update(json.loads((p/'counts.json').read_text()))
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.8*len(expected): raise ValueError('less than 80% archive coverage')
    rows.sort(key=lambda x:(x['t'],x['symbol']))
    pd.DataFrame(rows).to_csv(out/'campaigns.csv',index=False)
    report=dict(scope='V15_RESEARCH_ONLY_CENTER_HEDGE_MOMENTUM_MIDPOINT',expected_files=len(expected),verified_files=ok,invalid_files=len(expected)-ok,counts=dict(counts),
                normalization='one leg mid-price notional; equal base quantity; independent symbols, not account return',
                results={name:center_stats(z) for name,z in [('all_90d',rows),('sep_oct',[x for x in rows if x['t']<CUT1]),('oct_nov',[x for x in rows if CUT1<=x['t']<CUT2]),('nov_dec',[x for x in rows if x['t']>=CUT2])]})
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
