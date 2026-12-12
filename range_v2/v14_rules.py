"""V14 research: V13 hedge with a causal symmetric range stability filter."""
from v12_rules import *
from v12_rules import s,r,v
import math

def edge(a,f,i,L,U,d):
    if i<12 or not np.isfinite(f[i-9:i+1]).all() or f[i,6]<=0: return False
    w=U-L; rail=L if d==1 else U; p=float(a[i,3])
    if not -.1<=d*(p-rail)/w<=.2: return False
    touch=float(a[i-5:i+1,2].min() if d==1 else a[i-5:i+1,1].max())
    if d*(touch-rail)>.1*w or a[i-2:i+1,4].sum()<1000: return False
    prev=d*np.log(a[i-3,3]/a[i-9,3])/(6*f[i,6])
    if prev>=-.1 or d*f[i,0]<=.05 or d*f[i,2]<=0: return False
    score,_=momentum(f,i,d)
    return bool(score>=v.ENTRY_THRESHOLD and confirm_structure(a,i,L,U,d))

def simulate_pair(a,f,ts,i,L,U,d):
    w=U-L; j=i+1
    if j+3*H+1>=len(a): return None
    first=float(a[j,0]*(1+d*s.SLIP))
    rail=L if d==1 else U
    if not -.1<=d*(first-rail)/w<=.3: return None
    q=i-(int(ts[i])%60000//5000+1)%12
    pivot=float(a[i-11:i+1,2].min() if d==1 else a[i-11:i+1,1].max())
    stop=reversal_stop(a,ts,q,first,pivot,w,d)
    if stop is None: return None
    legs={d:first}; closed={}; second_time=None; unlock_time=None; winner=None; unlock_raw=None
    phase='single'; deadline=j+H; pending=None; outs={1:0,-1:0}
    trail=False; mins=[]; inside=0; locked_spread=None; unlock_stop=None
    initial_stop=stop
    def close(side,raw,k,at_open=True):
        fill=float(raw*(1-side*s.SLIP)); e=legs[side]
        closed[side]=dict(entry=e,exit=fill,net=float((side*(fill-e)-s.FEE*(e+fill))/first),exit_time=int(ts[k]+(0 if at_open else 5000)))
    def finish(k,reason,raw,at_open=True):
        for side in legs:
            if side not in closed: close(side,raw,k,at_open)
        return dict(t=int(ts[j]),exit_time=max(x['exit_time'] for x in closed.values()),d=d,
                    first_entry=first,initial_stop=initial_stop,second_time=second_time,
                    second_entry=legs.get(-d),unlock_time=unlock_time,unlock_side=winner,
                    unlock_raw=unlock_raw,unlock_stop=unlock_stop,locked_spread=locked_spread,
                    net=float(sum(x['net'] for x in closed.values())),reason=reason,
                    paired=second_time is not None,unlocked=unlock_time is not None,
                    legs={str(k):v for k,v in closed.items()})
    for k in range(j,j+3*H+1):
        o,h,l,p=map(float,a[k,:4])
        if phase=='single':
            if d*(o-stop)<=0: return finish(k,'single_gap_stop',o)
            if pending=='pair':
                second=float(o*(1-d*s.SLIP))
                other=U if d==1 else L
                if -.1<=-d*(second-other)/w<=.3 and d*(second-first)>0:
                    legs[-d]=second; second_time=int(ts[k]); phase='locked'
                    locked_spread=float(d*(second-first)/first); deadline=k+H; outs={1:0,-1:0}; pending=None
                else: pending=None
            if phase=='single':
                if d*((l if d==1 else h)-stop)<=0: return finish(k,'single_stop',stop,False)
                if k>=deadline: return finish(k,'single_timeout',o)
                if edge(a,f,k,L,U,-d): pending='pair'
                continue
        if phase=='locked':
            if pending in (1,-1):
                side=pending
                # Keep the breakout side only if its recent structure supports a bounded stop.
                pivot2=float(a[k-24:k,2].min() if side==1 else a[k-24:k,1].max())
                proposal=reversal_stop(a,ts,k-1,o,pivot2,w,side)
                if proposal is None: return finish(k,'unlock_risk_close_both',o)
                close(-side,o,k); winner=side; unlock_time=int(ts[k]); unlock_raw=o; unlock_stop=proposal
                stop=proposal; phase='unlocked'; deadline=k+H; pending=None; inside=0; mins=[]
            else:
                if k>=deadline: return finish(k,'locked_timeout',o)
                if ts[k]%60000==55000 and k-11>=j and ts[k]-ts[k-11]==55000 and ts[k-11]>=second_time:
                    for side in (1,-1):
                        rail2=U if side==1 else L
                        outs[side]=outs[side]+1 if side*(p-rail2)>.05*w else 0
                        if outs[side]>=2: pending=side
                continue
        if phase=='unlocked':
            side=winner
            if side*(o-stop)<=0: return finish(k,'unlock_gap_trail' if trail else 'unlock_gap_stop',o)
            if pending: return finish(k,pending,o)
            if side*((l if side==1 else h)-stop)<=0: return finish(k,'unlock_trail' if trail else 'unlock_stop',stop,False)
            if k>=deadline: return finish(k,'unlock_timeout',o)
            if ts[k]%60000!=55000 or k-11<j or ts[k]-ts[k-11]!=55000 or ts[k-11]<unlock_time: continue
            mins.append((float(a[k-11:k+1,1].max()),float(a[k-11:k+1,2].min())))
            rail2=U if side==1 else L
            inside=inside+1 if side*(p-rail2)<-.05*w else 0
            if inside>=2: pending='unlock_failed_breakout'; continue
            if len(mins)>=3:
                extreme=min(x[1] for x in mins[-3:]) if side==1 else max(x[0] for x in mins[-3:])
                proposed=extreme-side*max(.05*w,.0002*o)
                # Trail only beyond unlock price plus estimated costs, not the old entry.
                be=unlock_raw*(1+side*(s.FEE+s.SLIP)*2)
                if side*(proposed-be)>0 and side*(proposed-stop)>0:
                    if side*(p-proposed)<=0: pending='unlock_trail_cross'
                    else: stop=proposed; trail=True
    return finish(j+3*H,'campaign_timeout',float(a[j+3*H,0]))

def range_stability(o,L,U):
    # Completed 1-minute candles only. Symmetric in up/down; no direction score.
    w=U-L
    if len(o)<30 or not np.isfinite(o).all() or w<=0: return None
    h,l,p=o.T; half=len(o)//2
    drift=max(abs(np.quantile(h[:half],.85)-np.quantile(h[half:],.85)),
              abs(np.quantile(l[:half],.15)-np.quantile(l[half:],.15)))/w
    inside=float(np.mean((p>=L)&(p<=U)))
    # Require closes near alternate edges, not just intrabar wicks.
    last_side=0; last_idx=None; durations=[]; endings=[]
    for k,price in enumerate(p):
        side=1 if price>=U-.15*w else (-1 if price<=L+.15*w else 0)
        if side==0: continue
        if last_side and side!=last_side:
            durations.append(k-last_idx); endings.append(k)
        last_side=side; last_idx=k
    if not durations: return None
    if inside<.85 or drift>.15 or len(durations)<2 or np.median(durations)>15 or len(p)-1-endings[-1]>15: return None
    return dict(range_inside=inside,rail_drift=float(drift),traversals=len(durations),
                median_traverse_minutes=float(np.median(durations)),last_traverse_age=int(len(p)-1-endings[-1]))

def events(b,history,symbol):
    f=s.features(b).to_numpy(); a=b[s.COLS].to_numpy(); ts=b.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    m=m[b.groupby(b.index//60000*60000).size()==12]
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    records=[]; counts=Counter(); cache={}; stable_cache={}; until=-1
    for i in range(720,len(b)-3*H-2):
        if ts[i]<until: continue
        minute=int(ts[i]//60000*60000); j=int(np.searchsorted(mt,minute))
        if j<4320: continue
        if j not in cache: cache[j]=ranges(mv[j-60:j])
        band=cache[j]
        if band is None: continue
        _,L,U,n=band
        for d in (1,-1):
            if not edge(a,f,i,L,U,d): continue
            counts['edge_signals']+=1
            if j not in stable_cache:
                stable_cache[j]=range_stability(mv[j-n:j],L,U) if np.all(np.diff(mt[j-n:j])==60000) else None
            stability=stable_cache[j]
            if stability is None: counts['unstable_range_reject']+=1; continue
            counts['stable_edge_signals']+=1
            x=simulate_pair(a,f,ts,i,L,U,d)
            if x is None: counts['initial_entry_reject']+=1; continue
            x.update(symbol=symbol,L=L,U=U,n=n,**stability)
            records.append(x); counts['campaigns']+=1; until=x['exit_time']; break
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
    print('V14_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)


def stats(rows):
    if not rows: return dict(campaigns=0)
    z=np.array([x['net'] for x in rows]); win=z[z>0]; loss=z[z<0]
    paired=[x for x in rows if x['paired']]; unlocked=[x for x in rows if x['unlocked']]
    return dict(campaigns=len(rows),paired=len(paired),unlocked=len(unlocked),unpaired=len(rows)-len(paired),
                win_rate=float(np.mean(z>0)),mean_net=float(z.mean()),sum_net=float(z.sum()),
                avg_win=float(win.mean()) if len(win) else None,avg_loss=float(-loss.mean()) if len(loss) else None,
                payoff=float(win.mean()/-loss.mean()) if len(win) and len(loss) else None,
                profit_factor=float(win.sum()/-loss.sum()) if len(loss) else None,
                paired_mean_net=float(np.mean([x['net'] for x in paired])) if paired else None,
                unpaired_mean_net=float(np.mean([x['net'] for x in rows if not x['paired']])) if len(paired)<len(rows) else None,
                mean_locked_spread=float(np.mean([x['locked_spread'] for x in paired])) if paired else None,
                exit_reasons=dict(Counter(x['reason'] for x in rows)))

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts=Counter()
    for g in range(len(GROUPS)):
        p=root/f'v14-shard-{g}'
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
    report=dict(scope='V14_RESEARCH_ONLY_STABLE_RANGE_PAIR',expected_files=len(expected),verified_files=ok,invalid_files=len(expected)-ok,counts=dict(counts),
                normalization='first leg notional; equal base quantity; independent symbols, not account return',
                results={name:stats(z) for name,z in [('all_90d',rows),('sep_oct',[x for x in rows if x['t']<CUT1]),('oct_nov',[x for x in rows if CUT1<=x['t']<CUT2]),('nov_dec',[x for x in rows if x['t']>=CUT2])]})
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
