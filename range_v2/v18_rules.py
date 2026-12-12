"""V18 paper research: favorable candle 25% protective line, otherwise identical to V17."""
from v15_rules import *
from v15_rules import s,r,v

def momentum_break(a,f,ts,k,L,U,d):
    if k<131 or ts[k]%60000!=55000 or ts[k]-ts[k-131]!=131*5000: return False
    rail=U if d==1 else L; w=U-L
    p=float(a[k,3]); prev=float(a[k-12,3])
    if d*(p-rail)<=.03*w or d*(p-prev)<=0: return False
    if not np.isfinite(f[k-2:k+1]).all(): return False
    score,forward=momentum(f,k,d)
    volume=float(a[k-11:k+1,4].sum())
    baseline=float(np.median(a[k-131:k-11,4].reshape(10,12).sum(axis=1)))
    return bool(forward and score>=55 and baseline>0 and volume>=baseline)

def confirmed_pivot(a,ts,k,d):
    # Last confirmed local reversal, based only on completed 1-minute candles.
    # A swing needs one complete candle on each side; no future bars after k.
    if k<35 or ts[k]%60000!=55000: return None
    count=min(30,(k+1)//12)
    start=k-count*12+1
    if ts[k]-ts[start]!=(count*12-1)*5000: return None
    bars=a[start:k+1,:4].reshape(count,12,4)
    lows=bars[:,:,2].min(axis=1); highs=bars[:,:,1].max(axis=1)
    z=lows if d==1 else -highs
    for j in range(count-2,0,-1):
        if z[j]<=z[j-1] and z[j]<z[j+1]:
            return float(d*z[j])
    return None

class Campaign:
    def __init__(self,raw,t,L,U,n,stability):
        self.raw=raw; self.t=t; self.L=L; self.U=U; self.n=n; self.stability=stability
        self.legs={d:raw*(1+d*s.SLIP) for d in (1,-1)}
        self.closed={}; self.winner=None; self.unlock_time=None; self.unlock_raw=None
        self.initial_stop=None; self.stop=None; self.pending=None; self.trailing=False
        self.last_price=raw; self.last_time=t

    def close(self,side,price,t):
        fill=float(price*(1-side*s.SLIP)); e=self.legs[side]
        self.closed[side]=dict(entry=e,exit=fill,net=float((side*(fill-e)-s.FEE*(e+fill))/self.raw),exit_time=int(t))

    def finish(self,price,t,reason,censored=False):
        for side in self.legs:
            if side not in self.closed: self.close(side,price,t)
        net=float(sum(x['net'] for x in self.closed.values()))
        return dict(t=self.t,exit_time=max(x['exit_time'] for x in self.closed.values()),d=self.winner or 0,
                    first_entry=self.raw,second_time=self.t,paired=True,unlocked=self.winner is not None,
                    unlock_side=self.winner,unlock_time=self.unlock_time,unlock_raw=self.unlock_raw,
                    initial_stop=self.initial_stop,final_stop=self.stop,locked_spread=float((self.legs[-1]-self.legs[1])/self.raw),
                    net=None if censored else net,marked_net=net,censored=censored,reason=reason,
                    retained_leg_net=(self.closed[self.winner]['net'] if self.winner is not None and not censored else None),
                    post_unlock_gross=(float(self.winner*(self.closed[self.winner]['exit']-self.unlock_raw)/self.unlock_raw) if self.winner is not None and not censored else None),
                    L=self.L,U=self.U,n=self.n,**self.stability,legs={str(k):x for k,x in self.closed.items()})

    def step(self,a,f,ts,k):
        o,h,l,p=map(float,a[k,:4]); t=int(ts[k]); L,U=self.L,self.U; w=U-L
        self.last_price=p; self.last_time=t+5000
        if self.winner is None:
            if self.pending in (1,-1):
                side=self.pending; self.pending=None; rail=U if side==1 else L
                if side*(o-rail)>.03*w and k>=24:
                    pivot=confirmed_pivot(a,ts,k-1,side)
                    proposal=reversal_stop(a,ts,k-1,o,pivot,w,side) if pivot is not None else None
                    if proposal is not None:
                        self.close(-side,o,t); self.winner=side; self.unlock_time=t; self.unlock_raw=o
                        self.stop=self.initial_stop=proposal
            if self.winner is None:
                if k>=11 and ts[k-11]>=self.t and t%60000==55000:
                    for side in (1,-1):
                        if momentum_break(a,f,ts,k,L,U,side): self.pending=side; break
                return None
        side=self.winner
        if side*(o-self.stop)<=0:
            return self.finish(o,t,'gap_midpoint_trail' if self.trailing else 'gap_initial_stop')
        if self.pending=='midpoint_cross': return self.finish(o,t,'midpoint_cross')
        if side*((l if side==1 else h)-self.stop)<=0:
            return self.finish(self.stop,t+5000,'midpoint_trail' if self.trailing else 'initial_stop')
        # Preserve V15's post-unlock deadline; only the locked phase has no deadline.
        if t>=self.unlock_time+H*5000: return self.finish(o,t,'unlocked_timeout')
        if k>=11 and t%60000==55000 and t-ts[k-11]==55000 and ts[k-11]>=self.unlock_time:
            high=float(a[k-11:k+1,1].max()); low=float(a[k-11:k+1,2].min())
            midpoint=low+.25*(high-low) if side==1 else high-.25*(high-low)
            # Update only on a favorable candle body and close-to-close progress.
            if side*(p-a[k-11,0])>0 and k>=12 and side*(p-a[k-12,3])>0 and side*(midpoint-self.stop)>0:
                if side*(p-midpoint)<=0: self.pending='midpoint_cross'
                else: self.stop=midpoint; self.trailing=True
        return None

def process_day(b,tail,history,state,symbol):
    # Retain past 5-second candles for features and minute calculations across midnight.
    z=pd.concat([tail,b]) if len(tail) else b
    f=s.features(z).to_numpy(); a=z[s.COLS].to_numpy(); ts=z.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    m=m[b.groupby(b.index//60000*60000).size()==12]
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    rows=[]; counts=Counter(); pending_entry=None
    # pending entry is carried independently of the live hedge state.
    campaign,pending_entry=state
    for k in range(len(tail),len(z)):
        t=int(ts[k]); o=float(a[k,0])
        if k and t-int(ts[k-1])!=5000:
            if campaign is not None:
                x=campaign.finish(campaign.last_price,campaign.last_time,'data_gap_censored',True)
                x['symbol']=symbol; rows.append(x); campaign=None; counts['data_gap_censored']+=1
            pending_entry=None
        if pending_entry is not None and campaign is None:
            L,U,n,st=pending_entry; pending_entry=None
            if abs(o-(L+U)/2)<=.10*(U-L):
                campaign=Campaign(o,t,L,U,n,st); counts['campaigns']+=1
            else: counts['entry_reject']+=1
        if campaign is not None:
            x=campaign.step(a,f,ts,k)
            if x is not None:
                x['symbol']=symbol; rows.append(x); campaign=None
            continue
        if t%60000!=55000: continue
        minute=t//60000*60000; j=int(np.searchsorted(mt,minute))
        if j<4320 or j<60 or mt[j-1]!=minute-60000: continue
        band=ranges(mv[j-60:j])
        if band is None: continue
        _,L,U,n=band
        if abs(float(a[k,3])-(L+U)/2)>.10*(U-L): continue
        counts['center_signals']+=1
        st=range_stability(mv[j-n:j],L,U) if np.all(np.diff(mt[j-n:j])==60000) else None
        if st is None: counts['unstable_range_reject']+=1; continue
        pending_entry=(L,U,n,st)
    return rows,counts,m,z.iloc[-720:].copy(),(campaign,pending_entry)

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    records=[]; cov=[]; counts=Counter()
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
                    x['symbol']=sym; records.append(x); counts['data_gap_censored']+=1
                state=(None,None); history=pd.DataFrame(); tail=pd.DataFrame()
            else:
                # A strategy exception must fail the job, not silently discard an archive.
                rows,st,m,tail,state=process_day(b,tail,history,state,sym)
                records.extend(rows); counts.update(st); history=pd.concat([history,m]).iloc[-6*1440:]
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha,events=len(rows))
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
        if state[0] is not None:
            x=state[0].finish(state[0].last_price,state[0].last_time,'sample_end_censored',True)
            x['symbol']=sym; records.append(x); counts['sample_end_censored']+=1
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(counts))
    print('V18_SHARD_COMPLETE',group,len(records),dict(counts),flush=True)

def v18_stats(rows):
    done=[x for x in rows if not x['censored']]
    st=center_stats(done)
    st.update(total_started=len(rows),censored=len(rows)-len(done),censor_reasons=dict(Counter(x['reason'] for x in rows if x['censored'])),
              all_marked_mean_net=float(np.mean([x['marked_net'] for x in rows])) if rows else None,
              crossed_utc_day=sum(x['exit_time']//86400000!=x['t']//86400000 for x in rows),
              max_lock_hours=max(((x['unlock_time'] or x['exit_time'])-x['t'])/3600000 for x in rows) if rows else None,
              median_lock_minutes=float(np.median([((x['unlock_time'] or x['exit_time'])-x['t'])/60000 for x in rows])) if rows else None)
    unlocked=[x for x in done if x['unlocked']]
    for key in ('retained_leg_net','post_unlock_gross'):
        values=np.array([x[key] for x in unlocked],dtype=float)
        wins=values[values>0]; losses=values[values<0]
        st[key+'_stats']=dict(trades=len(values),mean=float(values.mean()) if len(values) else None,
            win_rate=float(np.mean(values>0)) if len(values) else None,
            avg_win=float(wins.mean()) if len(wins) else None,avg_loss=float(-losses.mean()) if len(losses) else None,
            payoff=float(wins.mean()/-losses.mean()) if len(wins) and len(losses) else None)
    return st

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]; counts=Counter()
    for g in range(len(GROUPS)):
        p=root/f'v18-shard-{g}'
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
    report=dict(scope='V18_RESEARCH_ONLY_CONFIRMED_PIVOT_FAVORABLE_QUARTILE',expected_files=len(expected),verified_files=ok,invalid_files=len(expected)-ok,counts=dict(counts),
                normalization='one leg mid-price notional; equal base quantity; independent symbols, not account return',
                results={name:v18_stats(z) for name,z in [('all_90d',rows),('sep_oct',[x for x in rows if x['t']<CUT1]),('oct_nov',[x for x in rows if CUT1<=x['t']<CUT2]),('nov_dec',[x for x in rows if x['t']>=CUT2])]})
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
