"""V21 high-volatility altcoin ranges; rapid unlock; observe one or two complete minutes before adaptive trailing."""
from v18_rules import *
from v18_rules import s,r,v,Campaign as BaseCampaign
from itertools import product

# Exclude major assets; select volatility using only prior completed candles.
SYMS=[x for x in SYMS if x not in ('BTC','ETH','BNB')]
GROUPS=[SYMS[i:i+2] for i in range(0,len(SYMS),2)]
MIN_DAY_RANGE=.06
MIN_BAND_WIDTH=.012
CONFIGS=[dict(id=i,seconds=5,score=55,distance=.01,buffer=1.,alpha=.75,adaptive=True,observe=n)
         for i,n in enumerate((1,2))]
BASELINE=0
OLD_START=START
START=date(2026,7,14)
OLD_CUT=int(pd.Timestamp(OLD_START,tz='UTC').timestamp()*1000)

def dynamic_alpha(f,k,d):
    # Normalized causal extrapolation of next 15 seconds, not a calibrated probability.
    # features: acceleration, 15s velocity, 5s velocity, log relative volume, flow, efficiency, volatility.
    a,v15,v5,rv,flow,eff,sigma=map(float,f[k])
    if not np.isfinite([a,v15,v5,rv,flow,eff,sigma]).all() or sigma<=0:
        return .75,0.
    drift=3*np.clip(d*v15,-3.,3.)+2*np.clip(d*a,-1.,1.)
    z=drift/np.sqrt(3.)+.5*d*np.clip(flow,-1.,1.)+.25*d*np.clip(eff,-1.,1.)
    z+=.25*np.tanh(d*v15)*np.tanh(rv)
    alpha=float(np.clip(.65-.30*np.tanh(z/3.),.35,.95))
    projected=float(sigma*drift)
    return alpha,projected

def gate(a,f,ts,k,L,U,d,cfg):
    n=cfg['seconds']//5
    if k<119+n or ts[k]%(n*5000)!=n*5000-5000 or ts[k]-ts[k-119-n]!=(119+n)*5000: return False
    p=float(a[k,3]); prev=float(a[k-n,3]); rail=U if d==1 else L
    if d*(p-rail)<=cfg['distance']*(U-L) or d*(p-prev)<=0: return False
    if not np.isfinite(f[k-2:k+1]).all(): return False
    score,forward=momentum(f,k,d)
    vol=float(a[k-n+1:k+1,4].sum())
    baseline=float(np.median(a[k-119-n:k-n+1,4].reshape(10,12).sum(axis=1)))*n/12
    return bool(forward and score>=cfg['score'] and baseline>0 and vol>=baseline)

def scaled_stop(a,ts,k,entry,pivot,width,d,multiplier):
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
    stop=float(pivot-d*buffer*multiplier)
    risk=d*(entry-stop)/entry
    # Never clip a stop inside the reversal structure; reject excessive risk.
    if not 0<risk<=s.MAXSTOP: return None
    return stop

def volatility_filter(mv,mt,j,L,U):
    if j<1440 or mt[j-1]-mt[j-1440]!=1439*60000: return None
    if not np.all(np.diff(mt[j-1440:j])==60000): return None
    h=float(mv[j-1440:j,0].max()); l=float(mv[j-1440:j,1].min())
    day_range=(h-l)/((h+l)/2)
    band_width=(U-L)/((U+L)/2)
    if day_range<MIN_DAY_RANGE or band_width<MIN_BAND_WIDTH: return None
    return dict(day_range=day_range,band_width=band_width)

class SearchCampaign(BaseCampaign):
    def __init__(self,raw,t,L,U,n,stability,cfg):
        super().__init__(raw,t,L,U,n,stability)
        self.cfg=cfg; self.alphas=[]; self.unlock_projection=None; self.observed=0; self.unlock_rejects=0
    def finish(self,price,t,reason,censored=False):
        x=super().finish(price,t,reason,censored)
        x.update(alpha_updates=len(self.alphas),mean_alpha=float(np.mean(self.alphas)) if self.alphas else None,unlock_projection=self.unlock_projection,observed_minutes=self.observed,unlock_rejects=self.unlock_rejects)
        return x
    def step(self,a,f,ts,k):
        cfg=self.cfg
        o,h,l,p=map(float,a[k,:4]); t=int(ts[k]); L,U=self.L,self.U; w=U-L
        self.last_price=p; self.last_time=t+5000
        if self.winner is None:
            if self.pending in (1,-1):
                side=self.pending; self.pending=None; rail=U if side==1 else L
                if side*(o-rail)>cfg['distance']*w and k>=24:
                    end=k-1-(t%60000)//5000
                    pivot=confirmed_pivot(a,ts,end,side)
                    proposal=scaled_stop(a,ts,end,o,pivot,w,side,cfg['buffer']) if pivot is not None else None
                    if proposal is not None:
                        self.close(-side,o,t); self.winner=side; self.unlock_time=t; self.unlock_raw=o
                        self.stop=self.initial_stop=proposal
                        self.unlock_projection=dynamic_alpha(f,k-1,side)[1]
                    else: self.unlock_rejects+=1
            if self.winner is None:
                n=cfg['seconds']//5
                if k>=n-1 and ts[k-n+1]>=self.t and t%(cfg['seconds']*1000)==cfg['seconds']*1000-5000:
                    for side in (1,-1):
                        if gate(a,f,ts,k,L,U,side,cfg): self.pending=side; break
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
            self.observed+=1
            if self.observed<cfg['observe']: return None
            high=float(a[k-11:k+1,1].max()); low=float(a[k-11:k+1,2].min())
            alpha=dynamic_alpha(f,k,side)[0] if cfg['adaptive'] else cfg['alpha']
            midpoint=low+alpha*(high-low) if side==1 else high-alpha*(high-low)
            # Update only on a favorable candle body and close-to-close progress.
            if side*(p-a[k-11,0])>0 and k>=12 and side*(p-a[k-12,3])>0 and side*(midpoint-self.stop)>0:
                self.alphas.append(alpha)
                if side*(p-midpoint)<=0: self.pending='midpoint_cross'
                else: self.stop=midpoint; self.trailing=True
        return None

def prepare(b,tail,history):
    z=pd.concat([tail,b]) if len(tail) else b
    a=z[s.COLS].to_numpy(); f=s.features(z).to_numpy(); ts=z.index.to_numpy()
    m=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last','quote':'sum','buy':'sum'})
    m=m[b.groupby(b.index//60000*60000).size()==12]
    allm=pd.concat([history,m]); mt=allm.index.to_numpy(); mv=allm[['high','low','close']].to_numpy()
    candidates={}
    for k in np.flatnonzero(ts%60000==55000):
        if k<len(tail): continue
        minute=int(ts[k]//60000*60000); j=int(np.searchsorted(mt,minute))
        if j<4320 or mt[j-1]!=minute-60000: continue
        band=ranges(mv[j-60:j])
        if band is None: continue
        _,L,U,n=band
        if abs(float(a[k,3])-(L+U)/2)>.10*(U-L): continue
        st=range_stability(mv[j-n:j],L,U) if np.all(np.diff(mt[j-n:j])==60000) else None
        if st is not None:
            vol=volatility_filter(mv,mt,j,L,U)
            if vol is not None: candidates[int(k)]=(L,U,n,dict(st,**vol))
    gaps=np.flatnonzero(np.diff(ts)!=5000)+1
    cuts=[len(tail)]+[int(k) for k in gaps if k>len(tail)]+[len(ts)]
    return a,f,ts,m,z.iloc[-720:].copy(),candidates,np.array(list(candidates),dtype=int),cuts,set(map(int,gaps))

def process_config(prep,state,symbol,cfg):
    a,f,ts,m,tail,candidates,inds,cuts,gaps=prep
    campaign,pending=state; rows=[]
    grid=np.flatnonzero(ts%(cfg['seconds']*1000)==cfg['seconds']*1000-5000)
    def add(x):
        x.update(symbol=symbol,config=cfg['id']); rows.append(x)
    for start,end in zip(cuts[:-1],cuts[1:]):
        if start in gaps:
            if campaign is not None: add(campaign.finish(campaign.last_price,campaign.last_time,'data_gap_censored',True))
            campaign=None; pending=None
        k=start
        while k<end:
            if campaign is None and pending is None:
                pos=np.searchsorted(inds,k)
                if pos>=len(inds) or inds[pos]>=end: break
                k=int(inds[pos]); pending=candidates[k]; k+=1; continue
            if pending is not None and campaign is None:
                L,U,n,st=pending; pending=None
                o=float(a[k,0])
                if abs(o-(L+U)/2)<=.10*(U-L):
                    campaign=SearchCampaign(o,int(ts[k]),L,U,n,st,cfg)
                else: continue
            if campaign.winner is None and campaign.pending is None:
                pos=np.searchsorted(grid,k)
                if pos>=len(grid) or grid[pos]>=end: break
                k=int(grid[pos])
            x=campaign.step(a,f,ts,k)
            if x is not None: add(x); campaign=None
            k+=1
        if campaign is not None and end>start:
            campaign.last_price=float(a[end-1,3]); campaign.last_time=int(ts[end-1])+5000
    return rows,(campaign,pending)

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True); archives=out/'archives'
    records=[]; cov=[]
    for base in GROUPS[group]:
        sym=base+'USDT'; history=pd.DataFrame(); tail=pd.DataFrame()
        states=[(None,None) for _ in CONFIGS]; day=START
        while day<=END:
            if day==OLD_START:
                # Do not carry trades or warmup across the distinct evaluation windows.
                for cfg,state in zip(CONFIGS,states):
                    if state[0] is not None:
                        x=state[0].finish(state[0].last_price,state[0].last_time,'period_end_censored',True)
                        x.update(symbol=sym,config=cfg['id']); records.append(x)
                states=[(None,None) for _ in CONFIGS]; history=pd.DataFrame(); tail=pd.DataFrame()
            path=archives/f'{sym}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(sym,day,archives,False)
                if not verified: raise ValueError('checksum missing')
            except Exception as e:
                rec=dict(symbol=sym,day=str(day),status='INVALID',error=str(e))
                for cfg,state in zip(CONFIGS,states):
                    if state[0] is not None:
                        x=state[0].finish(state[0].last_price,state[0].last_time,'data_gap_censored',True)
                        x.update(symbol=sym,config=cfg['id']); records.append(x)
                states=[(None,None) for _ in CONFIGS]; history=pd.DataFrame(); tail=pd.DataFrame()
            else:
                prep=prepare(b,tail,history)
                for cfg in CONFIGS:
                    i=cfg['id']; rows,states[i]=process_config(prep,states[i],sym,cfg)
                    records.extend(rows)
                history=pd.concat([history,prep[3]]).iloc[-6*1440:]; tail=prep[4]
                rec=dict(symbol=sym,day=str(day),status='OK',sha256=sha)
            finally:
                path.unlink(missing_ok=True); path.with_suffix('.sha256').unlink(missing_ok=True)
            cov.append(rec); print(rec,flush=True)
            pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
        for cfg,state in zip(CONFIGS,states):
            if state[0] is not None:
                x=state[0].finish(state[0].last_price,state[0].last_time,'sample_end_censored',True)
                x.update(symbol=sym,config=cfg['id']); records.append(x)
    with gzip.open(out/'events.json.gz','wt') as f: json.dump(records,f,allow_nan=False)
    (out/'counts.json').write_text(json.dumps(dict(configs=len(CONFIGS),rows=len(records))))
    print('V21_SHARD_COMPLETE',group,len(records),flush=True)

def metrics(rows):
    done=[x for x in rows if not x['censored'] and x['unlocked']]
    a=np.array([x['post_unlock_gross'] for x in done],dtype=float)
    b=np.array([x['net'] for x in done],dtype=float)
    w=a[a>0]; l=a[a<0]
    return dict(started=len(rows),completed=len(done),censored=len(rows)-len(done),
        post_unlock_mean=float(a.mean()) if len(a) else None,
        post_unlock_win_rate=float(np.mean(a>0)) if len(a) else None,
        post_unlock_payoff=float(w.mean()/-l.mean()) if len(w) and len(l) else None,
        whole_net_mean=float(b.mean()) if len(b) else None,
        whole_net_win_rate=float(np.mean(b>0)) if len(b) else None,
        all_marked_mean=float(np.mean([x['marked_net'] for x in rows])) if rows else None)

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True); rows=[]; cov=[]
    for g in range(len(GROUPS)):
        p=root/f'v21-shard-{g}'
        cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
        with gzip.open(p/'events.json.gz','rt') as f: rows+=json.load(f)
    cov=pd.concat(cov,ignore_index=True); cov.to_csv(out/'coverage.csv',index=False)
    expected={(sym+'USDT',str(START+timedelta(days=i))) for sym in SYMS for i in range((END-START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected: raise ValueError('missing shard records')
    ok=int((cov.status=='OK').sum())
    if ok<.8*len(expected): raise ValueError('less than 80% archive coverage')
    results=[]
    for cfg in CONFIGS:
        subset=[x for x in rows if x['config']==cfg['id']]
        earlier=[x for x in subset if x['t']<OLD_CUT]
        original=[x for x in subset if x['t']>=OLD_CUT]
        def stats_with_alpha(z):
            st=metrics(z)
            al=[x['mean_alpha'] for x in z if x['mean_alpha'] is not None and not x['censored']]
            st['mean_campaign_alpha']=float(np.mean(al)) if al else None
            done=[x for x in z if not x['censored']]
            st['initial_stop_before_trailing']=sum(x['reason'] in ('initial_stop','gap_initial_stop') and x['alpha_updates']==0 for x in done)
            st['unlock_risk_or_pivot_rejects']=sum(x['unlock_rejects'] for x in z)
            st['median_day_range']=float(np.median([x['day_range'] for x in z])) if z else None
            st['median_band_width']=float(np.median([x['band_width'] for x in z])) if z else None
            st['exit_reasons']=dict(Counter(x['reason'] for x in done))
            return st
        results.append(dict(config=cfg,earlier_60d=stats_with_alpha(earlier),original_90d=stats_with_alpha(original)))
    report=dict(scope='V21_HIGH_VOL_ALTCOIN_OBSERVATION',configs=len(CONFIGS),verified_files=ok,invalid_files=len(expected)-ok,
        objective='compare 1 vs 2 complete post-unlock minute candles before adaptive trailing; no retuning',
        caveat='earlier dates not used in V19; not proof of future performance; funding and liquidation excluded; normalized per leg not account returns',
        filters=dict(exclude=['BTC','ETH','BNB'],minimum_prior_24h_range=MIN_DAY_RANGE,minimum_band_width=MIN_BAND_WIDTH,initial_stop_cap=s.MAXSTOP),
        periods=dict(earlier='2026-07-14 to 2026-09-11',original='2026-09-12 to 2026-12-10'),
        results=results)
    (out/'all_configs.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    with gzip.open(out/'campaigns.json.gz','wt') as f: json.dump(rows,f,allow_nan=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard'); a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('merge'); a.add_argument('--root',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard': shard(args.group,args.out)
    else: merge(args.root,args.out)
