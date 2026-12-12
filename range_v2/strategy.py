import argparse, io, json, time, zipfile
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import numpy as np
import pandas as pd
import requests

# Research / simulation only. Never submits orders.
BASE='https://fapi.binance.com'; ARCH='https://data.binance.vision/data/futures/um/daily/aggTrades'
GRID=np.array([.15,.20,.25,.30,.40,.50,.65]); H=120 # 5s bars, 10 min
FEE=.0005; SLIP=.0002; MAXSTOP=.008; MIN_ESS=25
W=np.array([.50,.20,.15,.10,.05]); SW=np.array([.50,.14,.10,.07,.04,.05,.05,.05])
COLS=['open','high','low','close','quote','buy']; S=requests.Session()

def api(path,**kw):
    r=S.get(BASE+path,params=kw,timeout=15)
    if r.status_code in (418,429): raise RuntimeError(f'RATE_LIMIT {r.status_code}, Retry-After={r.headers.get("Retry-After")}')
    r.raise_for_status(); return r.json()

def aggregate(t,p,q,m):
    t=np.asarray(t,dtype=np.int64); p=np.asarray(p,float); q=np.asarray(q,float)
    if not len(t): raise ValueError('empty trades')
    if np.median(t)>1e14: t=t//1000
    z=pd.DataFrame(dict(t=t//5000*5000,p=p,q=p*q,b=p*q*(~np.asarray(m,bool))))
    g=z.groupby('t'); b=g.p.agg(['first','max','min','last']).join(g[['q','b']].sum()); b.columns=COLS
    b=b.reindex(np.arange(b.index[0],b.index[-1]+5000,5000)); b.close=b.close.ffill()
    for c in COLS[:3]: b[c]=b[c].fillna(b.close)
    b[['quote','buy']]=b[['quote','buy']].fillna(0); b.index.name='time'; return b

def archive(symbol,day,cache):
    path=Path(cache)/f'{symbol}-{day}.csv.gz'; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return pd.read_csv(path,index_col='time')
    r=S.get(f'{ARCH}/{symbol}/{symbol}-aggTrades-{day}.zip',timeout=90); r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        with z.open(z.namelist()[0]) as f: x=pd.read_csv(f,header=None,usecols=[1,2,5,6],low_memory=False)
    x.columns=['p','q','t','m']; x=x[pd.to_numeric(x.t,errors='coerce').notna()]
    m=x.m.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if m.isna().any(): raise ValueError('unknown maker flag')
    b=aggregate(x.t.astype('int64'),x.p,x.q,m); b.to_csv(path,compression='gzip'); return b

def recent(symbol,start,end):
    out=[]; cursor=None
    for _ in range(80):
        args=dict(symbol=symbol,limit=1000)
        if cursor is None: args.update(startTime=int(start),endTime=int(end-1))
        else: args['fromId']=cursor
        r=api('/fapi/v1/aggTrades',**args)
        if not r: break
        out.extend(x for x in r if start<=int(x['T'])<end)
        if int(r[-1]['T'])>=end or len(r)<1000: break
        new=int(r[-1]['a'])+1
        if cursor is not None and new<=cursor: raise ValueError('pagination stalled')
        cursor=new; time.sleep(.15)
    else: raise ValueError('pagination limit; skip incomplete data')
    if not out: raise ValueError('empty recent trades')
    b=aggregate([x['T'] for x in out],[x['p'] for x in out],[x['q'] for x in out],[x['m'] for x in out])
    if b.index[0]>start+15000 or b.index[-1]<end-5000: raise ValueError('incomplete recent coverage')
    return b

def features(b):
    p=np.log(b.close); r=p.diff(); sigma=r.rolling(120,min_periods=60).std().clip(lower=1e-6)
    a=[]
    for n in (1,3,6):
        v=(p-p.shift(n))/(5*n); a.append((v-v.shift(n))/(5*n))
    q=b.quote.rolling(3).sum(); base=b.quote.shift(3).rolling(120,min_periods=60).mean()*3
    return pd.DataFrame(dict(a=(.2*a[0]+.5*a[1]+.3*a[2])/(sigma/25),v=(p-p.shift(3))/(3*sigma),v5=r/sigma,rv=np.log((q+1)/(base+1)).clip(-4,4),flow=(2*b.buy.rolling(3).sum()-q)/(q+1),eff=(p-p.shift(3))/(r.abs().rolling(3).sum()+1e-12),sigma=sigma))

def score(f,d):
    a,v,v5,rv,flow,eff,sigma=f
    return 50+50*np.dot(W,np.tanh([d*a,d*v,np.sign(d*v)*max(rv,0),d*flow/.5,d*eff/.7]))

def ranges(o):
    best=None
    for n in (10,15,20,25,30):
        if len(o)<n: continue
        h,l,c=o[-n:].T; U=np.quantile(h,.85); L=np.quantile(l,.15); w=U-L
        if not .008<=w/((U+L)/2)<=.03: continue
        if np.mean((c>=L)&(c<=U))<.75 or abs(np.polyfit(np.arange(n),c,1)[0])*(n-1)>.35*w or abs(c[-1]-c[-5])>.6*w: continue
        def touches(a): return np.sum(a & ~np.r_[False,a[:-1]])
        t=min(touches(h>=U-.10*w),touches(l<=L+.10*w))
        if t>=2 and (best is None or t+.01*n>best[0]): best=(t+.01*n,float(L),float(U),n)
    return best

def candidates(b,f,latest=False):
    mins=b.groupby(b.index//60000*60000).agg({'high':'max','low':'min','close':'last'}); mt=mins.index.to_numpy(); mv=mins.to_numpy(); cache={}; p=b.close.to_numpy(); ts=b.index.to_numpy(); q=b.quote.to_numpy()
    for i in ([len(b)-1] if latest else range(360,len(b)-H-1,3)):
        j=np.searchsorted(mt,ts[i]//60000*60000)
        if j<10: continue
        if j not in cache: cache[j]=ranges(mv[max(0,j-30):j])
        if cache[j] is None: continue
        _,L,U,n=cache[j]; w=U-L; a,v,v5,rv,flow,eff,sig=f[i]
        if not np.isfinite(f[i]).all() or q[max(0,i-2):i+1].sum()<1000: continue
        d=1 if L-.1*w<=p[i]<=L+.18*w else (-1 if U-.18*w<=p[i]<=U+.1*w else 0)
        if not d or d*a<=.10 or d*v5<=0 or d*v<-.85 or score(f[i],d)<52: continue
        loc=(p[i]-L)/w if d==1 else (U-p[i])/w
        x=np.array([d*a,d*v,rv,d*flow,d*eff,w/p[i],loc,sig])
        yield dict(i=i,t=int(ts[i]+5000),d=d,L=L,U=U,n=n,p=float(p[i]),x=x)

def levels(c,e,g):
    d=c['d']; w=c['U']-c['L']; boundary=c['L'] if d==1 else c['U']; D=max(g*w,d*(e-boundary)+.05*w)
    return D,e-d*D,(c['U']-.05*w if d==1 else c['L']+.05*w)

def simulate(a,f,c,g,dynamic=True,complete=True):
    j=c['i']+1; d=c['d']; w=c['U']-c['L'];
    if j>=len(a): return None
    end=min(j+H,len(a)); e=a[j,0]*(1+d*SLIP); D,stop,target=levels(c,e,g)
    if D/e>MAXSTOP or d*(target-e)<=1.1*D: return None
    tail=a[j:j+H,2 if d==1 else 1]; mae=max(0,np.max(d*(e-tail))/e)
    net=-FEE; rem=1.; partial=False; peak=e; adverse=0; breakout=0; hard=0; reason='timeout'
    def ret(px,qty):
        fill=px*(1-d*SLIP); return qty*(d*(fill-e)/e-FEE*fill/e)
    for k in range(j,end):
        o,h,l,p=a[k,:4]; bad=l if d==1 else h; good=h if d==1 else l
        if d*(bad-stop)<=0:
            net+=ret(min(o,stop) if d==1 else max(o,stop),rem); hard=int(not partial); rem=0; reason='trailing' if partial else 'hard_stop'; break
        s=score(f[k],d)
        if not partial and d*(good-target)>=0:
            if not dynamic: net+=ret(target,rem); rem=0; reason='target'; break
            if k+1>=end and not complete and end<j+H: return {'status':'PENDING_TARGET','entry':e,'current_stop':stop,'target':target,'remaining':rem,'realized_net':net}
            if k+1<end:
                fill=a[k+1,0]
                if d*(fill-stop)<=0 or s<60 or not np.isfinite(s):
                    net+=ret(fill,rem); rem=0; hard=int(d*(fill-stop)<=0); reason='gap_stop' if hard else 'weak_target'; break
                net+=ret(fill,.5); rem=.5; partial=True; peak=fill
                protect=e+d*(2*FEE+2*SLIP)*e
                if d*(fill-protect)>0: stop=max(stop,protect) if d==1 else min(stop,protect)
                continue
        if partial:
            boundary=c['U'] if d==1 else c['L']; breakout=max(breakout,int(d*(p-boundary)>.05*w))
            if d*(p-peak)>0: peak=p
            new=peak-d*.30*w; stop=max(stop,new) if d==1 else min(stop,new)
            if breakout and d*(p-boundary)<-.05*w and k+1<end:
                net+=ret(a[k+1,0],rem); rem=0; reason='failed_breakout'; break
        elif dynamic:
            adverse=adverse+1 if s<30 and d*(p-e)<0 else 0
            if adverse>=3 and k+1<end:
                net+=ret(a[k+1,0],rem); rem=0; reason='momentum_stop'; break
    if rem:
        if not complete and end<j+H: return {'status':'OPEN','entry':e,'current_stop':stop,'target':target,'remaining':rem,'realized_net':net}
        net+=ret(a[end-1,3],rem)
    if not complete: return {'status':'CLOSED','entry':e,'net':net,'reason':reason,'remaining':0}
    return [net,hard,int(net>0),breakout,int(mae>=D/e)],reason

def events(b,symbol):
    f=features(b).to_numpy(); a=b[COLS].to_numpy(); out=[]; last=-10**20
    for c in candidates(b,f):
        if c['t']<last+H*5000: continue
        y=np.full((len(GRID),6),np.nan)
        for i,g in enumerate(GRID):
            r=simulate(a,f,c,g); fixed=simulate(a,f,c,g,False)
            if r and fixed: y[i]=r[0]+[fixed[0][0]]
        out.append((c['t'],symbol,c,y)); last=c['t']
    return out

def fit(rows):
    X=np.array([r[2]['x'] for r in rows]); Y=np.array([r[3] for r in rows]); scale=np.maximum(np.percentile(X,75,axis=0)-np.percentile(X,25,axis=0),[.1,.1,.2,.1,.1,.002,.08,.00003]); return X,Y,scale

def choose(model,c):
    X,Y,scale=model; x=c['x']; dist=np.sqrt(np.sum(SW*((X-x)/scale)**2,axis=1)); idx=np.argsort(dist)[:150]; ds=dist[idx]; weights=np.exp(-.5*(ds/.85)**2)
    if not len(ds) or ds[0]>2 or weights.sum()<3: return None
    opts=[]; entry=c['p']*(1+c['d']*SLIP)
    for z,g in enumerate(GRID):
        v=Y[idx,z]; ok=np.isfinite(v[:,0]); v=v[ok]; w=weights[ok]
        if not len(w) or not w.sum(): continue
        ess=w.sum()**2/(w@w); D,stop,target=levels(c,entry,g)
        if ess<MIN_ESS or D/entry>MAXSTOP or c['d']*(target-entry)<=1.1*D: continue
        m=np.average(v,axis=0,weights=w); sd=np.sqrt(np.average((v[:,0]-m[0])**2,weights=w)); rank=m[0]-1.64*sd/np.sqrt(ess)
        if rank<.0002: continue
        opts.append(dict(grid=z,entry=entry,stop=stop,target=target,risk=D/entry,net=m[0],stop_prob=m[1],profit_prob=m[2],breakout_prob=m[3],adverse_touch_prob=m[4],fixed_net=m[5],ess=ess,rank=rank))
    return max(opts,key=lambda x:x['rank']) if opts else None

def backtest(rows,out,synthetic=False):
    rows.sort(key=lambda r:r[0]); out.mkdir(parents=True,exist_ok=True)
    if len(rows)<60: raise ValueError(f'样本不足 {len(rows)}，增加日期或合约')
    cutoff=rows[int(.7*len(rows))][0]; train=[r for r in rows if r[0]+(H+2)*5000<cutoff]; test=[r for r in rows if r[0]>=cutoff]
    if len(train)<MIN_ESS or not test: raise ValueError('时间切分后样本不足')
    model=fit(train); np.savez(out/'model.npz',X=model[0],Y=model[1],scale=model[2],synthetic=synthetic,cutoff=cutoff)
    records=[]
    for t,s,c,y in test:
        o=choose(model,c)
        if not o or not np.isfinite(y[o['grid'],0]): continue
        r=y[o['grid']]; records.append(dict(time_utc=datetime.fromtimestamp(t/1000,timezone.utc).isoformat(),symbol=s,side='LONG' if c['d']==1 else 'SHORT',**o,actual_net=r[0],actual_stop=r[1],actual_win=r[2],actual_breakout=r[3],actual_adverse_touch=r[4],actual_fixed_net=r[5]))
    df=pd.DataFrame(records); df.to_csv(out/'trades.csv',index=False)
    stats=dict(synthetic=synthetic,events=len(rows),train=len(train),test=len(test),selected=len(df),cutoff_utc=datetime.fromtimestamp(cutoff/1000,timezone.utc).isoformat())
    if len(df):
        r=df.actual_net.to_numpy(); eq=np.r_[0,np.cumsum(r)]
        stats.update(mean_net=float(r.mean()),win_rate=float((r>0).mean()),fixed_mean_net=float(df.actual_fixed_net.mean()),sum_trade_returns=float(r.sum()),max_additive_drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),mean_predicted_stop=float(df.stop_prob.mean()),actual_stop_rate=float(df.actual_stop.mean()),stop_brier=float(np.mean((df.stop_prob-df.actual_stop)**2)))
    (out/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf8'); print(json.dumps(stats,indent=2,ensure_ascii=False)); return stats

def scan(model,symbols):
    results=[]; errors=[]; checked=0
    for s in symbols:
        try:
            now=int(api('/fapi/v1/time')['serverTime']); end=now//5000*5000
            raw=api('/fapi/v1/klines',symbol=s,interval='1m',limit=35); mins=np.array([[float(r[2]),float(r[3]),float(r[4])] for r in raw if int(r[6])<end]); checked+=1
            if ranges(mins) is None: continue
            b=recent(s,end-35*60000,end); f=features(b).to_numpy()
            if int(api('/fapi/v1/time')['serverTime'])-end>15000: raise ValueError('stale data')
            for c in candidates(b,f,True):
                o=choose(model,c)
                if o: results.append(dict(symbol=s,side='LONG' if c['d']==1 else 'SHORT',time_utc=datetime.fromtimestamp(c['t']/1000,timezone.utc).isoformat(),range_low=c['L'],range_high=c['U'],minutes=c['n'],momentum=score(f[c['i']],c['d']),**o))
        except Exception as e:
            errors.append(f'{s}: {e}')
            if 'RATE_LIMIT' in str(e): break
        time.sleep(.25)
    results=[r for r in results if datetime.fromisoformat(r['time_utc']).timestamp()>=time.time()-30]
    print(json.dumps(dict(requested=len(symbols),checked=checked,errors=errors,signals=sorted(results,key=lambda x:x['rank'],reverse=True)),indent=2,ensure_ascii=False))

def universe(n):
    ex=api('/fapi/v1/exchangeInfo'); good={x['symbol'] for x in ex['symbols'] if x.get('quoteAsset')=='USDT' and x.get('contractType')=='PERPETUAL' and x.get('status')=='TRADING'}
    rows=sorted((x for x in api('/fapi/v1/ticker/24hr') if x['symbol'] in good and float(x['quoteVolume'])>=5e6),key=lambda x:float(x['quoteVolume']),reverse=True)
    return [x['symbol'] for x in rows[:n]]

def synthetic():
    rng=np.random.default_rng(42); rows=[]
    for day in range(3):
        n=17280; k=np.arange(n); p=100*(1+.009*np.sin(2*np.pi*k/76)+.0015*np.sin(2*np.pi*k/15)+rng.normal(0,.00045,n)); p*=1+np.cumsum(rng.normal(0,.00011,n));
        for start in range(1000,n-200,900):
            p[start:start+100]*=1+np.linspace(0,rng.choice([-.022,.022]),100)
            p[start+100:]*=1+rng.choice([-.012,.012])
        o=np.r_[p[0],p[:-1]]; h=np.maximum(o,p)*(1+rng.uniform(0,.0003,n)); l=np.minimum(o,p)*(1-rng.uniform(0,.0003,n)); q=rng.lognormal(8.5,.4,n); buy=q*np.clip(.5+.2*np.sign(p-o)+rng.normal(0,.07,n),0,1)
        b=pd.DataFrame(np.c_[o,h,l,p,q,buy],columns=COLS,index=1700000000000+day*86400000+k*5000); rows.extend(events(b,'SYNTH'))
    return rows

def paper(model,symbol):
    now=int(api('/fapi/v1/time')['serverTime']); end=now//5000*5000
    b=recent(symbol,end-35*60000,end); f=features(b).to_numpy()
    if int(api('/fapi/v1/time')['serverTime'])-end>15000: raise ValueError('stale data; no paper entry')
    c=next(candidates(b,f,True),None)
    o=choose(model,c) if c else None
    if not o: print('NO_SIGNAL'); return
    print(json.dumps(dict(status='PAPER_SIGNAL',symbol=symbol,side='LONG' if c['d']==1 else 'SHORT',**o),default=float),flush=True)
    initial_end=end; cursor=end
    while cursor<initial_end+H*5000:
        time.sleep(5)
        try:
            current=int(api('/fapi/v1/time')['serverTime'])//5000*5000
            if current<=cursor: continue
            more=recent(symbol,max(cursor-15000,initial_end-15000),current)
            new=more[more.index>=cursor]
            if len(new)==0 or new.index[0]!=cursor: raise ValueError('paper feed gap')
            b=pd.concat([b,new]); cursor=int(new.index[-1]+5000)
            state=simulate(b[COLS].to_numpy(),features(b).to_numpy(),c,GRID[o['grid']],complete=False)
            if state is None: print('PAPER_ENTRY_REJECTED',flush=True); return
            print(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(),symbol=symbol,**state),default=float),flush=True)
            if state['status']=='CLOSED': return
        except Exception as e:
            print('PAPER_ABORT: '+str(e),flush=True); return

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('demo'); d.add_argument('--out',default='demo_out')
    b=sub.add_parser('backtest'); b.add_argument('--symbols',nargs='+',required=True); b.add_argument('--start',required=True); b.add_argument('--end',required=True); b.add_argument('--cache',default='cache'); b.add_argument('--out',default='out')
    s=sub.add_parser('scan'); s.add_argument('--model',default='out/model.npz'); s.add_argument('--symbols',nargs='+'); s.add_argument('--top',type=int,default=30)
    w=sub.add_parser('paper'); w.add_argument('--model',default='out/model.npz'); w.add_argument('--symbol',required=True)
    a=p.parse_args()
    if a.cmd=='demo': backtest(synthetic(),Path(a.out),True); return
    if a.cmd in ('scan','paper'):
        m=np.load(a.model,allow_pickle=False)
        if bool(m['synthetic']): raise ValueError('禁止使用模拟模型扫描真实行情')
        if 'weight' in m.files: raise ValueError('V2研究模型未获实盘验证，不允许接入V1扫描器')
        model=(m['X'],m['Y'],m['scale'])
        if a.cmd=='paper': paper(model,a.symbol.upper())
        else: scan(model,a.symbols or universe(a.top))
        return
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); rows=[]; missing=[]; day=date.fromisoformat(a.start); end=date.fromisoformat(a.end)
    if end<day: raise ValueError('end precedes start')
    while day<=end:
        for symbol in a.symbols:
            try:
                rr=events(archive(symbol.upper(),day,a.cache),symbol.upper()); rows.extend(rr); print(day,symbol,len(rr),flush=True)
            except Exception as e: missing.append([str(day),symbol,str(e)]); print('missing',missing[-1],flush=True)
        day+=timedelta(days=1)
    (out/'missing.json').write_text(json.dumps(missing,ensure_ascii=False,indent=2),encoding='utf8'); backtest(rows,out)
if __name__=='__main__': main()
