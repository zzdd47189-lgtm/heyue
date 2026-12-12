"""Offline/public-data research. No keys, order submission or private API."""
import argparse, hashlib, json, re, zipfile, io
from pathlib import Path
from datetime import date, timedelta
import numpy as np
import pandas as pd
import strategy as s

WEIGHTS=(.3,.4,.5,.6,.7)
SYMBOLS='DOGEUSDT XRPUSDT SOLUSDT ADAUSDT LINKUSDT'

def load_zip(path, day):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.lower().endswith('.csv')]
        if len(names)!=1: raise ValueError('expected one CSV')
        with z.open(names[0]) as f: x=pd.read_csv(f,header=None,usecols=[0,1,2,5,6],low_memory=False)
    x.columns=['id','p','q','t','m']; x=x[pd.to_numeric(x.t,errors='coerce').notna()].copy()
    x=x.astype({'id':'int64','t':'int64','p':'float64','q':'float64'})
    if x.empty: raise ValueError('empty archive')
    if x.t.median()>1e14: x.t//=1000
    if x.id.duplicated().any(): raise ValueError('duplicate aggregate trade IDs')
    x=x.sort_values(['t','id']); flags=x.m.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if flags.isna().any() or (x.p<=0).any() or (x.q<=0).any(): raise ValueError('invalid trades')
    start=int(pd.Timestamp(day,tz='UTC').timestamp()*1000)
    if x.t.min()<start or x.t.max()>=start+86400000: raise ValueError('unexpected archive date')
    if x.t.min()>start+60000 or x.t.max()<start+86400000-60000: raise ValueError('day coverage incomplete')
    if x.t.diff().max()>60000: raise ValueError('trade gap over 60 seconds: excluded')
    if np.any(np.diff(np.sort(x.id.to_numpy()))!=1): raise ValueError('aggregate ID gap: excluded')
    return s.aggregate(x.t,x.p,x.q,flags)

def get_data(symbol,day,root,offline):
    root.mkdir(parents=True,exist_ok=True); fname=f'{symbol}-aggTrades-{day}.zip'; path=root/fname
    url=f'{s.ARCH}/{symbol}/{fname}'
    if not path.exists():
        if offline: raise FileNotFoundError(fname)
        r=s.S.get(url,timeout=(10,180),stream=True); r.raise_for_status()
        tmp=path.with_suffix('.tmp')
        try:
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
            check=s.S.get(url+'.CHECKSUM',timeout=20); check.raise_for_status()
            expected=check.text.split()[0].lower()
            if not re.fullmatch('[0-9a-f]{64}',expected) or digest(tmp)!=expected: raise ValueError('archive checksum mismatch')
            tmp.replace(path); path.with_suffix('.sha256').write_text(expected)
        finally:
            tmp.unlink(missing_ok=True)
    actual=digest(path); checksum=path.with_suffix('.sha256')
    if checksum.exists() and checksum.read_text().strip()!=actual: raise ValueError('cached checksum mismatch')
    return load_zip(path,str(day)),actual,checksum.exists()

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def weights(w):
    s.W=np.r_[w,np.array([.20,.15,.10,.05])*(1-w)/.5]
    s.SW=np.r_[w,np.array([.14,.10,.07,.04,.05,.05,.05])*(1-w)/.5]

def portfolio(rows,model):
    records=[]; until=-1; opportunities=0
    groups={}
    for t,sym,c,y in rows: groups.setdefault(t,[]).append((sym,c,y))
    for t,group in sorted(groups.items()):
        if t<until: continue
        choices=[]
        for sym,c,y in group:
            o=s.choose(model,c)
            if o: choices.append((o['rank'],sym,c,y,o))
        if not choices: continue
        _,sym,c,y,o=max(choices,key=lambda x:(x[0],x[1])); opportunities+=1
        r=y[o['grid']]
        if not np.isfinite(r[0]):
            continue
        until=t+(s.H+1)*5000
        records.append(dict(time_utc=pd.Timestamp(t,unit='ms',tz='UTC').isoformat(),symbol=sym,side='LONG' if c['d']==1 else 'SHORT',**o,actual_net=r[0],actual_stop=r[1],actual_win=r[2],actual_breakout=r[3],actual_adverse_touch=r[4],actual_fixed_net=r[5]))
    df=pd.DataFrame(records); stats={'signals':opportunities,'trades':len(df),'entry_rejected':opportunities-len(df)}
    if len(df):
        r=df.actual_net.to_numpy(); eq=np.r_[0,np.cumsum(r)]; days=df.time_utc.str[:10]; daily=df.groupby(days).actual_net.sum()
        stats.update(mean_net=float(r.mean()),sum_net=float(r.sum()),win_rate=float((r>0).mean()),fixed_mean_net=float(df.actual_fixed_net.mean()),max_additive_drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),stop_brier=float(np.mean((df.stop_prob-df.actual_stop)**2)),actual_stop_rate=float(df.actual_stop.mean()),predicted_stop_rate=float(df.stop_prob.mean()),active_days=len(daily),positive_active_days=int((daily>0).sum()))
    return df,stats

def evaluate(banks,out,synthetic=False,grid=WEIGHTS):
    out.mkdir(parents=True,exist_ok=True)
    first=min(r[0] for rows in banks.values() for r in rows); last=max(r[0] for rows in banks.values() for r in rows)
    cut1=int(first+(last-first)*.6); cut2=int(first+(last-first)*.8); purge=(s.H+2)*5000
    results=[]; sets={}
    for w,rows in banks.items():
        weights(w); tr=[r for r in rows if r[0]+purge<cut1]; va=[r for r in rows if cut1<=r[0] and r[0]+purge<cut2]; te=[r for r in rows if r[0]>=cut2]
        if len(tr)<60 or len(va)<20 or len(te)<20:
            results.append(dict(weight=w,train_events=len(tr),validation_events=len(va),test_events=len(te),eligible=False,reason='insufficient events')); continue
        df,st=portfolio(va,s.fit(tr)); eligible=st['trades']>=15 and st.get('sum_net',0)>0
        results.append(dict(weight=w,train_events=len(tr),validation_events=len(va),test_events=len(te),eligible=eligible,**st)); sets[w]=(tr,va,te)
    pd.DataFrame(results).to_csv(out/'validation.csv',index=False)
    summary=dict(synthetic=synthetic,split_utc=[pd.Timestamp(c,unit='ms',tz='UTC').isoformat() for c in [cut1,cut2]],validation=results)
    valid=[r for r in results if r['eligible']]
    if not valid: summary['status']='NO_VALIDATED_MODEL'
    else:
        winner=max(valid,key=lambda r:(r['sum_net'],-r['max_additive_drawdown'],-abs(r['weight']-.5)))
        w=winner['weight']; weights(w); tr,va,te=sets[w]; model=s.fit(tr+va); df,st=portfolio(te,model); df.to_csv(out/'holdout_trades.csv',index=False)
        summary.update(selected_weight=w,holdout=st,status='RESEARCH_ONLY')
        np.savez(out/'research_model.npz',X=model[0],Y=model[1],scale=model[2],weight=w,synthetic=synthetic,cutoff=cut2)
    (out/'report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)); print(json.dumps(summary,indent=2,ensure_ascii=False))
    return summary

def main():
    p=argparse.ArgumentParser(); p.add_argument('--symbols',nargs='+',default=SYMBOLS.split()); p.add_argument('--start');p.add_argument('--end');p.add_argument('--archives',default='archives');p.add_argument('--out',default='research_out');p.add_argument('--offline',action='store_true');p.add_argument('--demo',action='store_true');p.add_argument('--weights',nargs='+',type=float,default=list(WEIGHTS));p.add_argument('--allow-missing',action='store_true'); a=p.parse_args()
    if any(w not in WEIGHTS for w in a.weights): p.error('weights must be 0.3 0.4 0.5 0.6 or 0.7')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True); banks={w:[] for w in a.weights}; coverage=[]
    if a.demo:
        for w in banks: weights(w); banks[w]=s.synthetic()
    else:
        if not a.start or not a.end: p.error('start/end required')
        day=date.fromisoformat(a.start); end=date.fromisoformat(a.end)
        if end<day: p.error('end before start')
        for sym in a.symbols:
            if not re.fullmatch('[A-Z0-9]+USDT',sym):p.error('invalid symbol')
        while day<=end:
            for sym in dict.fromkeys(a.symbols):
                try:
                    b,sha,verified=get_data(sym,day,Path(a.archives),a.offline)
                    for w in banks: weights(w); banks[w].extend(s.events(b,sym))
                    coverage.append(dict(symbol=sym,day=str(day),status='OK',sha256=sha,official_checksum_verified=verified));print(sym,day,'OK',flush=True)
                except Exception as e: coverage.append(dict(symbol=sym,day=str(day),status='MISSING_OR_INVALID',error=str(e))); print(sym,day,str(e),flush=True)
                pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
            day+=timedelta(days=1)
        if not a.allow_missing and any(r['status']!='OK' for r in coverage): raise SystemExit('Data coverage incomplete; see coverage.csv. No model trained.')
    banks={w:rows for w,rows in banks.items() if rows}
    if not banks: raise SystemExit('No events; no model trained.')
    evaluate(banks,out,a.demo)
if __name__=='__main__':main()
