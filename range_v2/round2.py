"""Parallel round-2 historical research; no live orders."""
import argparse, gzip, json
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import research as r
import strategy as s

GROUPS = [
    "DOGEUSDT XRPUSDT SOLUSDT ADAUSDT LINKUSDT",
    "BTCUSDT ETHUSDT BNBUSDT AVAXUSDT DOTUSDT",
    "LTCUSDT BCHUSDT TRXUSDT XLMUSDT ETCUSDT",
    "NEARUSDT ATOMUSDT AAVEUSDT UNIUSDT FILUSDT",
    "APTUSDT SUIUSDT ARBUSDT OPUSDT INJUSDT",
    "HBARUSDT FETUSDT ALGOUSDT CRVUSDT SANDUSDT",
]
START=date(2026,11,11)
END=date(2026,12,10)

def shard(group,out):
    out.mkdir(parents=True,exist_ok=True)
    archives=out/'archives'
    banks={w:[] for w in r.WEIGHTS}
    coverage=[]
    day=START
    while day<=END:
        for symbol in GROUPS[group].split():
            path=archives/f'{symbol}-aggTrades-{day}.zip'
            try:
                b,sha,verified=r.get_data(symbol,day,archives,False)
                if not verified: raise ValueError('official checksum unavailable')
                batch={}
                for w in banks:
                    r.weights(w)
                    batch[w]=s.events(b,symbol)
                for w in banks: banks[w].extend(batch[w])
                record=dict(symbol=symbol,day=str(day),status='OK',sha256=sha)
            except Exception as e:
                record=dict(symbol=symbol,day=str(day),status='MISSING_OR_INVALID',error=str(e))
            finally:
                path.unlink(missing_ok=True)
                path.with_suffix('.sha256').unlink(missing_ok=True)
            coverage.append(record)
            pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
            print(record,flush=True)
        day+=timedelta(days=1)
    def pack(row):
        t,symbol,c,y=row
        return [int(t),symbol,{**c,'x':c['x'].tolist()},y.tolist()]
    with gzip.open(out/'events.json.gz','wt',encoding='utf8') as f:
        json.dump({str(w):[pack(row) for row in rows] for w,rows in banks.items()},f)
    print('SHARD_COMPLETE',group,{w:len(rows) for w,rows in banks.items()},flush=True)

def merge(root,out):
    out.mkdir(parents=True,exist_ok=True)
    banks={w:[] for w in r.WEIGHTS}
    all_coverage=[]
    for group in range(len(GROUPS)):
        p=root/f'range-shard-{group}'
        all_coverage.append(pd.read_csv(p/'coverage.csv'))
        with gzip.open(p/'events.json.gz','rt',encoding='utf8') as f: data=json.load(f)
        for w in banks:
            for t,symbol,c,y in data[str(w)]:
                c['x']=np.asarray(c['x'],float)
                banks[w].append((t,symbol,c,np.asarray(y,float)))
    cov=pd.concat(all_coverage,ignore_index=True)
    cov.to_csv(out/'coverage.csv',index=False)
    expected={(symbol,str(START+timedelta(days=i))) for g in GROUPS for symbol in g.split() for i in range((END-START).days+1)}
    actual=set(zip(cov.symbol,cov.day))
    if expected!=actual or len(cov)!=len(expected) or not (cov.status=='OK').all():
        raise SystemExit('Incomplete/invalid data; see coverage.csv. No model selected.')
    banks={w:rows for w,rows in banks.items() if rows}
    if not banks: raise SystemExit('No events')
    r.evaluate(banks,out,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('shard');a.add_argument('--group',type=int,choices=range(len(GROUPS)),required=True);a.add_argument('--out',type=Path,required=True)
    b=sub.add_parser('merge');b.add_argument('--root',type=Path,required=True);b.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='shard':shard(args.group,args.out)
    else:merge(args.root,args.out)
