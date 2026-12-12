"""Exploratory recovery of round 2 using only fully covered symbols.
No real orders, no deployment, no imputation of missing days.
"""
import argparse, gzip, json
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import round2 as base
import research as r

def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    all_cov=[]
    for group in range(len(base.GROUPS)):
        p=root/f'range-shard-{group}'
        all_cov.append(pd.read_csv(p/'coverage.csv',dtype={'day':str}))
    cov=pd.concat(all_cov,ignore_index=True)
    expected={(sym,str(base.START+timedelta(days=i))) for group in base.GROUPS for sym in group.split() for i in range((base.END-base.START).days+1)}
    if len(cov)!=len(expected) or set(zip(cov.symbol,cov.day))!=expected:
        raise ValueError('Coverage manifest does not match original run')
    keep=set(cov.groupby('symbol').status.apply(lambda x:(x=='OK').all()).loc[lambda x:x].index)
    excluded=sorted(set(cov.symbol)-keep)
    cov['included_complete_cohort']=cov.symbol.isin(keep)
    cov.to_csv(out/'coverage.csv',index=False)
    info=dict(source_run=48950154449,scope='exploratory_complete_coverage_cohort',included_symbols=sorted(keep),excluded_symbols=excluded,planned_symbol_days=len(cov),valid_symbol_days=int((cov.status=='OK').sum()),used_symbol_days=int(cov.included_complete_cohort.sum()),warning='Cohort chosen using full-period coverage; fresh unseen dates required for independent confirmation.')
    (out/'recovery_scope.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2),flush=True)
    if len(keep)<20: raise ValueError('Too few completely covered symbols')
    banks={w:[] for w in r.WEIGHTS}
    for group in range(len(base.GROUPS)):
        p=root/f'range-shard-{group}'
        with gzip.open(p/'events.json.gz','rt',encoding='utf8') as f: data=json.load(f)
        for w in banks:
            for t,symbol,c,y in data[str(w)]:
                if symbol not in keep: continue
                c['x']=np.asarray(c['x'],float)
                banks[w].append((t,symbol,c,np.asarray(y,float)))
    print('Complete cohort events:',{w:len(rows) for w,rows in banks.items()},flush=True)
    try:
        r.evaluate({w:rows for w,rows in banks.items() if rows},out,False)
    finally:
        # The exploratory run must not publish an executable model.
        (out/'research_model.npz').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    main(a.root,a.out)
