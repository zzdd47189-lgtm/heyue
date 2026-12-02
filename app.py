import os,time,threading
from email.utils import parsedate_to_datetime
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import requests
from fastapi import FastAPI
app=FastAPI()
BASE=os.getenv("BINANCE_BASE","https://fapi.binance.com")
http_lock=threading.Lock()
scan_lock=threading.Lock()
cache={}
blocked_until=0
last_request=0
block_reason=""
last_scan=None
last_scan_at=0
def get(path,**params):
    global blocked_until,last_request,block_reason
    key=(path,tuple(sorted(params.items())))
    ttl=3600 if path.endswith("exchangeInfo") else 60 if path.endswith("24hr") else 20 if path.endswith("klines") else 5
    with http_lock:
        now=time.time()
        if now<blocked_until:
            raise RuntimeError(f"Binance cooldown until {datetime.fromtimestamp(blocked_until,timezone.utc).isoformat()}: {block_reason}")
        if key in cache and now-cache[key][0]<ttl: return cache[key][1]
        time.sleep(max(0,.35-(now-last_request)))
        try:
            r=requests.get(BASE+path,params=params,timeout=8)
        finally:
            last_request=time.time()
        if r.status_code in (418,429):
            delay=86400 if r.status_code==418 else 120
            header=r.headers.get("Retry-After")
            if header:
                try: delay=max(1,float(header))
                except ValueError:
                    try: delay=max(1,parsedate_to_datetime(header).timestamp()-time.time())
                    except Exception: pass
            try:
                import re
                m=re.search(r"banned until (\d{13})",r.text)
                if m: delay=max(delay,int(m.group(1))/1000-time.time())
            except Exception: pass
            blocked_until=time.time()+delay
            block_reason=f"HTTP {r.status_code}: {r.text[:300]}"
            raise RuntimeError(block_reason)
        r.raise_for_status()
        data=r.json()
        if len(cache)>3000: cache.clear()
        cache[key]=(time.time(),data)
        return data
def candles(s,interval):
    return [[float(x[i]) for i in (1,2,3,4,7,10)]+[int(x[6])] for x in get("/fapi/v1/klines",symbol=s,interval=interval,limit=120) if int(x[6])<time.time()*1000]
def ema(a,n):
    v=a[0]
    for x in a[1:]: v+=2/(n+1)*(x-v)
    return v
def macd(d):
    a=[x[3] for x in d]
    m=[ema(a[:i],12)-ema(a[:i],26) for i in range(26,len(a)+1)]
    return m[-1]-ema(m,9)
def scan(t):
    s=t["symbol"]
    try:
        h,a,b,c=[candles(s,i) for i in ("4h","1h","15m","5m")]
        if min(map(len,(h,a,b,c)))<60 or time.time()*1000-c[-1][6]>600000: return None
        for d in (h,a):
            cl=[x[3] for x in d]
            if cl[-1]<ema(cl,20) or ema(cl,20)<ema(cl[:-4],20): return None
        if not macd(c)>max(0,macd(c[:-1])): return None
        lows=[i for i in range(len(b)-50,len(b)-4) if b[i][2]==min(x[2] for x in b[i-2:i+3])]
        for j in reversed(lows):
            for i in reversed(lows):
                if not 5<=j-i<=35: continue
                l=min(b[i][2],b[j][2]); neck=max(x[1] for x in b[i+1:j]); height=neck-l
                if abs(b[i][2]-b[j][2])>l*.012 or not .012<height/l<.09: continue
                breaks=[k for k in range(j+1,len(b)) if b[k][3]>neck and b[k-1][3]<=neck and b[k][4]>1.5*sum(x[4] for x in b[k-10:k])/10]
                if not breaks: continue
                k=breaks[-1]; after=[x for x in c if x[6]>b[k][6]]
                if not 3<=len(after)<=36 or any(x[3]<neck*.997 for x in after): continue
                if min(x[2] for x in after[:-1])>neck*1.003: continue
                if not c[-1][3]>c[-2][1] or c[-1][4]<=sum(x[4] for x in c[-6:-1])/5: continue
                if sum(x[5] for x in c[-3:])<=.53*sum(x[4] for x in c[-3:]): continue
                p=float(get("/fapi/v1/ticker/price",symbol=s)["price"])
                if not neck<p<neck+height*.35: continue
                stop=min(x[2] for x in after)*.998; target=neck+height
                if stop>=p or (target-p-p*.002)/(p-stop+p*.002)<2: continue
                funding=float(get("/fapi/v1/premiumIndex",symbol=s)["lastFundingRate"])
                if funding>.0005: continue
                return dict(symbol=s,entry=p,take_profit=target,stop_loss=stop,reward_risk=round((target-p-p*.002)/(p-stop+p*.002),2),data_time=datetime.now(timezone.utc).isoformat(),candle_close_time=datetime.fromtimestamp(c[-1][6]/1000,timezone.utc).isoformat())
    except Exception as e: return {"error":s,"detail":str(e)}
@app.get("/")
def home(): return {"service":"double bottom scanner","scan":"/scan","health":"/health"}
@app.get("/health")
def health():
    try: return {"upstream":get("/fapi/v1/time")}
    except Exception as e: return {"error":str(e)}
@app.get("/scan")
def run():
    global last_scan,last_scan_at
    if time.time()<blocked_until:
        return {"status":"rate_limited","best":None,"retry_at":datetime.fromtimestamp(blocked_until,timezone.utc).isoformat(),"error":block_reason}
    if not scan_lock.acquire(blocking=False):
        return {"status":"scan_in_progress","best":None}
    try:
        if last_scan is not None and time.time()-last_scan_at<60: return last_scan
        last_scan=run_scan()
        last_scan_at=time.time()
        return last_scan
    finally: scan_lock.release()
def run_scan():
    try:
        symbols={x["symbol"] for x in get("/fapi/v1/exchangeInfo")["symbols"] if x["contractType"]=="PERPETUAL" and x["quoteAsset"]=="USDT" and x["status"]=="TRADING"}
        ticks=sorted([x for x in get("/fapi/v1/ticker/24hr") if x["symbol"] in symbols],key=lambda x:float(x["quoteVolume"]),reverse=True)[:40]
        results=[]
        for t in ticks:
            if time.time()<blocked_until: break
            results.append(scan(t))
        valid=[x for x in results if x and "symbol" in x]; errors=[x for x in results if x and "error" in x]
        return {"status":"rate_limited" if time.time()<blocked_until else "partial" if errors else "ok","scanned":len(results),"planned":len(ticks),"errors":errors,"best":max(valid,key=lambda x:x["reward_risk"],default=None) if not errors and len(results)==len(ticks) else None,"scan_time":datetime.now(timezone.utc).isoformat(),"scope":"top 40 by quote volume; heuristic, not backtested"}
    except Exception as e: return {"status":"rate_limited" if time.time()<blocked_until else "unavailable","error":str(e),"best":None,"retry_at":datetime.fromtimestamp(blocked_until,timezone.utc).isoformat() if time.time()<blocked_until else None}
