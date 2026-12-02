import os,time,threading,json,io,zipfile,csv,sqlite3
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import websocket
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
blocked_until=max(0,float(os.getenv("BINANCE_REST_RESUME_AT","1796445530.755")))
last_request=0
block_reason="Exchange-reported REST cooldown; no REST requests before expiry"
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
# Public push stream: no authenticated access or order operations.
market_lock=threading.RLock()
books=defaultdict(dict)
quotes={}
funding_rates={}
watchlist=[]
ws_state={"connected":False,"last_event":0,"error":None}
# Fixed fallback universe; replaced by exchange-ranked symbols after REST recovery.
fallback="BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI HYPE PYTH DOT LTC BCH UNI AAVE NEAR APT ARB OP FIL ATOM ETC TRX XLM INJ WIF PEPE 1000PEPE 1000SHIB SEI TIA TON ZEC ENA FET RENDER WLD ICP".split()
watchlist=[s+"USDT" for s in fallback if s!="PEPE"]
# Official public archive is a separate historical-data service.
archive_state={"loaded":0,"errors":0,"complete":False}
db_lock=threading.Lock()
DB=os.getenv("CANDLE_DB","/tmp/heyue-candles.sqlite")
def db_init():
    with sqlite3.connect(DB) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS candles(s TEXT,i TEXT,t INTEGER,row TEXT,PRIMARY KEY(s,i,t))")
        for s,i,t,row in conn.execute("SELECT s,i,t,row FROM candles WHERE t>?",(int((time.time()-30*86400)*1000),)):
            books[(s,i)][t]=json.loads(row)
def save_rows(s,i,rows):
    if not rows:return
    with market_lock:
        b=books[(s,i)]
        for row in rows:b.setdefault(row[6],row)
        for old in sorted(b)[:-120]:del b[old]
    with db_lock,sqlite3.connect(DB) as conn:
        conn.executemany("INSERT OR IGNORE INTO candles VALUES(?,?,?,?)",[(s,i,r[6],json.dumps(r)) for r in rows])
        conn.execute("DELETE FROM candles WHERE t<?",(int((time.time()-30*86400)*1000),))
def archive_seed(s,i):
    # Daily archive for the previous 22 days; never substitute spot prices.
    days={"4h":22,"1h":7,"15m":3,"5m":2}[i]
    rows=[]
    today=datetime.now(timezone.utc).date()
    for n in range(days,0,-1):
        date=(today-timedelta(days=n)).isoformat()
        url=f"https://data.binance.vision/data/futures/um/daily/klines/{s}/{i}/{s}-{i}-{date}.zip"
        try:
            r=requests.get(url,timeout=12)
            if r.status_code==404:continue
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                with z.open(z.namelist()[0]) as raw:
                    for x in csv.reader(io.TextIOWrapper(raw)):
                        try:
                            t=int(x[6])
                            if t<time.time()*1000:rows.append([float(x[j]) for j in (1,2,3,4,7,10)]+[t])
                        except (ValueError,IndexError):continue
        except Exception:archive_state["errors"]+=1
    save_rows(s,i,sorted(rows,key=lambda x:x[6])[-120:])
    archive_state["loaded"]+=1
def archive_loop():
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x:archive_seed(*x),[(s,i) for s in watchlist for i in ("4h","1h","15m","5m")]))
    archive_state["complete"]=True

def on_open(sock):
    ws_state.update(connected=True,error=None)
    with market_lock: symbols=list(watchlist)
    streams=[s.lower()+"@kline_"+i for s in symbols for i in ("4h","1h","15m","5m")]
    streams += [s.lower()+"@markPrice@1s" for s in symbols]
    sock.send(json.dumps({"method":"SUBSCRIBE","params":streams,"id":1}))
def on_message(sock,message):
    try:
        d=json.loads(message)
        d=d.get("data",d)
        if d.get("e")=="kline":
            k=d["k"]; s=d["s"]; interval=k["i"]; event=int(d["E"])
            with market_lock:
                if event>=quotes.get(s,(0,0))[1]: quotes[s]=(float(k["c"]),event)
                if k["x"]:
                    row=[float(k[x]) for x in ("o","h","l","c","q","Q")]+[int(k["T"])]
                    b=books[(s,interval)]; b[row[6]]=row
                    for old in sorted(b)[:-120]: del b[old]
                ws_state["last_event"]=time.time()
            if k["x"]: save_rows(s,interval,[row])
        elif d.get("e")=="markPriceUpdate":
            with market_lock: funding_rates[d["s"]]=(float(d["r"]),int(d["E"]))
        elif "code" in d: ws_state["error"]=str(d)[:200]
    except Exception as e: ws_state["error"]=str(e)[:200]
def ws_loop():
    delay=5
    while True:
        try:
            sock=websocket.WebSocketApp("wss://fstream.binance.com/market/ws",on_open=on_open,on_message=on_message,on_error=lambda w,e:ws_state.update(error=str(e)[:200]),on_close=lambda *a:ws_state.update(connected=False))
            sock.run_forever(ping_interval=60,ping_timeout=15)
        except Exception as e: ws_state["error"]=str(e)[:200]
        ws_state["connected"]=False
        time.sleep(delay); delay=min(120,delay*2)
def bootstrap_loop():
    # Seed once cooldown expires; gap repair from REST only with cooldown respected.
    while True:
        if time.time()<blocked_until:
            time.sleep(min(60,max(1,blocked_until-time.time()))); continue
        try:
            for s in list(watchlist):
                for interval in ("4h","1h","15m","5m"):
                    if time.time()<blocked_until: break
                    try: candles(s,interval); continue
                    except RuntimeError: pass
                    rows=get("/fapi/v1/klines",symbol=s,interval=interval,limit=120)
                    with market_lock:
                        b=books[(s,interval)]
                        for x in rows:
                            if int(x[6])<time.time()*1000:
                                row=[float(x[i]) for i in (1,2,3,4,7,10)]+[int(x[6])]
                                b.setdefault(row[6],row)
                        for old in sorted(b)[:-120]: del b[old]
                if time.time()<blocked_until: break
        except Exception as e: ws_state["seed_error"]=str(e)[:300]
        time.sleep(300)
@app.on_event("startup")
def start_collectors():
    db_init()
    threading.Thread(target=archive_loop,daemon=True).start()
    threading.Thread(target=ws_loop,daemon=True).start()
    threading.Thread(target=bootstrap_loop,daemon=True).start()
def candles(s,interval):
    ms={"4h":14400000,"1h":3600000,"15m":900000,"5m":300000}[interval]
    with market_lock: rows=sorted(books[(s,interval)].values(),key=lambda x:x[6])
    rows=rows[-120:]
    # Keep the latest contiguous suffix, ignoring older archive gaps.
    for j in range(len(rows)-1,0,-1):
        if rows[j][6]-rows[j-1][6]!=ms:
            rows=rows[j:];break
    if len(rows)<60 or time.time()*1000-rows[-1][6]>ms+90000 or any(y[6]-x[6]!=ms for x,y in zip(rows,rows[1:])):
        raise RuntimeError("warming up or missing contiguous candles")
    return rows
def live_quote(s):
    with market_lock: p,t=quotes.get(s,(0,0))
    if time.time()*1000-t>15000: raise RuntimeError("stale live quote")
    return p,t
def live_funding(s):
    with market_lock: f,t=funding_rates.get(s,(0,0))
    if time.time()*1000-t>15000: raise RuntimeError("stale funding stream")
    return f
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
                p,quote_time=live_quote(s)
                if not neck<p<neck+height*.35: continue
                stop=min(x[2] for x in after)*.998; target=neck+height
                if stop>=p or (target-p-p*.002)/(p-stop+p*.002)<2: continue
                funding=live_funding(s)
                if funding>.0005: continue
                return dict(symbol=s,entry=p,take_profit=target,stop_loss=stop,reward_risk=round((target-p-p*.002)/(p-stop+p*.002),2),data_time=datetime.fromtimestamp(quote_time/1000,timezone.utc).isoformat(),candle_close_time=datetime.fromtimestamp(c[-1][6]/1000,timezone.utc).isoformat())
    except Exception as e: return {"error":s,"detail":str(e)}
@app.get("/")
def home(): return {"service":"double bottom scanner","scan":"/scan","health":"/health"}
@app.get("/health")
def health():
    with market_lock:
        counts={s:{i:len(books[(s,i)]) for i in ("4h","1h","15m","5m")} for s in watchlist}
    return {"websocket":dict(ws_state),"archive":dict(archive_state),"rest_retry_at":datetime.fromtimestamp(blocked_until,timezone.utc).isoformat(),"candles":counts,"scope":"fixed watchlist, not full market"}
@app.get("/scan")
def run():
    if not scan_lock.acquire(blocking=False): return {"status":"scan_in_progress","best":None}
    try:
        if not ws_state["connected"] or time.time()-ws_state["last_event"]>15: return {"status":"stream_unavailable","best":None,"detail":ws_state["error"]}
        results=[]; ready=0
        for s in list(watchlist):
            try:
                for i in ("4h","1h","15m","5m"): candles(s,i)
                live_quote(s); live_funding(s)
            except RuntimeError: continue
            ready+=1
            results.append(scan({"symbol":s}))
        valid=[x for x in results if x and "symbol" in x]; errors=[x for x in results if x and "error" in x]
        return {"status":"warming_up" if not ready else "partial" if ready<len(watchlist) or errors else "ok","ready":ready,"planned":len(watchlist),"best":max(valid,key=lambda x:x["reward_risk"],default=None) if ready and not errors else None,"scan_time":datetime.now(timezone.utc).isoformat(),"rest_retry_at":datetime.fromtimestamp(blocked_until,timezone.utc).isoformat(),"scope":"fixed watchlist; best among ready symbols only; heuristic, not backtested"}
    finally: scan_lock.release()
