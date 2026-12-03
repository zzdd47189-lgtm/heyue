import time,json,threading,math,statistics
from datetime import datetime,timezone,timedelta
from collections import defaultdict,deque
import websocket
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
app=FastAPI(title="HEYUE V4.2.1")
SYMBOLS=("BTC ETH SOL BNB XRP DOGE ADA AVAX LINK SUI HYPE PYTH DOT LTC BCH UNI AAVE NEAR APT ARB OP FIL ATOM ETC TRX XLM INJ WIF 1000PEPE 1000SHIB SEI TIA TON ZEC ENA FET RENDER WLD ICP LDO CRV COMP SNX SUSHI DYDX GMX RUNE GALA SAND MANA AXS APE CHZ ENS JUP JTO 1000BONK 1000FLOKI NOT PEOPLE WOO STX IMX MINA CELO ZIL ZRX BAT KAVA IOTA LPT MASK ANKR C98 ONE ROSE QTUM SKL ACH API3 BAND AR AUDIO BLUR MAGIC GMT RSR HBAR ALGO VET XTZ NEO DASH KSM EGLD THETA CFX BOME ORDI SATS").split()
SYMBOLS=[s+"USDT" for s in SYMBOLS]
lock=threading.RLock()
bars=defaultdict(dict)
flow=defaultdict(dict)
depth={}
funding={}
quotes={}
states={"market":{"connected":False},"public":{"connected":False}}
def stamp(ms):return datetime.fromtimestamp(ms/1000,timezone(timedelta(hours=8))).isoformat()
def on_message(kind,raw):
    d=json.loads(raw);d=d.get("data",d)
    e=d.get("e");s=d.get("s")
    if s not in SYMBOLS:return
    now=int(time.time()*1000)
    with lock:
        if e=="kline":
            k=d["k"];t=int(d["E"])
            if t>=quotes.get(s,(0,0))[1]:quotes[s]=(float(k["c"]),t)
            if k["x"]:
                bars[s][int(k["t"])]=[float(k[x]) for x in ("o","h","l","c","q","Q")]
                for old in sorted(bars[s])[:-40]:del bars[s][old]
        elif e=="aggTrade":
            t=int(d["T"]);bucket=t//10000*10000
            x=flow[s].setdefault(bucket,[0.,0.]);value=float(d["p"])*float(d["q"])
            x[1 if d["m"] else 0]+=value
            for old in list(flow[s]):
                if old<now-1200000:del flow[s][old]
        elif e=="depthUpdate":
            b=d.get("b",[]);a=d.get("a",[])
            if b and a:
                bid=max(float(x[0]) for x in b);ask=min(float(x[0]) for x in a)
                bv=sum(float(p)*float(q) for p,q in b);av=sum(float(p)*float(q) for p,q in a)
                depth[s]=(bid,ask,bv,av,int(d["E"]))
        elif e=="markPriceUpdate":funding[s]=(float(d["r"]),int(d["E"]))
        states[kind]["last_event"]=now
def collector(kind):
    delay=5
    while True:
        try:
            def opened(ws):
                with lock:
                    states[kind].update(connected=True,error=None)
                    if kind=="market":flow.clear();bars.clear();quotes.clear();funding.clear()
                    else:depth.clear()
                streams=[s.lower()+suffix for s in SYMBOLS for suffix in (("@kline_1m","@aggTrade","@markPrice@1s") if kind=="market" else ("@depth5@500ms",))]
                ws.send(json.dumps({"method":"SUBSCRIBE","params":streams,"id":1}))
            def message(ws,raw):
                try:on_message(kind,raw)
                except Exception as e:states[kind]["error"]=str(e)[:180]
            ws=websocket.WebSocketApp("wss://fstream.binance.com/"+kind+"/ws",on_open=opened,on_message=message,on_error=lambda w,e:states[kind].update(error=str(e)[:180]),on_close=lambda *a:states[kind].update(connected=False))
            ws.run_forever(ping_interval=60,ping_timeout=15)
        except Exception as e:states[kind]["error"]=str(e)[:180]
        states[kind]["connected"]=False
        time.sleep(delay);delay=min(120,delay*2)
@app.on_event("startup")
def start():
    for k in ("market","public"):threading.Thread(target=collector,args=(k,),daemon=True).start()
def analyze(s,now):
    with lock:
        keys=sorted(bars[s])[-15:];r=[bars[s][k][:] for k in keys]
        p,t=quotes.get(s,(0,0));f,ft=funding.get(s,(0,0));dep=depth.get(s)
        trades={k:v[:] for k,v in flow[s].items()}
    if len(keys)<15 or any(b-a!=60000 for a,b in zip(keys,keys[1:])) or now-keys[-1]>130000 or now-t>10000 or now-ft>15000 or not dep or now-dep[4]>5000:return False,None
    bid,ask,bv,av,_=dep
    if not 0<bid<=ask or min(bv,av)<=0:return False,None
    if (ask-bid)/ask>.001:return True,[]
    end=now//10000*10000
    def totals(a,b):
        v=[trades.get(k,[0,0]) for k in range(end-b*1000,end-a*1000,10000)]
        return sum(x[0] for x in v),sum(x[1] for x in v)
    b3,s3=totals(0,180);b1,s1=totals(0,60);oldb,olds=totals(60,360)
    if b3+s3<10000 or b1+s1<1.5*(oldb+olds)/5:return True,[]
    chunks=[totals(x,x+60) for x in (0,60,120,180,240)]
    results=[]
    for side in ("LONG","SHORT"):
        long=side=="LONG"
        sign=1 if long else -1
        share=(b3 if long else s3)/(b3+s3)
        book_share=(bv if long else av)/(bv+av)
        if share<.60 or book_share<.53 or sign*f>.0005:continue
        if any(sign*(a-b)<=0 for a,b in chunks[:3]) or sign*sum(a-b for a,b in chunks)<=0:continue
        if sign*(r[-1][3]-r[-4][3])<=0 or not .0005<sign*(p/r[-4][3]-1)<.012:continue
        if sign*(r[-1][3]-r[-1][0])<0 or sign*(p/r[-1][3]-1)<-.002:continue
        if long:
            level=max(x[1] for x in r[-9:-2])
            if min(x[2] for x in r[-6:-3])<min(x[2] for x in r[-12:-6]):continue
            if not level<p<=level*1.004:continue
            entry=ask;stop=min(x[2] for x in r[-3:])*.999
            target=level+(level-min(x[2] for x in r[-12:-2]))
        else:
            level=min(x[2] for x in r[-9:-2])
            if max(x[1] for x in r[-6:-3])>max(x[1] for x in r[-12:-6]):continue
            if not level*.996<=p<level:continue
            entry=bid;stop=max(x[1] for x in r[-3:])*1.001
            target=level-(max(x[1] for x in r[-12:-2])-level)
        risk=sign*(entry-stop)
        if target<=0 or not .002<risk/entry<.012:continue
        fee=entry*.002
        rr=(sign*(target-entry)-fee)/(risk+fee)
        if rr<2:continue
        results.append({"symbol":s,"side":side,"entry":entry,"take_profit":target,"stop_loss":stop,"reward_risk":round(rr,2),"directional_trade_share":round(share,3),"data_time":stamp(t),"score":round(rr*min(2,(b1+s1)/max(1,(oldb+olds)/5)),3)})
    return True,results
@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    with lock:return {"version":"4.2.1","streams":dict(states),"closed_minutes":{s:len(bars[s]) for s in SYMBOLS},"scope":len(SYMBOLS),"rest_requests":0,"watchlist":SYMBOLS}
@app.get("/scan")
def scan():
    now=int(time.time()*1000)
    with lock:
        if any(not v.get("connected") or now-v.get("last_event",0)>15000 for v in states.values()):return {"status":"stream_unavailable","best":None,"streams":dict(states)}
    ready=0;valid=[]
    for s in SYMBOLS:
        ok,result=analyze(s,now)
        ready+=int(ok)
        if result:valid.extend(result)
    return {"status":"warming_up" if not ready else "partial" if ready<len(SYMBOLS) else "ok","ready":ready,"planned":len(SYMBOLS),"version":"4.2.1","best":max(valid,key=lambda x:x["score"],default=None),"best_long":max((x for x in valid if x["side"]=="LONG"),key=lambda x:x["score"],default=None),"best_short":max((x for x in valid if x["side"]=="SHORT"),key=lambda x:x["score"],default=None),"scan_time":stamp(now),"scope":"fixed watchlist; best among ready symbols; unvalidated heuristic; no automatic orders"}
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def home():
    return """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>HEYUE V4.2.1</title><style>body{font:16px system-ui;max-width:560px;margin:40px auto;padding:16px}button{padding:12px;font:inherit}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eee;padding:16px}</style><h1>HEYUE V4.2.1 超短线筛选</h1><p>多空双向筛选 · 纯实时行情 · 至少15根完整分钟K线 · 不自动交易</p><button onclick="load()">刷新筛选</button> <a href="/health">连接状态</a><pre id="out">正在读取</pre><script>async function load(){try{let r=await fetch('/scan',{cache:'no-store'});let d=await r.json();document.getElementById('out').textContent=JSON.stringify(d,null,2)}catch(e){document.getElementById('out').textContent=String(e)}}load();setInterval(load,30000)</script></html>"""
