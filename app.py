import time,json,threading,math,statistics,sqlite3,os
from datetime import datetime,timezone,timedelta
from collections import defaultdict,deque
import websocket
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
app=FastAPI(title="HEYUE V5.0")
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
                paper_tick(s,bid,ask,int(d["E"]))
        elif e=="markPriceUpdate":funding[s]=(float(d["r"]),int(d["E"]))
        states[kind]["last_event"]=now
def collector(kind):
    delay=5
    while True:
        try:
            def opened(ws):
                with lock:
                    states[kind].update(connected=True,error=None)
                    if kind=="market":flow.clear();quotes.clear();funding.clear()
                    states[kind]["connected_since"]=int(time.time()*1000)
                    states[kind]["reconnects"]=states[kind].get("reconnects",-1)+1
                    states[kind]["last_event"]=0
                    if kind=="public":depth.clear()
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
    threading.Thread(target=paper_loop,daemon=True).start()
def analyze(s,now):
    with lock:
        keys=sorted(bars[s])[-15:];r=[bars[s][k][:] for k in keys]
        p,t=quotes.get(s,(0,0));f,ft=funding.get(s,(0,0));dep=depth.get(s)
        trades={k:v[:] for k,v in flow[s].items()}
    if len(keys)<15 or any(b-a!=60000 for a,b in zip(keys,keys[1:])) or now-keys[-1]>130000 or not 0<=now-t<=10000 or not 0<=now-ft<=15000 or not dep or not 0<=now-dep[4]<=5000:return False,None
    bid,ask,bv,av,_=dep
    if not 0<bid<=ask or min(bv,av)<=0:return False,None
    if (ask-bid)/ask>.001:return True,[]
    # Require complete six-minute trade window after a reconnect for strict signals.
    if now//10000*10000-360000<states["market"].get("connected_since",now):return True,[]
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
def trend_rank(s,now):
    with lock:
        keys=sorted(bars[s])[-15:];r=[bars[s][k][:] for k in keys]
        p,t=quotes.get(s,(0,0));f,ft=funding.get(s,(0,0));dep=depth.get(s)
    if len(keys)<15 or any(b-a!=60000 for a,b in zip(keys,keys[1:])) or now-keys[-1]>130000 or not 0<=now-t<=10000 or not 0<=now-ft<=15000 or not dep or not 0<=now-dep[4]<=5000:return None
    bid,ask,bv,av,dt=dep
    if not 0<bid<=ask or min(bv,av)<=0 or (ask-bid)/ask>.001:return None
    if min(x[3] for x in r)<=0:return None
    vol=sum(x[4] for x in r[-3:])
    if vol<10000:return None
    buy=sum(x[5] for x in r[-3:])/vol
    if not 0<=buy<=1:return None
    ret3=p/r[-3][0]-1;ret10=p/r[-10][0]-1
    vr=(vol/3)/max(1,sum(x[4] for x in r[-13:-3])/10)
    side="LONG" if ret3>0 and ret10>0 and buy>.5 else "SHORT" if ret3<0 and ret10<0 and buy<.5 else None
    if not side:return None
    # Avoid ranking already extended moves or weak-volume breakouts as early entries.
    if abs(ret3)>.008 or abs(ret10)>.015 or vr<1.0:return None
    sign=1 if side=="LONG" else -1
    share=buy if sign==1 else 1-buy
    book=bv/(bv+av) if sign==1 else av/(bv+av)
    score=35*min(1,abs(ret3)/.008)+25*min(1,abs(ret10)/.02)+25*min(1,(share-.5)/.2)+10*min(1,max(0,vr-1))+5*max(0,min(1,(book-.5)/.2))
    entry=ask if sign==1 else bid
    # Observed price structure, conditional only; no forced trade.
    stop=min(x[2] for x in r[-5:])*.999 if sign==1 else max(x[1] for x in r[-5:])*1.001
    target=max(x[1] for x in r) if sign==1 else min(x[2] for x in r)
    risk=sign*(entry-stop);reward=sign*(target-entry);fee=entry*.002
    rr=(reward-fee)/(risk+fee) if risk>0 else None
    valid=rr is not None and rr>=2 and target>0 and .002<risk/entry<.012 and sign*f<=.0005
    # Identify a possible short-horizon W/M using two confirmed local extrema.
    shape=False
    vals=[x[2] if sign==1 else -x[1] for x in r]
    piv=[i for i in range(1,len(r)-1) if vals[i]<vals[i-1] and vals[i]<=vals[i+1]]
    for j in piv:
        for i in piv:
            if not 3<=j-i<=9:continue
            if abs(vals[i]-vals[j])/entry>.004:continue
            neck=max((x[1] if sign==1 else -x[2]) for x in r[i+1:j])
            if (neck-max(vals[i],vals[j]))/entry<.003:continue
            if sign*p>neck and j<len(r)-2 and all(vals[k]>=min(vals[i],vals[j])*.999 if sign==1 else vals[k]>=min(vals[i],vals[j])-.001*entry for k in range(j+1,len(r))):shape=True
    return {"symbol":s,"side":side,"status":"watch_only","score":round(score,2),"price":p,"return_3m_pct":round(ret3*100,3),"return_10m_pct":round(ret10*100,3),"directional_trade_share":round(share,3),"volume_ratio":round(vr,2),"possible_double_bottom_or_top":shape,"observed_support":min(x[2] for x in r),"observed_resistance":max(x[1] for x in r),"recent_swing_stop":stop,"estimated_net_reward_risk":round(rr,2) if rr is not None else None,"conditional_entry":entry if valid else None,"conditional_take_profit":target if valid else None,"conditional_stop_loss":stop if valid else None,"conditional_reward_risk":round(rr,2) if valid else None,"data_time":stamp(t)}
@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    with lock:return {"version":"5.0","streams":dict(states),"closed_minutes":{s:len(bars[s]) for s in SYMBOLS},"scope":len(SYMBOLS),"rest_requests":0,"watchlist":SYMBOLS}
@app.get("/scan")
def scan():
    now=int(time.time()*1000)
    with lock:
        if any(not v.get("connected") or now-v.get("last_event",0)>15000 for v in states.values()):return {"status":"stream_unavailable","best":None,"streams":dict(states)}
    ready=0;valid=[];ranked=[]
    for s in SYMBOLS:
        ok,result=analyze(s,now)
        ready+=int(ok)
        if result:valid.extend(result)
        if ok:
            candidate=trend_rank(s,now)
            if candidate:ranked.append(candidate)
    return {"paper":paper_summary(),"status":"warming_up" if not ready else "partial" if ready<len(SYMBOLS) else "ok","ready":ready,"planned":len(SYMBOLS),"version":"5.0","best":max(valid,key=lambda x:x["score"],default=None),"best_long":max((x for x in valid if x["side"]=="LONG"),key=lambda x:x["score"],default=None),"best_short":max((x for x in valid if x["side"]=="SHORT"),key=lambda x:x["score"],default=None),"top_long":sorted((x for x in ranked if x["side"]=="LONG"),key=lambda x:x["score"],reverse=True)[:3],"top_short":sorted((x for x in ranked if x["side"]=="SHORT"),key=lambda x:x["score"],reverse=True)[:3],"double_bottom_watch":max((x for x in ranked if x["side"]=="LONG" and x["possible_double_bottom_or_top"]),key=lambda x:x["score"],default=None),"scan_time":stamp(now),"scope":"fixed watchlist; best among ready symbols; unvalidated heuristic; no automatic orders"}
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
def home():
    return """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>HEYUE V5.0</title><style>body{font:16px system-ui;max-width:560px;margin:40px auto;padding:16px}button{padding:12px;font:inherit}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eee;padding:16px}</style><h1>HEYUE V5.0 超短线筛选</h1><p>多空双向筛选 · 纯实时行情 · 至少15根完整分钟K线 · 不自动交易</p><button onclick="load()">刷新筛选</button> <a href="/health">连接状态</a> <a href="/paper">模拟交易统计</a><pre id="out">正在读取</pre><script>async function load(){try{let r=await fetch('/scan',{cache:'no-store'});let d=await r.json();document.getElementById('out').textContent=JSON.stringify(d,null,2)}catch(e){document.getElementById('out').textContent=String(e)}}load();setInterval(load,30000)</script></html>"""

# Single-position forward paper experiment. No exchange credentials or orders.
paper_lock=threading.RLock()
DB=os.getenv("PAPER_DB","paper.sqlite3")
db=sqlite3.connect(DB,check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS paper (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
db.commit()
history=[json.loads(r[0]) for r in db.execute("SELECT payload FROM paper ORDER BY id")]
active=None
paper_error=None
last_exit=0
# Recovery cannot infer executions during downtime; exclude interrupted samples.
for trade in history:
    if trade["status"]=="OPEN":
        trade.update(status="DATA_GAP",closed_at=int(time.time()*1000))
        db.execute("UPDATE paper SET payload=? WHERE id=?",(json.dumps(trade),trade["id"]))
db.commit()
def persist(trade):
    db.execute("INSERT OR REPLACE INTO paper(id,payload) VALUES (?,?)",(trade["id"],json.dumps(trade)))
    db.commit()
def paper_summary():
    with paper_lock:
        closed=[x for x in history if x["status"] in ("TP","SL","TIMEOUT")]
        net=sum(x["net_r"] for x in closed)
        equity=peak=drawdown=0.
        for x in closed:
            equity+=x["net_r"];peak=max(peak,equity);drawdown=max(drawdown,peak-equity)
        return {"mode":"paper_only","strategy":"strict_breakout_v1","active":dict(active) if active else None,
        "completed":len(closed),"tp":sum(x["status"]=="TP" for x in closed),"sl":sum(x["status"]=="SL" for x in closed),
        "timeout":sum(x["status"]=="TIMEOUT" for x in closed),"data_gap":sum(x["status"]=="DATA_GAP" for x in history),
        "win_rate":round(sum(x["net_r"]>0 for x in closed)/len(closed),4) if closed else None,
        "net_r":round(net,4),"mean_r":round(net/len(closed),4) if closed else None,"max_drawdown_r":round(drawdown,4),
        "review": "collect_100_before_review" if len(closed)<100 else "review_required_no_auto_retuning",
        "cost_model":"0.2% round-trip entry notional proxy incl fees/slippage; funding not separately modeled",
        "storage":"local SQLite; ephemeral unless PAPER_DB on persistent disk","error":paper_error}
def finish_paper(status,now,price=None):
    global active,last_exit
    a=active
    if not a:return
    a.update(status=status,closed_at=now,exit_price=price)
    if price is not None:
        sign=1 if a["side"]=="LONG" else -1
        pnl=sign*(price-a["entry"])-a["entry"]*.002
        a.update(net_return_pct=round(100*pnl/a["entry"],5),net_r=round(pnl/a["risk"],5))
    persist(a);active=None;last_exit=now
def paper_tick(s,bid,ask,t):
    with paper_lock:
        if not active or active["symbol"]!=s or t<=active["last_tick"]:return
        if t-active["last_tick"]>10000:
            finish_paper("DATA_GAP",t);return
        active["last_tick"]=t
        long=active["side"]=="LONG";p=bid if long else ask
        if not 0<bid<=ask:return
        if (p<=active["stop_loss"] if long else p>=active["stop_loss"]):
            finish_paper("SL",t,p)
        elif (p>=active["take_profit"] if long else p<=active["take_profit"]):
            finish_paper("TP",t,active["take_profit"])
        elif t-active["opened_at"]>=1800000:
            finish_paper("TIMEOUT",t,p)
def paper_loop():
    global active,paper_error
    while True:
        try:
            now=int(time.time()*1000)
            # Always acquire market lock before paper lock, including depth callback.
            with lock:
                with paper_lock:
                    if active and (now-active["last_tick"]>10000 or not states["public"].get("connected") or not states["market"].get("connected")):
                        finish_paper("DATA_GAP",now)
                    idle=active is None and now-last_exit>=60000
            if idle:
                result=scan()
                # Only confirmed signals; never manufacture levels from watch-only scores.
                best=result.get("best")
                if best and result.get("ready",0)>=80:
                    with lock:
                        with paper_lock:
                            if active is None:
                                d=depth.get(best["symbol"]);now=int(time.time()*1000)
                                if d and 0<=now-d[4]<=2000 and all(v.get("connected") and now-v.get("last_event",0)<=15000 for v in states.values()):
                                    bid,ask,_,_,t=d;sign=1 if best["side"]=="LONG" else -1
                                    entry=ask if sign==1 else bid
                                    risk=sign*(entry-best["stop_loss"])+entry*.002
                                    reward=sign*(best["take_profit"]-entry)-entry*.002
                                    if 0<bid<=ask and (ask-bid)/ask<=.001 and .002<sign*(entry-best["stop_loss"])/entry<.012 and risk>0 and reward/risk>=2:
                                        active=dict(best, id=max((x["id"] for x in history),default=0)+1,entry=entry,risk=risk,reward_risk=round(reward/risk,2),opened_at=now,last_tick=t,status="OPEN")
                                        persist(active);history.append(active)
            paper_error=None
        except Exception as e:paper_error=str(e)[:200]
        time.sleep(5)
@app.get("/paper")
def paper():
    with paper_lock:return {**paper_summary(),"recent_trades":[dict(x) for x in history[-30:][::-1]]}
