# 震荡动能策略 V2（研究用途）
独立目录，不修改原有 heyue 策略。不下真实订单，不使用 API Key。
- 10–30 分钟震荡识别，5 秒成交聚合，多空双向。
- 加速度基准权重 50%，比较 30/40/50/60/70%。
- 加权相似事件估计止损及盈利概率，七档止损距离，动态止盈与固定止盈对照。
- 60/20/20 时间切分，训练与验证/测试之间隔离未来标签。
- 默认手续费单边 0.05%，滑点单边 0.02%；均为研究假设，不代表实际账户费率。
- 样本不足、数据缺失或验证期净收益不合格则不训练/不选择模型。
## 本地
进入 range_v2：
    pip install -r requirements.txt
    python -m unittest discover -v
    python research.py --demo --out demo_out
    python research.py --start 2026-12-01 --end 2026-12-10 --symbols DOGEUSDT XRPUSDT SOLUSDT ADAUSDT LINKUSDT --out research_out
可用 --offline --archives archives 导入官方日度 aggTrades ZIP；文件名 SYMBOL-aggTrades-YYYY-MM-DD.zip。
## Actions
在仓库 Actions 中选择 Range V2 public data research，点击 Run workflow，填写 UTC 起止日期和空格分隔合约。
下载 research-results artifact，查看 coverage.csv、validation.csv、report.json、holdout_trades.csv（如有合格模型）。
## 限制
真实市场表现尚未验证；模拟收益不是实盘收益。5 秒 OHLC 无法恢复同一根 bar 的成交路径，因此止损优先、采用假设滑点。没有盘口深度、资金费率、强平或真实成交模拟。V2 模型不能直接用于 V1 实时扫描器。没有合格模型时不交易。
