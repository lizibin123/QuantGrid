#!/usr/bin/env python3
"""
QuantGrid — A股网格交易回测系统。

支持 A 股和 ETF 的网格策略回测。
自动获取数据、计算收益、生成图表。

数据源：akshare（免费，无需 API key）
"""

import sys
from pathlib import Path

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("请先安装依赖:  pip3 install akshare pandas matplotlib")
    sys.exit(1)

try:
    import akshare as ak
except ImportError:
    print("请先安装 akshare:  pip3 install akshare")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("请先安装 matplotlib:  pip3 install matplotlib")
    sys.exit(1)

# ============================================================================
# 配置参数
# ============================================================================

CONFIG = {
    "symbol": "510050",
    "name": "上证50ETF",
    "start_date": "20240501",
    "end_date": "20250518",
    "initial_capital": 100000,
    "grid_levels": 20,          # 更多网格 → 更密集操作
    "grid_low_pct": 0.92,       # 区间收紧 92%-108%
    "grid_high_pct": 1.08,
    "init_position_pct": 0.30,  # 初始建仓只 30%
    "commission": 0.0003,
    "min_commission": 5,
}


# ============================================================================
# 数据获取（多数据源自动切换）
# ============================================================================

def fetch_data(symbol, start, end):
    """尝试多个 akshare 接口获取数据。"""
    print(f"📡 获取 {symbol} ({start} ~ {end}) 数据...")

    # 尝试1: stock_zh_a_hist（通用A股/ETF）
    sources = [
        ("stock_zh_a_hist", lambda: ak.stock_zh_a_hist(
            symbol=symbol, period="daily",
            start_date=start, end_date=end, adjust="qfq")),
        # 尝试2: fund_etf_hist_em（ETF专用）
        ("fund_etf_hist_em", lambda: ak.fund_etf_hist_em(
            symbol=symbol, period="daily",
            start_date=start, end_date=end, adjust="qfq")),
    ]

    for name, fn in sources:
        try:
            df = fn()
            if df is not None and not df.empty:
                print(f"  ✅ 通过 {name} 获取成功")
                return _normalize(df, name)
            else:
                print(f"  ⚠️  {name} 返回空数据")
        except Exception as e:
            print(f"  ⚠️  {name} 失败: {type(e).__name__}")
            continue

    # 全部失败 — 使用模拟数据演示
    print("\n⚠️  无法获取真实数据，使用模拟数据演示网格策略逻辑")
    print("   (要获取真实数据，请检查网络或代理设置)\n")
    return _demo_data(symbol, start, end)


def _normalize(df, source):
    """统一列名。"""
    if source == "stock_zh_a_hist":
        df.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
        }, inplace=True)
    elif source == "fund_etf_hist_em":
        df.rename(columns={
            "净值日期": "date", "日开": "open", "日收盘": "close",
            "日高": "high", "日低": "low", "日成交量": "volume",
        }, inplace=True)

    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  📊 {len(df)} 个交易日  |  {df.iloc[0]['date'].date()} ~ {df.iloc[-1]['date'].date()}")
    return df


def _demo_data(symbol, start, end):
    """当API不可用时，生成模拟走势数据用于演示。"""
    np.random.seed(42)
    dates = pd.date_range(start=start, end=end, freq="B")  # 交易日
    n = len(dates)

    # 模拟价格走势（带趋势和波动）
    price = 2.5  # ETF 起始价 ~2.5元
    prices = []
    for i in range(n):
        ret = np.random.normal(0.0001, 0.015)
        price = price * (1 + ret)
        prices.append(round(price, 3))

    df = pd.DataFrame({
        "date": dates,
        "close": prices,
        "open": prices,
        "high": [round(p * 1.01, 3) for p in prices],
        "low": [round(p * 0.99, 3) for p in prices],
        "volume": np.random.randint(100000, 10000000, n),
    })
    print(f"  📊 (模拟数据) {n} 个交易日")
    return df


# ============================================================================
# 网格计算
# ============================================================================

def build_grids(start_price, levels, low_pct, high_pct):
    low = start_price * low_pct
    high = start_price * high_pct
    step = (high - low) / levels
    grid_prices = [round(low + i * step, 3) for i in range(levels + 1)]
    mid_idx = levels // 2
    return grid_prices, low, high, step, mid_idx


def grid_level(price, grid_prices):
    """返回价格所在的网格层索引。"""
    if price < grid_prices[0]:
        return -1
    if price >= grid_prices[-1]:
        return len(grid_prices) - 2
    for i in range(len(grid_prices) - 1):
        if grid_prices[i] <= price < grid_prices[i + 1]:
            return i
    return -1


# ============================================================================
# 回测引擎
# ============================================================================

def run_backtest(df, cfg):
    capital = cfg["initial_capital"]
    levels = cfg["grid_levels"]
    commission = cfg["commission"]
    min_comm = cfg["min_commission"]

    start_price = df.iloc[0]["close"]
    grid_prices, grid_low, grid_high, step, mid_idx = build_grids(
        start_price, levels, cfg["grid_low_pct"], cfg["grid_high_pct"]
    )

    print(f"  起始价: {start_price}")
    print(f"  网格区间: {grid_low:.3f} ~ {grid_high:.3f}")
    print(f"  每格宽度: {step:.4f}")
    print(f"  网格线: {[round(g, 3) for g in grid_prices]}")

    # 初始：中间价用50%资金建仓
    cash = capital
    position = 0
    buy_price = grid_prices[mid_idx]
    init_pct = cfg.get("init_position_pct", 0.5)
    shares = int((capital * init_pct) / buy_price / 100) * 100
    if shares > 0:
        cost = shares * buy_price
        comm = max(cost * commission, min_comm)
        cash -= cost + comm
        position = shares
    print(f"  初始建仓: {shares}股 @ {buy_price}")

    daily_log = []
    trades = []
    prev_lv = grid_level(df.iloc[0]["close"], grid_prices)

    for _, row in df.iterrows():
        price = row["close"]
        cur_lv = grid_level(price, grid_prices)

        if cur_lv != prev_lv:
            # 涨 → 卖
            if cur_lv > prev_lv:
                for sell_level in range(prev_lv + 1, cur_lv + 1):
                    sell_p = grid_prices[sell_level]
                    if position >= 100:
                        sh = min(position, 100)
                        val = sh * sell_p
                        c = max(val * commission, min_comm)
                        cash += val - c
                        position -= sh
                        trades.append(("S", row["date"], sell_p, sh, val, cash, position))
            # 跌 → 买
            else:
                for buy_level in range(prev_lv - 1, cur_lv - 1, -1):
                    buy_p = grid_prices[buy_level + 1]
                    if cash > buy_p * 100:
                        sh = int(cash / buy_p / 100) * 100
                        sh = min(sh, 100)
                        if sh >= 100:
                            cost = sh * buy_p
                            c = max(cost * commission, min_comm)
                            cash -= cost + c
                            position += sh
                            trades.append(("B", row["date"], buy_p, sh, cost, cash, position))
        prev_lv = cur_lv

        daily_log.append({
            "date": row["date"], "price": price,
            "cash": round(cash, 2), "position": position,
            "total": round(cash + position * price, 2),
        })

    final_price = df.iloc[-1]["close"]
    final_total = cash + position * final_price
    profit_pct = (final_total - capital) / capital * 100

    return {
        "capital": capital,
        "final_total": round(final_total, 2),
        "profit": round(final_total - capital, 2),
        "profit_pct": round(profit_pct, 2),
        "trades": trades,
        "daily_log": pd.DataFrame(daily_log),
        "final_cash": round(cash, 2),
        "final_position": position,
        "final_price": final_price,
        "grid_prices": grid_prices,
        "trade_count": len(trades),
    }


# ============================================================================
# 结果输出
# ============================================================================

def print_results(res, df):
    print()
    print("=" * 58)
    print(" 📊  网格交易回测报告")
    print("=" * 58)
    print(f"  标的:     {CONFIG['name']} ({CONFIG['symbol']})")
    print(f"  期间:     {CONFIG['start_date']} ~ {CONFIG['end_date']}")
    print(f"  初始:     {res['capital']:>10,.2f}")
    print(f"  最终:     {res['final_total']:>10,.2f}")
    print(f"  收益:     {res['profit']:>+10,.2f}   ({res['profit_pct']:+.2f}%)")
    print(f"  交易次数: {res['trade_count']}")
    print(f"  最终现金: {res['final_cash']:>10,.2f}")
    print(f"  持仓:     {res['final_position']} 股  @  {res['final_price']:.3f}")

    # 对比买入持有
    bh = (df.iloc[-1]["close"] / df.iloc[0]["close"] - 1) * 100
    print(f"\n  买入持有: {bh:+.2f}%")
    tag = "🎉 跑赢" if res["profit_pct"] > bh else "⚠️ 跑输"
    print(f"  网格策略: {tag}基准 {abs(res['profit_pct'] - bh):.2f}%")

    if res["trades"]:
        n = min(10, len(res["trades"]))
        print(f"\n  最近 {n} 笔交易:")
        print(f"  {'日期':<12} {'操作':<4} {'价格':<8} {'股数':<6} {'金额':<10}")
        print(f"  {'-'*40}")
        for t in res["trades"][-n:]:
            op = "买入" if t[0] == "B" else "卖出"
            print(f"  {str(t[1])[:10]:<12} {op:<4} {t[2]:<8.3f} {t[3]:<6} {t[4]:<10.2f}")

    print("=" * 58)


def plot_results(res, df):
    daily = res["daily_log"]
    gp = res["grid_prices"]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"{CONFIG['name']} ({CONFIG['symbol']}) 网格回测  "
                 f"收益: {res['profit_pct']:+.2f}%", fontsize=14, fontweight="bold")

    ax1 = axes[0]
    ax1.plot(daily["date"], daily["price"], "k-", lw=1.2, label="价格")
    for g in gp:
        ax1.axhline(g, color="gray", ls="--", alpha=0.25, lw=0.5)
    ax1.set_ylabel("价格")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    ax2.fill_between(daily["date"], daily["position"], alpha=0.3, color="b")
    ax2.plot(daily["date"], daily["position"], "b-", lw=1)
    ax2.set_ylabel("持仓(股)")
    ax2.grid(alpha=0.3)

    ax3 = axes[2]
    ax3.plot(daily["date"], daily["total"], "g-", lw=2, label="策略市值")
    ax3.axhline(res["capital"], color="r", ls="--", alpha=0.5,
                label=f"本金 {res['capital']:,}")
    ax3.fill_between(daily["date"], res["capital"], daily["total"],
                      where=daily["total"] >= res["capital"],
                      color="green", alpha=0.08)
    ax3.set_ylabel("市值(元)")
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.xticks(rotation=30)
    plt.tight_layout()
    out = Path(__file__).parent / "grid_result.png"
    plt.savefig(out, dpi=150)
    print(f"  📈 图表已保存: {out}")
    plt.close()


# ============================================================================
# 主入口
# ============================================================================

def main():
    print()
    print("╔══════════════════════════════════════╗")
    print("║      QuantGrid  A股网格回测系统      ║")
    print("╚══════════════════════════════════════╝")
    print()

    df = fetch_data(CONFIG["symbol"], CONFIG["start_date"], CONFIG["end_date"])
    res = run_backtest(df, CONFIG)
    print_results(res, df)
    plot_results(res, df)

    print("\n💡 修改 CONFIG 顶部的参数可换股票/调策略")
    print("   python3 main.py\n")


if __name__ == "__main__":
    main()
