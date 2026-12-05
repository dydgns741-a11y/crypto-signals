"""분할 청산 시험 — 워뇨띠 분석 아이디어 3번.

질문: "이익이 손절 폭의 몇 배(R)만큼 나면 일부를 미리 팔고, 나머지는 추세를 따라가게 하면 나아지나?"

진입·손절·추적 손절·하락장 스위치는 지금 운용안과 같음. 이익 실현 규칙만 추가:
  - 목표가 = 진입가 + 배수 × (진입가 − 처음 손절가)   예) 2R = 손절 폭의 2배만큼 오른 가격
  - 목표가에 닿으면 처음 수량의 정해진 비율을 지정가로 매도 (시가가 이미 위면 시가에)
  - '본전 손절': 첫 이익 실현(또는 정해진 R 도달) 뒤 손절가를 진입가로 올림 → 남은 물량은 최소 본전
같은 봉에서 손절과 목표가가 둘 다 닿으면 손절이 먼저라고 가정 (불리한 쪽).
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .defense import btc_daily_full, regimes
from .portfolio_study import COINS
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RECENT = "2024-04-01"

# 이름: (목표 [(R 배수, 처음 수량 대비 매도 비율)], 본전 손절을 거는 R (None=안 함))
PLANS: dict[str, tuple[list[tuple[float, float]], float | None]] = {
    "① 분할 청산 없음 (지금)": ([], None),
    "② 1R에 절반 매도 + 본전 손절": ([(1.0, 0.5)], 1.0),
    "③ 2R에 절반 매도": ([(2.0, 0.5)], None),
    "④ 2R에 절반 매도 + 본전 손절": ([(2.0, 0.5)], 2.0),
    "⑤ 2R에 1/3 매도": ([(2.0, 1 / 3)], None),
    "⑥ 2R·4R에 1/3씩 매도": ([(2.0, 1 / 3), (4.0, 1 / 3)], None),
    "⑦ 3R에 절반 매도": ([(3.0, 0.5)], None),
    "⑧ 매도 없이 1R 넘으면 본전 손절만": ([], 1.0),
    "⑨ 매도 없이 2R 넘으면 본전 손절만": ([], 2.0),
}


def run_exit(idx: pd.DatetimeIndex, coins: list[pf.CoinData], targets: list[tuple[float, float]],
             be_at: float | None, risk: float = 0.01, heat_cap: float = 0.06, max_gross: float = 1.0,
             fee: float = 0.001, slippage: float = 0.0005, risk_scale: np.ndarray | None = None,
             exit_all: np.ndarray | None = None) -> tuple[pd.Series, pd.DataFrame]:
    n = len(idx)
    cash = 1.0
    pos: dict[int, dict] = {}
    last_c = np.full(len(coins), np.nan)
    eq_curve = np.empty(n)
    prev_eq = 1.0
    trades = []

    def sell(ci, q, price):
        nonlocal cash
        p = pos[ci]
        pnl = q * (price - p["entry"]) - q * (p["entry"] + price) * fee
        cash += pnl
        p["qty"] -= q
        p["pnl"] += pnl

    def close(ci, price, b, reason):
        p = pos[ci]
        sell(ci, p["qty"], price)
        pos.pop(ci)
        trades.append({"coin": coins[ci].sym, "entry_time": idx[p["bar"]], "exit_time": idx[b], "entry": p["entry"],
                       "exit": price, "pnl": p["pnl"], "R": p["pnl"] / p["risk_amt"] if p["risk_amt"] > 0 else np.nan,
                       "partials": p["done"], "reason": reason})

    def check_stop(ci, b, entry_bar):
        p, cd = pos[ci], coins[ci]
        if not entry_bar and cd.o[b] <= p["stop"]:
            close(ci, cd.o[b] * (1 - slippage), b, "stop")
            return True
        if cd.l[b] <= p["stop"]:
            close(ci, p["stop"] * (1 - slippage), b, "stop")
            return True
        return False

    def check_targets(ci, b):
        p, cd = pos[ci], coins[ci]
        while p["done"] < len(targets):
            mult, frac = targets[p["done"]]
            tp = p["entry"] + mult * p["r_unit"]
            if cd.o[b] >= tp:
                px = cd.o[b]
            elif cd.h[b] >= tp:
                px = tp
            else:
                break
            sell(ci, min(p["q0"] * frac, p["qty"]), px)
            p["done"] += 1
        if be_at is not None and cd.h[b] >= p["entry"] + be_at * p["r_unit"]:
            p["stop"] = max(p["stop"], p["entry"])
        if p["qty"] <= p["q0"] * 1e-9:
            pos.pop(ci)
            trades.append({"coin": coins[ci].sym, "entry_time": idx[p["bar"]], "exit_time": idx[b],
                           "entry": p["entry"], "exit": np.nan, "pnl": p["pnl"],
                           "R": p["pnl"] / p["risk_amt"], "partials": p["done"], "reason": "target"})

    for b in range(n):
        if b > 0 and exit_all is not None and exit_all[b - 1]:
            for ci in list(pos):
                if coins[ci].has[b]:
                    close(ci, coins[ci].o[b] * (1 - slippage), b, "regime")
        scale = 1.0 if (b == 0 or risk_scale is None) else float(risk_scale[b - 1])
        if b > 0 and scale > 0:
            for ci, cd in enumerate(coins):
                if ci in pos or not cd.has[b] or not cd.signal[b - 1]:
                    continue
                stop = cd.init_stop[b - 1]
                price = cd.o[b] * (1 + slippage)
                if np.isnan(stop) or price <= stop:
                    continue
                per_unit = price - stop
                risk_amt = prev_eq * risk * scale
                if heat_cap is not None:
                    open_risk = sum(max(0.0, p["qty"] * (p["entry"] - p["stop"])) for p in pos.values())
                    risk_amt = min(risk_amt, prev_eq * heat_cap - open_risk)
                    if risk_amt <= prev_eq * risk * scale * 0.25:
                        continue
                used = sum(p["qty"] * last_c[j] for j, p in pos.items())
                qty = min(risk_amt / per_unit, max(prev_eq * max_gross - used, 0.0) / price)
                if qty * price < prev_eq * 0.01:
                    continue
                pos[ci] = {"entry": price, "qty": qty, "q0": qty, "stop": stop, "bar": b, "risk_amt": qty * per_unit,
                           "r_unit": per_unit, "done": 0, "pnl": 0.0}
                if not check_stop(ci, b, entry_bar=True):
                    check_targets(ci, b)
        for ci in list(pos):
            p, cd = pos[ci], coins[ci]
            if not cd.has[b] or p["bar"] == b:
                continue
            if not check_stop(ci, b, entry_bar=False):
                check_targets(ci, b)
        for ci, cd in enumerate(coins):
            if cd.has[b]:
                last_c[ci] = cd.c[b]
            if ci in pos and cd.has[b] and not np.isnan(cd.trail[b]):
                pos[ci]["stop"] = max(pos[ci]["stop"], cd.trail[b])
        eq = cash + sum(p["qty"] * (last_c[ci] - p["entry"]) for ci, p in pos.items())
        eq_curve[b] = eq
        prev_eq = eq
    for ci in list(pos):
        close(ci, last_c[ci], n - 1, "end")
    eq_curve[-1] = cash
    return pd.Series(eq_curve, index=idx), pd.DataFrame(trades)


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def run(interval: str = "4h", risk: float = 0.01, heat: float = 0.06, log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    bear = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None)
        if bear is None:
            bear = regimes(idx, interval)["sma100"]
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
        for name, (tg, be) in PLANS.items():
            eq, t = run_exit(idx, coins, tg, be, risk=risk, heat_cap=heat, risk_scale=scale, exit_all=flip)
            rets.setdefault(name, []).append(eq.pct_change().fillna(0.0))
            if len(t):
                trades.setdefault(name, []).append(t[t["reason"] != "end"])
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    btc = btc_daily_full()["close"].loc["2018-01-01":]
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    first = next(iter(blend.values()))
    L = ["# 분할 청산 시험 (워뇨띠 아이디어 3번)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M} / 기간 {first.index[0].date()} ~ {first.index[-1].date()} / 최근 구간 {RECENT}~",
         "- 진입·손절·추적 손절·하락장 스위치는 지금 운용안과 동일. 12개 설정 나눠 운용, 거래당 위험 1%, 수수료·슬리피지 포함",
         "- R = 손절 폭. 2R 목표 = 손절 폭의 2배만큼 오른 가격 / 본전 손절 = 손절가를 산 가격으로 올림", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연 수익률 | 최대 낙폭 | 수익÷낙폭 | 최근 연 수익률 | 최근 최대 낙폭 | 승률 | 거래당 평균 | 본전 이상으로 끝난 거래 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, eq in blend.items():
        m, mr = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        t = T[name]
        L.append(f"| {name} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(mr['CAGR'])} | {_p(mr['MDD'])} | "
                 f"{(t['R'] > 0).mean() * 100:.0f}% | {t['R'].mean():+.3f}R | {(t['R'] > -0.05).mean() * 100:.0f}% |")

    yr = pd.DataFrame({n: pf.yearly_returns(e) for n, e in blend.items()})
    yr["BTC 보유"] = pf.yearly_returns(btc)
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    L += ["", "## 3. 거래 결과 분포 (12개 설정 합계)", "",
          "| 방식 | 거래 수 | 이긴 평균 | 진 평균 | 10R 넘은 거래 | 가장 큰 거래 | 상위 5% 거래가 만든 몫 |", "|---|---|---|---|---|---|---|"]
    for name, t in T.items():
        w, l_ = t[t["R"] > 0], t[t["R"] <= 0]
        top = t["R"].sort_values(ascending=False)
        share = top.head(max(1, len(t) // 20)).sum() / t["R"].sum() if t["R"].sum() > 0 else np.nan
        L.append(f"| {name} | {len(t):,} | {w['R'].mean():.2f}R | {l_['R'].mean():.2f}R | {(t['R'] >= 10).sum()} | "
                 f"{t['R'].max():.1f}R | {_p(share)} |")
    path = REPORT_DIR / f"partial_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
