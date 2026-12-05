"""지정가 분할 진입 시험 — 워뇨띠 분석 아이디어 2번.

질문: "돌파 신호가 나면 바로 시장가로 사는 대신, 살짝 눌릴 때 지정가로 (나눠) 사면 나아지나?"

신호는 지금 운용안과 똑같음 (4시간봉 종가가 직전 꼭지를 뚫음, 일봉 상승 추세, BTC 100일선 하락장 스위치).
진입 방식만 바꿈:
  - 시장가     : 다음 봉 시가에 바로 매수 (지금 방식)
  - 꼭지 지정가 : 방금 뚫은 직전 꼭지 가격까지 되돌아오면 매수 ('돌파 후 되돌림 확인' 매수)
  - 중간 지정가 : 신호 봉 종가와 직전 꼭지의 중간 가격
  - 지정가는 N봉 동안만 유효, 그때까지 안 내려오면 못 삼(놓침)
수량: 각 묶음(트랜치)마다 '그 가격에서 손절까지'를 기준으로 위험 1% × 비중 → 전부 체결되면 정확히 1% 위험.
      싸게 살수록 손절까지 거리가 짧아져 같은 위험으로 더 많이 삼 (이게 지정가의 장점).
체결 규칙: 지정가는 시가가 이미 그 아래면 시가에, 아니면 저가가 닿으면 지정가에 체결 (슬리피지 없음).
           체결된 봉에 손절가도 닿으면 그 봉에서 바로 손절 (불리한 쪽으로 가정).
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

PLANS: dict[str, tuple[list[tuple[float, str]], int]] = {
    "① 시장가 (지금 방식)": ([(1.0, "market")], 6),
    "② 꼭지 지정가, 1일 유효": ([(1.0, "level")], 6),
    "③ 꼭지 지정가, 3일 유효": ([(1.0, "level")], 18),
    "④ 중간 지정가, 1일 유효": ([(1.0, "mid")], 6),
    "⑤ 반 시장가 + 반 꼭지 지정가(1일)": ([(0.5, "market"), (0.5, "level")], 6),
    "⑥ 반 시장가 + 반 꼭지 지정가(3일)": ([(0.5, "market"), (0.5, "level")], 18),
    "⑦ 1/3씩 시장가·중간·꼭지 (1일)": ([(1 / 3, "market"), (1 / 3, "mid"), (1 / 3, "level")], 6),
}


def run_entry(idx: pd.DatetimeIndex, coins: list[pf.CoinData], plan: list[tuple[float, str]], valid: int,
              risk: float = 0.01, heat_cap: float = 0.06, max_gross: float = 1.0, fee: float = 0.001,
              slippage: float = 0.0005, risk_scale: np.ndarray | None = None,
              exit_all: np.ndarray | None = None) -> tuple[pd.Series, pd.DataFrame, dict]:
    n = len(idx)
    cash = 1.0
    pos: dict[int, dict] = {}
    orders: dict[int, list[dict]] = {}   # 코인 → 대기 중 지정가 묶음
    last_c = np.full(len(coins), np.nan)
    eq_curve = np.empty(n)
    prev_eq = 1.0
    trades = []
    stat = {"signals": 0, "tranches": 0, "filled": 0, "missed_signals": 0}

    def close(ci, price, b, reason):
        nonlocal cash
        p = pos.pop(ci)
        orders.pop(ci, None)
        pnl = p["qty"] * price - p["cost"] - p["qty"] * price * fee - p["fee_in"]
        cash += pnl
        trades.append({"coin": coins[ci].sym, "entry_time": idx[p["bar"]], "exit_time": idx[b],
                       "entry": p["cost"] / p["qty"], "exit": price, "pnl": pnl, "fill_share": p["w"],
                       "R": pnl / p["risk_amt"] if p["risk_amt"] > 0 else np.nan, "reason": reason})

    def fill(ci, b, price, w, stop):
        """묶음 하나 체결 시도. 성공하면 True."""
        per_unit = price - stop
        if per_unit <= 0:
            return False
        risk_amt = prev_eq * risk * w
        floor = prev_eq * risk * w * 0.25
        if heat_cap is not None:
            open_risk = sum(max(0.0, p["qty"] * (p["avg_risk_px"] - p["stop"])) for p in pos.values())
            risk_amt = min(risk_amt, prev_eq * heat_cap - open_risk)
            if risk_amt <= floor:
                return False
        used = sum(p["qty"] * last_c[j] for j, p in pos.items())
        qty = min(risk_amt / per_unit, max(prev_eq * max_gross - used, 0.0) / price)
        if qty * price < prev_eq * 0.01 * w:
            return False
        if ci in pos:
            p = pos[ci]
            p["qty"] += qty
            p["cost"] += qty * price
            p["fee_in"] += qty * price * fee
            p["risk_amt"] += qty * per_unit
            p["w"] += w
            p["avg_risk_px"] = p["cost"] / p["qty"]
        else:
            pos[ci] = {"qty": qty, "cost": qty * price, "fee_in": qty * price * fee, "stop": stop, "bar": b,
                       "risk_amt": qty * per_unit, "w": w, "avg_risk_px": price}
        return True

    for b in range(n):
        if b > 0 and exit_all is not None and exit_all[b - 1]:
            for ci in list(pos):
                if coins[ci].has[b]:
                    close(ci, coins[ci].o[b] * (1 - slippage), b, "regime")
            orders.clear()
        scale = 1.0 if (b == 0 or risk_scale is None) else float(risk_scale[b - 1])
        if scale <= 0:
            stat["missed_signals"] += sum(1 for bk in orders.values() if not bk["filled"])
            orders.clear()
        # 1) 새 신호 → 묶음 만들기
        if b > 0 and scale > 0:
            for ci, cd in enumerate(coins):
                if ci in pos or ci in orders or not cd.has[b] or not cd.signal[b - 1]:
                    continue
                stop, lvl, sc = cd.init_stop[b - 1], cd.level[b - 1], cd.c[b - 1]
                if np.isnan(stop):
                    continue
                stat["signals"] += 1
                od = []
                for w, kind in plan:
                    px = {"market": np.nan, "level": lvl, "mid": (lvl + sc) / 2}[kind]
                    od.append({"w": w * scale, "kind": kind, "px": px, "until": b - 1 + valid, "stop": stop})
                stat["tranches"] += len(od)
                orders[ci] = {"od": od, "filled": False}
        # 2) 묶음 체결 (체결 직후 같은 봉 손절 확인)
        for ci in list(orders):
            cd = coins[ci]
            if not cd.has[b]:
                continue
            book = orders[ci]
            remain = []
            stopped = False
            for od in book["od"]:
                if stopped:
                    break
                stop = pos[ci]["stop"] if ci in pos else od["stop"]
                if od["kind"] == "market":
                    price = cd.o[b] * (1 + slippage)
                elif b > od["until"] or od["px"] <= stop:
                    continue  # 만료 / 손절가 아래 지정가는 취소
                elif cd.o[b] <= od["px"]:
                    price = cd.o[b]
                elif cd.l[b] <= od["px"]:
                    price = od["px"]
                else:
                    remain.append(od)
                    continue
                if fill(ci, b, price, od["w"], stop):
                    stat["filled"] += 1
                    book["filled"] = True
                    if cd.l[b] <= pos[ci]["stop"]:
                        close(ci, pos[ci]["stop"] * (1 - slippage), b, "stop")
                        stopped = True
            if remain and not stopped:
                book["od"] = remain
                orders[ci] = book
            else:
                if not book["filled"]:
                    stat["missed_signals"] += 1
                orders.pop(ci, None)
        # 3) 손절 (체결된 봉 포함, 불리한 쪽 가정)
        for ci in list(pos):
            p, cd = pos[ci], coins[ci]
            if not cd.has[b]:
                continue
            if p["bar"] == b:
                continue  # 진입 봉은 체결 직후 이미 확인
            if cd.o[b] <= p["stop"]:
                close(ci, cd.o[b] * (1 - slippage), b, "stop")
            elif cd.l[b] <= p["stop"]:
                close(ci, p["stop"] * (1 - slippage), b, "stop")
        # 4) 추적 손절·평가
        for ci, cd in enumerate(coins):
            if cd.has[b]:
                last_c[ci] = cd.c[b]
            if ci in pos and cd.has[b] and not np.isnan(cd.trail[b]):
                pos[ci]["stop"] = max(pos[ci]["stop"], cd.trail[b])
        unreal = sum(p["qty"] * last_c[ci] - p["cost"] for ci, p in pos.items())
        eq = cash + unreal  # 수수료는 청산 때 한꺼번에 반영 (기존 엔진과 같게)
        eq_curve[b] = eq
        prev_eq = eq
    for ci in list(pos):
        close(ci, last_c[ci], n - 1, "end")
    eq_curve[-1] = cash
    return pd.Series(eq_curve, index=idx), pd.DataFrame(trades), stat


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def run(interval: str = "4h", risk: float = 0.01, heat: float = 0.06, log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    stats: dict[str, dict] = {}
    bear = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None)
        if bear is None:
            bear = regimes(idx, interval)["sma100"]
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
        for name, (plan, valid) in PLANS.items():
            eq, t, st = run_entry(idx, coins, plan, valid, risk=risk, heat_cap=heat, risk_scale=scale, exit_all=flip)
            rets.setdefault(name, []).append(eq.pct_change().fillna(0.0))
            if len(t):
                trades.setdefault(name, []).append(t[t["reason"] != "end"])
            agg = stats.setdefault(name, {})
            for kk, vv in st.items():
                agg[kk] = agg.get(kk, 0) + vv
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    btc = btc_daily_full()["close"].loc["2018-01-01":]
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    first = next(iter(blend.values()))
    L = ["# 지정가 분할 진입 시험 (워뇨띠 아이디어 2번)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M} / 기간 {first.index[0].date()} ~ {first.index[-1].date()} / 최근 구간 {RECENT}~",
         "- 신호·손절·하락장 스위치는 지금 운용안과 동일, 진입 방식만 다름. 12개 설정 나눠 운용, 거래당 위험 1%",
         "- 수수료 0.1% (지정가도 같게 가정), 시장가만 슬리피지 0.05%",
         "- 꼭지 지정가 = 방금 뚫은 직전 꼭지 가격 / 중간 지정가 = 신호 봉 종가와 직전 꼭지의 중간 / 1일 = 4시간봉 6개", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연 수익률 | 최대 낙폭 | 수익÷낙폭 | 최근 연 수익률 | 최근 최대 낙폭 | 신호 중 체결된 비율 | 놓친 신호 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, eq in blend.items():
        m, mr = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        st = stats[name]
        fill_rate = st["filled"] / st["tranches"] if st["tranches"] else np.nan
        missed = st["missed_signals"] / st["signals"] if st["signals"] else np.nan
        L.append(f"| {name} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(mr['CAGR'])} | {_p(mr['MDD'])} | "
                 f"{_p(fill_rate)} (묶음 기준) | {_p(missed)} |")

    yr = pd.DataFrame({n: pf.yearly_returns(e) for n, e in blend.items()})
    yr["BTC 보유"] = pf.yearly_returns(btc)
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    L += ["", "## 3. 거래 통계 (12개 설정 합계)", "",
          "| 방식 | 거래 수 | 승률 | 이긴 평균 | 진 평균 | 거래당 평균 | 평균 체결 비중 | 진입 봉에 바로 손절 |",
          "|---|---|---|---|---|---|---|---|"]
    for name, t in T.items():
        w, l_ = t[t["R"] > 0], t[t["R"] <= 0]
        same = (t["entry_time"] == t["exit_time"]).mean()
        L.append(f"| {name} | {len(t):,} | {len(w) / len(t) * 100:.0f}% | {w['R'].mean():.2f}R | {l_['R'].mean():.2f}R | "
                 f"{t['R'].mean():+.3f}R | {t['fill_share'].mean() * 100:.0f}% | {same * 100:.1f}% |")
    L += ["", "R = 실제로 체결된 만큼의 위험 대비 배수. '평균 체결 비중' = 계획한 수량 중 실제로 산 비율."]

    path = REPORT_DIR / f"pullback_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot(blend, stamp)
    return path


def _plot(curves: dict, stamp: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.5]})
    for name, eq in curves.items():
        ax.plot(eq.index, eq, lw=1.6 if name.startswith("①") else 1.0, label=name)
        ax_dd.plot(eq.index, (eq / eq.cummax() - 1) * 100, lw=0.8, label=name)
    ax.set_yscale("log")
    ax.set_title("진입 방식 비교 (4h, 12개 설정 나눠 운용) — 자산 곡선 (로그, 시작=1)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"pullback_{stamp}.png", dpi=120)
    plt.close(fig)
