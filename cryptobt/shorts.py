"""하락장 숏(하락 베팅) 시험 — 워뇨띠 분석에서 나온 아이디어 1번.

질문: "BTC가 100일선 아래(하락장)일 때 쉬지 않고, 같은 전략을 거꾸로 써서 숏을 잡으면 나아지나?"

숏 신호 = 차트를 위아래로 뒤집어 ③ 전략을 그대로 적용
  - 진입: 4시간봉 종가가 직전 바닥(스윙 저점)을 깨고 내려가면 → 다음 봉 시가에 숏
  - 손절: 직전 꼭지(스윙 고점). 새 꼭지가 낮아질 때마다 손절을 끌어내림(추적 손절)
  - 큰 시간봉 필터: 일봉도 하락 추세일 때만
계좌 규칙은 롱과 같음 (거래당 위험 1%, 총 위험 한도 6%, 레버리지 없음 = 숏 금액 합계 ≤ 자산)
숏 비용: 수수료·슬리피지(롱과 같음) + 펀딩비(무기한 선물에서 숏이 내거나 받는 이자) 가정치
※ 현물로는 숏을 못 함 → 실제로는 선물(무기한 계약)로 해야 함. 가격은 현물 데이터로 근사.
"""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class LSResult:
    equity: pd.Series
    trades: pd.DataFrame


def run_ls(idx: pd.DatetimeIndex, longs: list[pf.CoinData] | None, shorts: list[pf.CoinData] | None,
           long_ok: np.ndarray, short_ok: np.ndarray, exit_long: np.ndarray, exit_short: np.ndarray,
           risk: float = 0.01, heat_cap: float = 0.06, max_gross: float = 1.0, fee: float = 0.001,
           slippage: float = 0.0005, funding_8h: float = 0.0001, bar_hours: float = 4.0,
           short_risk: float | None = None) -> LSResult:
    """롱·숏을 한 계좌에서. 코인당 한 방향 포지션 하나.
    long_ok[b]/short_ok[b]: b봉 종가 시점에 그 방향 신규 진입 허용 (다음 봉 시가 진입)
    exit_long[b]/exit_short[b]: True면 다음 봉 시가에 그 방향 포지션 전부 청산
    funding_8h: 숏이 8시간마다 내는 펀딩비율(양수 = 비용). 롱은 현물 가정이라 0."""
    n = len(idx)
    books = []
    if longs is not None:
        books.append((+1, longs))
    if shorts is not None:
        books.append((-1, shorts))
    ncoin = len((longs or shorts))
    sym = [c.sym for c in (longs or shorts)]
    cash = 1.0
    pos: dict[int, dict] = {}       # 코인 번호 → {side, entry, qty, stop, bar, risk_amt}
    last_c = np.full(ncoin, np.nan)
    eq_curve = np.empty(n)
    prev_eq = 1.0
    trades = []
    fund_per_bar = funding_8h * bar_hours / 8

    def close(ci, price, b, reason):
        nonlocal cash
        p = pos.pop(ci)
        pnl = p["side"] * p["qty"] * (price - p["entry"]) - p["qty"] * (p["entry"] + price) * fee - p["fund"]
        cash += pnl
        trades.append({"coin": sym[ci], "side": p["side"], "entry_time": idx[p["bar"]], "exit_time": idx[b],
                       "entry": p["entry"], "exit": price, "pnl": pnl, "funding": p["fund"],
                       "R": pnl / p["risk_amt"] if p["risk_amt"] > 0 else np.nan, "reason": reason})

    def open_risk():
        return sum(max(0.0, p["side"] * p["qty"] * (p["entry"] - p["stop"])) for p in pos.values())

    for b in range(n):
        # 0) 방향 전환 청산
        if b > 0:
            for ci in list(pos):
                p = pos[ci]
                cd = (longs if p["side"] > 0 else shorts)[ci]
                ex = exit_long if p["side"] > 0 else exit_short
                if ex[b - 1] and cd.has[b]:
                    close(ci, cd.o[b] * (1 - p["side"] * slippage), b, "regime")
        # 1) 신규 진입
        if b > 0:
            for side, coins in books:
                ok = long_ok if side > 0 else short_ok
                if not ok[b - 1]:
                    continue
                for ci, cd in enumerate(coins):
                    if ci in pos or not cd.has[b] or not cd.signal[b - 1]:
                        continue
                    stop = cd.init_stop[b - 1]
                    price = cd.o[b] * (1 + side * slippage)
                    per_unit = side * (price - stop)
                    if np.isnan(stop) or per_unit <= 0:
                        continue
                    r_side = risk if (side > 0 or short_risk is None) else short_risk
                    risk_amt = prev_eq * r_side
                    if heat_cap is not None:
                        risk_amt = min(risk_amt, prev_eq * heat_cap - open_risk())
                        if risk_amt <= prev_eq * r_side * 0.25:
                            continue
                    used = sum(p["qty"] * last_c[j] for j, p in pos.items())
                    qty = min(risk_amt / per_unit, max(prev_eq * max_gross - used, 0.0) / price)
                    if qty * price < prev_eq * 0.01:
                        continue
                    pos[ci] = {"side": side, "entry": price, "qty": qty, "stop": stop, "bar": b,
                               "risk_amt": qty * per_unit, "fund": 0.0}
                    hit = cd.l[b] <= stop if side > 0 else cd.h[b] >= stop
                    if hit:
                        close(ci, stop * (1 - side * slippage), b, "stop")
        # 2) 손절
        for ci in list(pos):
            p = pos[ci]
            cd = (longs if p["side"] > 0 else shorts)[ci]
            if not cd.has[b] or p["bar"] == b:
                continue
            s = p["side"]
            if s * (cd.o[b] - p["stop"]) <= 0:
                close(ci, cd.o[b] * (1 - s * slippage), b, "stop")
            elif (cd.l[b] <= p["stop"]) if s > 0 else (cd.h[b] >= p["stop"]):
                close(ci, p["stop"] * (1 - s * slippage), b, "stop")
        # 3) 추적 손절·펀딩비·평가
        for ci in range(ncoin):
            ref = longs if longs is not None else shorts
            if ref[ci].has[b]:
                last_c[ci] = ref[ci].c[b]
            if ci in pos:
                p = pos[ci]
                cd = (longs if p["side"] > 0 else shorts)[ci]
                if cd.has[b] and not np.isnan(cd.trail[b]):
                    p["stop"] = max(p["stop"], cd.trail[b]) if p["side"] > 0 else min(p["stop"], cd.trail[b])
                if p["side"] < 0 and p["bar"] != b:
                    p["fund"] += p["qty"] * last_c[ci] * fund_per_bar
        unreal = sum(p["side"] * p["qty"] * (last_c[ci] - p["entry"]) - p["fund"] for ci, p in pos.items())
        eq = cash + unreal
        eq_curve[b] = eq
        prev_eq = eq
    for ci in list(pos):
        close(ci, last_c[ci], n - 1, "end")
    eq_curve[-1] = cash
    return LSResult(pd.Series(eq_curve, index=idx), pd.DataFrame(trades))


def variants(bear: np.ndarray, coin_n: int) -> dict[str, dict]:
    bull = ~bear
    to_bear = bear & ~np.r_[False, bear[:-1]]
    to_bull = bull & ~np.r_[False, bull[:-1]]
    no = np.zeros(len(bear), dtype=bool)
    yes = np.ones(len(bear), dtype=bool)
    return {
        "A. 지금 운용안 (상승장 롱, 하락장 쉼)": dict(L=True, S=False, long_ok=bull, short_ok=no,
                                              exit_long=to_bear, exit_short=no),
        "B. 상승장 롱 + 하락장 숏": dict(L=True, S=True, long_ok=bull, short_ok=bear,
                                   exit_long=to_bear, exit_short=to_bull),
        "C. 하락장 숏만 (롱 없음)": dict(L=False, S=True, long_ok=no, short_ok=bear,
                                  exit_long=no, exit_short=to_bull),
        "D. 상승장 롱 + 숏은 언제나": dict(L=True, S=True, long_ok=bull, short_ok=yes,
                                   exit_long=to_bear, exit_short=no),
    }


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def run(interval: str = "4h", risk: float = 0.01, heat: float = 0.06, log=print,
        short_risks: tuple[float, ...] = (0.005, 0.0025)) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    fundings = {"펀딩비 0": 0.0, "펀딩비 기본(0.01%/8시간)": 0.0001, "펀딩비 3배(0.03%/8시간)": 0.0003}
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    bear = None
    for k, hk in product(KS, HTF_KS):
        idx, longs = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None)
        _, shorts = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None, short=True)
        if bear is None:
            bear = regimes(idx, interval)["sma100"]
            vs = variants(bear, len(COINS))
        names = list(vs)
        B, D = names[1], names[3]
        configs = [(n, n, 0.0001, None) for n in names]
        configs += [(f"{B} / {fn}", B, f, None) for fn, f in fundings.items() if f != 0.0001]
        for sr in short_risks:
            for base in (B, D):
                configs.append((f"{base} / 숏 위험 {sr * 100:g}%", base, 0.0001, sr))
            configs.append((f"{B} / 숏 위험 {sr * 100:g}% / 펀딩비 3배", B, 0.0003, sr))
        for key, name, f, sr in configs:
            v = vs[name]
            if True:
                res = run_ls(idx, longs if v["L"] else None, shorts if v["S"] else None,
                             v["long_ok"], v["short_ok"], v["exit_long"], v["exit_short"],
                             risk=risk, heat_cap=heat, funding_8h=f, short_risk=sr)
                rets.setdefault(key, []).append(res.equity.pct_change().fillna(0.0))
                if len(res.trades):
                    trades.setdefault(key, []).append(res.trades[res.trades["reason"] != "end"].assign(setting=f"{k}/{hk}"))
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    btc = btc_daily_full()["close"].loc["2018-01-01":]
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)

    L = ["# 하락장 숏 시험 (워뇨띠 아이디어 1번)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M} / 기간 {blend[next(iter(blend))].index[0].date()} ~ "
         f"{blend[next(iter(blend))].index[-1].date()} / 최근 구간 {RECENT}~",
         f"- 코인 {len(COINS)}개, 4시간봉, 12개 설정 나눠 운용, 거래당 위험 {risk * 100:.0f}%, 총 위험 한도 {heat * 100:.0f}%, "
         "레버리지 없음, 수수료 0.1% + 슬리피지 0.05% (편도)",
         f"- 하락장 = BTC 일봉 종가 < 100일선 (전체 기간의 {bear.mean() * 100:.0f}%)",
         "- 숏 = 차트를 뒤집어 같은 규칙 적용: 직전 바닥 깨면 숏, 직전 꼭지가 손절, 꼭지가 낮아지면 손절도 내림. 일봉도 하락 추세일 때만", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연 수익률 | 최대 낙폭 | 연수익/낙폭 | 최근 연 수익률 | 최근 최대 낙폭 | 2018 | 2022 | 2025 | 2026 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, eq in blend.items():
        m, mr = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        y = pf.yearly_returns(eq)
        L.append(f"| {name} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(mr['CAGR'])} | "
                 f"{_p(mr['MDD'])} | {_p(y.get(2018))} | {_p(y.get(2022))} | {_p(y.get(2025))} | {_p(y.get(2026))} |")

    keep = lambda n: " / " not in n or n.endswith("숏 위험 0.5%")  # noqa: E731
    yr = pd.DataFrame({n: pf.yearly_returns(e) for n, e in blend.items() if keep(n)})
    yr["BTC 보유"] = pf.yearly_returns(btc)
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    L += ["", "## 3. 숏 거래만 따로 보기", "",
          "| 방식 | 숏 거래 수 | 승률 | 이긴 평균 | 진 평균 | 거래당 평균 | 펀딩비 비중 | 평균 보유 |", "|---|---|---|---|---|---|---|---|"]
    for name, t in T.items():
        s = t[t["side"] < 0]
        if s.empty:
            continue
        w, l_ = s[s["R"] > 0], s[s["R"] <= 0]
        days = (s["exit_time"] - s["entry_time"]).dt.total_seconds().mean() / 86400
        gross = (s["pnl"] + s["funding"]).abs().sum()
        L.append(f"| {name} | {len(s):,} | {len(w) / len(s) * 100:.0f}% | {w['R'].mean():.2f}R | {l_['R'].mean():.2f}R | "
                 f"{s['R'].mean():+.3f}R | {s['funding'].sum() / gross * 100:.1f}% | {days:.1f}일 |")

    tb = T.get("B. 상승장 롱 + 하락장 숏")
    if tb is not None:
        s = tb[tb["side"] < 0].copy()
        s["year"] = s["exit_time"].dt.year
        g = s.groupby("year")["R"].agg(["size", "mean", "sum"])
        L += ["", "### B의 숏 거래 연도별 (R 합계는 12로 나눔 = 계좌 1% 단위)", "", "| 연도 | 거래 수 | 거래당 평균 | 합계 |", "|---|---|---|---|"]
        for y, r in g.iterrows():
            L.append(f"| {y} | {int(r['size'])} | {r['mean']:+.3f}R | {r['sum'] / 12:+.1f}R |")
        c = s.groupby("coin")["R"].agg(["size", "mean", "sum"]).sort_values("sum", ascending=False)
        L += ["", "### B의 숏 거래 코인별", "", "| 코인 | 거래 수 | 거래당 평균 | 합계(/12) |", "|---|---|---|---|"]
        for co, r in c.iterrows():
            L.append(f"| {co.replace('USDT', '')} | {int(r['size'])} | {r['mean']:+.3f}R | {r['sum'] / 12:+.1f}R |")

    path = REPORT_DIR / f"shorts_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot({n: e for n, e in blend.items() if keep(n)}, btc, stamp)
    return path


def _plot(curves: dict, btc: pd.Series, stamp: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.5]})
    for name, eq in curves.items():
        ax.plot(eq.index, eq, lw=1.6 if name.startswith(("A", "B")) else 1.0, label=name)
        ax_dd.plot(eq.index, (eq / eq.cummax() - 1) * 100, lw=0.8, label=name)
    ax.set_yscale("log")
    ax.set_title("하락장 숏 비교 (4h, 12개 설정 나눠 운용) — 자산 곡선 (로그, 시작=1)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"shorts_{stamp}.png", dpi=120)
    plt.close(fig)
