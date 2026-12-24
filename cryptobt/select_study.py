"""신호 고르기 시험: ① 강한 코인 우선 ② 거래량 확인.

질문 1: "신호가 겹쳐 다 살 수 없을 때, 최근에 더 많이 오른 코인부터 사면 나아지나?"
  - 우선: 살 순서만 바꿈 (지금은 코인 목록 순서). 총 위험 한도에 걸릴 때만 차이가 남.
  - 상위 절반만: 그 달 매매 대상 중 최근 수익률이 중간값 이상인 코인의 신호만 인정.
질문 2: "추세가 위로 꺾이는 봉의 거래량이 평소보다 많을 때만 사면 가짜 돌파가 걸러지나?"
  - 신호 봉 거래량 ÷ 직전 N봉 평균 거래량 ≥ 기준 배수일 때만 신호 인정.

운용: 실전 운용안과 동일 (매달 거래대금 상위 13개, 12개 설정 나눠 운용, BTC 100일선 스위치).
모든 값은 신호 봉 종가까지의 정보만 사용.
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .defense import regimes
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RECENT = "2024-04-01"
N_COINS = 13
MOM_DAYS = (30, 60, 90)
VOL_RULES = ((20, 1.0), (20, 1.5), (20, 2.0), (50, 1.5))


def momentum(coins: list[pf.CoinData], masks: list[np.ndarray], bars: int) -> tuple[np.ndarray, np.ndarray]:
    """(우선순위 행렬, 상위 절반 여부). 최근 bars 봉 수익률. 그 달 대상이 아닌 코인은 비교에서 제외."""
    n = len(coins[0].c)
    M = np.full((len(coins), n), np.nan)
    for i, cd in enumerate(coins):
        c = np.where(cd.has, cd.c, np.nan)
        c = pd.Series(c).ffill().to_numpy()
        M[i, bars:] = c[bars:] / c[:-bars] - 1
        M[i, ~masks[i]] = np.nan
    with np.errstate(all="ignore"):
        med = np.nanmedian(M, axis=0)
    top = M >= med  # NaN 은 False
    return np.nan_to_num(M, nan=-np.inf), top


def volume_ok(vol: np.ndarray, has: np.ndarray, n: int, mult: float) -> np.ndarray:
    """신호 봉 거래량이 직전 n봉 평균의 mult배 이상인지 (그 코인의 실제 봉만 셈)."""
    out = np.zeros(len(vol), dtype=bool)
    v = pd.Series(vol[has])
    avg = v.rolling(n).mean().shift(1)
    out[has] = (v >= mult * avg).fillna(False).to_numpy()
    return out


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def run(interval: str = "4h", log=print) -> Path:
    from . import universe as uv
    ppy = data.PERIODS_PER_YEAR[interval]
    per_day = int(pd.Timedelta(days=1) / data.INTERVALS[interval])
    syms, allowed, _ = uv.plan(N_COINS, interval, log=log)
    t_cut = pd.Timestamp.now(tz="UTC").tz_localize(None)

    def frozen(sym, start="2017-01-01", end=None, refresh=False, interval="1d"):
        df = uv.load_any(sym, start=start, end=end, refresh=refresh, interval=interval)
        return df[df.index + data.INTERVALS[interval] <= t_cut]

    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    scale = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(syms, interval, k=k, htf_k=hk, log=lambda *_: None, loader=frozen)
        if scale is None:
            bear = regimes(idx, interval)["sma100"]
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
            mon = idx.to_period("M").to_timestamp()
            masks = [np.asarray(mon.isin(list(allowed[cd.sym]))) for cd in coins]
            prio, top = {}, {}
            for d in MOM_DAYS:
                prio[d], top[d] = momentum(coins, masks, d * per_day)
            vols = [frozen(cd.sym, start="2018-01-01", interval=interval)["volume"].reindex(idx).to_numpy()
                    for cd in coins]
            vok = {r: [volume_ok(np.nan_to_num(vols[i]), cd.has, *r) for i, cd in enumerate(coins)]
                   for r in VOL_RULES}
        base = [cd.signal & masks[i] for i, cd in enumerate(coins)]

        def go(name, sig=None, priority=None):
            for i, cd in enumerate(coins):
                cd.signal = base[i] if sig is None else base[i] & sig[i]
            res = pf.run(idx, coins, risk=0.01, heat_cap=0.06, risk_scale=scale, exit_all=flip, priority=priority)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            if len(res.trades):
                trades.setdefault(name, []).append(res.trades[res.trades["reason"] != "end"])

        go("기준 (지금 규칙)")
        for d in MOM_DAYS:
            go(f"강한 코인 우선 ({d}일 수익률)", priority=prio[d])
        for d in MOM_DAYS:
            go(f"강한 상위 절반만 ({d}일 수익률)", sig=top[d])
        for r in VOL_RULES:
            go(f"거래량 {r[1]:.1f}배 이상 (직전 {r[0]}봉 평균 대비)", sig=vok[r])
        go("상위 절반(60일) + 거래량 1.5배(20봉)", sig=[top[60][i] & vok[(20, 1.5)][i] for i in range(len(coins))])
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    idx0 = blend[next(iter(blend))].index
    L = ["# 신호 고르기 시험: 강한 코인 우선 / 거래량 확인", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 운용: 매달 거래대금 상위 {N_COINS}개, {interval}, 12개 설정 나눠 운용, 거래당 위험 1%, 총 위험 한도 6%, "
         "BTC 100일선 스위치",
         f"- 기간: {idx0[0].date()} ~ {idx0[-1].date()} / 최근 구간: {RECENT} 이후", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연평균 | 최대 낙폭 | 연평균/낙폭 | 최근 연평균 | 최근 최대 낙폭 | 거래 수(12설정 합) | 거래 평균 R | 승률 |",
         "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for n, eq in blend.items():
        m, r = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        t = T[n]
        rows.append({"방식": n, "CAGR": m["CAGR"], "MDD": m["MDD"], "ratio": m["CAGR/MDD"], "최근_CAGR": r["CAGR"],
                     "최근_MDD": r["MDD"], "거래수": len(t), "평균R": t["R"].mean(), "승률": (t["R"] > 0).mean()})
        L.append(f"| {n} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(r['CAGR'])} | {_p(r['MDD'])} | "
                 f"{len(t):,} | {t['R'].mean():+.2f} | {_p((t['R'] > 0).mean())} |")
    pd.DataFrame(rows).to_csv(REPORT_DIR / f"select_{stamp}.csv", index=False, encoding="utf-8-sig")

    yr = pd.DataFrame({n: pf.yearly_returns(eq) for n, eq in blend.items()})
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    path = REPORT_DIR / f"select_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


RISK_PLANS = (  # (이름, 거래량 규칙 또는 None, 거래당 위험, 총 위험 한도)
    ("지금 규칙 · 위험 1% / 한도 6%", None, 0.01, 0.06),
    ("지금 규칙 · 위험 1.5% / 한도 9%", None, 0.015, 0.09),
    ("지금 규칙 · 위험 2% / 한도 12%", None, 0.02, 0.12),
    ("거래량 1.5배(20봉) · 위험 1% / 한도 6%", (20, 1.5), 0.01, 0.06),
    ("거래량 1.5배(20봉) · 위험 1.25% / 한도 7.5%", (20, 1.5), 0.0125, 0.075),
    ("거래량 1.5배(20봉) · 위험 1.5% / 한도 9%", (20, 1.5), 0.015, 0.09),
    ("거래량 1.5배(20봉) · 위험 2% / 한도 12%", (20, 1.5), 0.02, 0.12),
    ("거래량 1.5배(20봉) · 위험 1.5% / 한도 6%", (20, 1.5), 0.015, 0.06),
    ("거래량 1.25배(20봉) · 위험 1.5% / 한도 9%", (20, 1.25), 0.015, 0.09),
    ("거래량 1.5배(50봉) · 위험 1.5% / 한도 9%", (50, 1.5), 0.015, 0.09),
)


def run_risk(interval: str = "4h", log=print) -> Path:
    """거래량 확인 규칙에서 거래당 위험을 높이면 같은 낙폭에서 수익이 더 나오는지 비교."""
    from . import universe as uv
    ppy = data.PERIODS_PER_YEAR[interval]
    syms, allowed, _ = uv.plan(N_COINS, interval, log=log)
    t_cut = pd.Timestamp.now(tz="UTC").tz_localize(None)

    def frozen(sym, start="2017-01-01", end=None, refresh=False, interval="1d"):
        df = uv.load_any(sym, start=start, end=end, refresh=refresh, interval=interval)
        return df[df.index + data.INTERVALS[interval] <= t_cut]

    rules = sorted({p[1] for p in RISK_PLANS if p[1]})
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    gross: dict[str, list] = {}
    scale = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(syms, interval, k=k, htf_k=hk, log=lambda *_: None, loader=frozen)
        if scale is None:
            bear = regimes(idx, interval)["sma100"]
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
            mon = idx.to_period("M").to_timestamp()
            masks = [np.asarray(mon.isin(list(allowed[cd.sym]))) for cd in coins]
            vols = [frozen(cd.sym, start="2018-01-01", interval=interval)["volume"].reindex(idx).to_numpy()
                    for cd in coins]
            vok = {r: [volume_ok(np.nan_to_num(vols[i]), cd.has, *r) for i, cd in enumerate(coins)] for r in rules}
        base = [cd.signal & masks[i] for i, cd in enumerate(coins)]
        for name, rule, risk, heat in RISK_PLANS:
            for i, cd in enumerate(coins):
                cd.signal = base[i] if rule is None else base[i] & vok[rule][i]
            res = pf.run(idx, coins, risk=risk, heat_cap=heat, risk_scale=scale, exit_all=flip)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            gross.setdefault(name, []).append(res.gross)
            if len(res.trades):
                trades.setdefault(name, []).append(res.trades[res.trades["reason"] != "end"])
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    idx0 = blend[next(iter(blend))].index
    L = ["# 거래량 확인 규칙 × 거래당 위험 비교", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 운용: 매달 거래대금 상위 {N_COINS}개, {interval}, 12개 설정 나눠 운용, BTC 100일선 스위치, 레버리지 없음",
         f"- 기간: {idx0[0].date()} ~ {idx0[-1].date()} / 최근 구간: {RECENT} 이후", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연평균 | 최대 낙폭 | 연평균/낙폭 | Sharpe | 최근 연평균 | 최근 최대 낙폭 | 거래 수 | 거래 평균 R | 평균 투자 비중 | 가장 나쁜 해 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    yr = pd.DataFrame({n: pf.yearly_returns(eq) for n, eq in blend.items()})
    for n, eq in blend.items():
        m, r = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        t = pd.concat(trades[n], ignore_index=True)
        g = float(pd.concat(gross[n], axis=1).mean(axis=1).mean())
        L.append(f"| {n} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {m['Sharpe']:.2f} | {_p(r['CAGR'])} | "
                 f"{_p(r['MDD'])} | {len(t):,} | {t['R'].mean():+.2f} | {_p(g)} | {_p(yr[n].min())} |")
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")
    path = REPORT_DIR / f"select_risk_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
