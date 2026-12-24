"""하락장 중 조기 재진입 시험.

질문: "BTC가 100일선 아래(하락장)여도, 반등이 확인되면 100일선을 기다리지 않고 먼저 사기 시작하는 게 나은가?"

배경: 시황 채널 공부에서 '횡보 구간 윗선(예: 53,620) 위로 일봉이 마감하면 약세가 풀리기 시작한다'는 기준을 봤다.
이를 과거 전체에 적용할 수 있게 일반 규칙으로 바꿔 시험한다.

조기 신호 (모두 '이미 마감된 BTC 일봉'만 사용):
- N일 고점 돌파: 일봉 종가가 직전 N일 최고가 위로 마감하면 켜지고, 직전 N일 최저가 아래로 마감하면 꺼짐
- 50일선 위: 일봉 종가가 50일 평균 위
- 일봉 상승 구조: 직전 고점(좌우 3일)을 넘어 구조가 상승으로 바뀐 상태

운용: 실전 운용안과 동일 (매달 거래대금 상위 13개, 12개 설정 나눠 운용).
하락장이면서 조기 신호가 꺼져 있으면 '차단'(신규 금지). 차단으로 바뀌는 순간 보유 전부 청산.
하락장이지만 조기 신호가 켜져 있으면 위험 배수(절반 또는 전부)로 신규 진입 허용.
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, structure as stc
from . import portfolio as pf
from .defense import _on_base, btc_daily_full
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RECENT = "2024-04-01"
N_COINS = 13


def early_signals(idx: pd.DatetimeIndex, interval: str, ns=(20, 40), others: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(하락장 여부, 조기 신호들). 모두 4시간봉 종가 시점에 알 수 있는 값."""
    btc = btc_daily_full()
    bs, ds = data.INTERVALS[interval], data.INTERVALS["1d"]
    c = btc["close"]

    def on(s: pd.Series) -> np.ndarray:
        return np.nan_to_num(_on_base(idx, s.astype(float), bs, ds), nan=0.0) > 0.5

    bear = on((c < c.rolling(100).mean()).where(c.rolling(100).count() == 100))
    out = {}
    for n in ns:
        up = c > btc["high"].rolling(n).max().shift(1)
        dn = c < btc["low"].rolling(n).min().shift(1)
        st = pd.Series(np.where(up, 1.0, np.where(dn, 0.0, np.nan)), index=btc.index).ffill().fillna(0.0)
        out[f"{n}일 고점 돌파"] = on(st)
    if not others:
        return bear, out
    out["50일선 위"] = on((c > c.rolling(50).mean()).where(c.rolling(50).count() == 50))
    lv = stc.swing_levels(btc, 3)
    out["일봉 상승 구조"] = on(pd.Series(stc.trend_state(btc, lv), index=btc.index) > 0)
    return bear, out


def variants(bear: np.ndarray, early: dict[str, np.ndarray], full: bool = True) -> dict[str, dict]:
    def kw(e: np.ndarray | None, s: float) -> dict:
        blocked = bear if e is None else bear & ~e
        scale = np.where(blocked, 0.0, np.where(bear, s, 1.0))
        return {"risk_scale": scale, "exit_all": blocked & ~np.r_[False, blocked[:-1]]}

    out = {"기준 (100일선만)": kw(None, 0.0)}
    for name, e in early.items():
        out[f"{name} → 위험 절반"] = kw(e, 0.5)
        if full:
            out[f"{name} → 위험 전부"] = kw(e, 1.0)
    return out


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def run(interval: str = "4h", log=print, ns=(20, 40), others: bool = True, full: bool = True) -> Path:
    from . import universe as uv
    ppy = data.PERIODS_PER_YEAR[interval]
    syms, allowed, _ = uv.plan(N_COINS, interval, log=log)
    t_cut = pd.Timestamp.now(tz="UTC").tz_localize(None)

    def frozen(sym, start="2017-01-01", end=None, refresh=False, interval="1d"):
        df = uv.load_any(sym, start=start, end=end, refresh=refresh, interval=interval)
        return df[df.index + data.INTERVALS[interval] <= t_cut]

    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    bear = vs = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(syms, interval, k=k, htf_k=hk, log=lambda *_: None, loader=frozen)
        if bear is None:
            bear, early = early_signals(idx, interval, ns, others)
            vs = variants(bear, early, full)
            mon = idx.to_period("M").to_timestamp()
            masks = {s: np.asarray(mon.isin(list(allowed[s]))) for s in syms}
            bear_s = pd.Series(np.r_[False, bear[:-1]], index=idx)  # 진입 봉 기준: 직전 봉 종가의 하락장 여부
        for cd in coins:
            cd.signal = cd.signal & masks[cd.sym]
        for name, kw in vs.items():
            res = pf.run(idx, coins, risk=0.01, heat_cap=0.06, **kw)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            if len(res.trades):
                t = res.trades[res.trades["reason"] != "end"]
                trades.setdefault(name, []).append(t.assign(in_bear=bear_s.reindex(t["entry_time"]).to_numpy()))
        log(f"  설정 {k}/{hk} 완료 ({len(vs)}개 방식)")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    share = {n: float((bear & e).sum() / max(bear.sum(), 1)) for n, e in early.items()}

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    idx0 = blend[next(iter(blend))].index
    L = ["# 하락장 중 조기 재진입 시험", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 운용: 매달 거래대금 상위 {N_COINS}개, {interval}, 12개 설정 나눠 운용, 거래당 위험 1%, 총 위험 한도 6%",
         f"- 기간: {idx0[0].date()} ~ {idx0[-1].date()} / 최근 구간: {RECENT} 이후",
         f"- 하락장(BTC 100일선 아래) 비율: {_p(float(bear.mean()))}",
         "- 하락장 중 조기 신호가 켜져 있던 비율: " + ", ".join(f"{n} {_p(v)}" for n, v in share.items()), "",
         "## 1. 성과 비교", "",
         "| 방식 | 연평균 | 최대 낙폭 | 연평균/낙폭 | 최근 연평균 | 최근 최대 낙폭 | 하락장 중 진입 수 | 그 거래 평균 R | 그 거래 합계 R |",
         "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for n, eq in blend.items():
        m, r = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        t = T.get(n, pd.DataFrame(columns=["in_bear", "R"]))
        tb = t[t["in_bear"].astype(bool)]
        rows.append({"방식": n, "CAGR": m["CAGR"], "MDD": m["MDD"], "ratio": m["CAGR/MDD"], "최근_CAGR": r["CAGR"],
                     "최근_MDD": r["MDD"], "하락장진입": len(tb), "평균R": tb["R"].mean() if len(tb) else np.nan,
                     "합계R": tb["R"].sum() if len(tb) else 0.0})
        L.append(f"| {n} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(r['CAGR'])} | {_p(r['MDD'])} | "
                 f"{len(tb):,} | {'-' if not len(tb) else format(tb['R'].mean(), '+.2f')} | "
                 f"{tb['R'].sum() if len(tb) else 0:+.0f} |")
    pd.DataFrame(rows).to_csv(REPORT_DIR / f"reentry_{stamp}.csv", index=False, encoding="utf-8-sig")

    yr = pd.DataFrame({n: pf.yearly_returns(eq) for n, eq in blend.items()})
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    L += ["", "## 3. 하락장 중 진입한 거래의 연도별 합계 R", ""]
    yb = pd.DataFrame({n: t[t["in_bear"].astype(bool)].groupby(t["entry_time"].dt.year)["R"].sum()
                       for n, t in T.items() if t["in_bear"].astype(bool).any()}).fillna(0.0)
    if len(yb):
        L += ["| 연도 | " + " | ".join(yb.columns) + " |", "|---|" + "---|" * len(yb.columns)]
        for y, row in yb.iterrows():
            L.append(f"| {y} | " + " | ".join(f"{v:+.0f}" for v in row) + " |")

    path = REPORT_DIR / f"reentry_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
