"""과열 경고 시험.

질문: "BTC가 100일 평균보다 너무 높이 올라가 있으면(과열) 새로 사는 금액을 줄이는 게 나은가?"

과열 정도 = BTC 일봉 종가 / N일 평균 - 1 (이미 마감된 일봉만 사용).
과열 정도가 기준을 넘는 동안 신규 매수의 위험을 절반으로 줄이거나(절반) 아예 사지 않는다(중지).
이미 보유한 코인은 건드리지 않는다. 나머지는 실전 운용안과 동일
(매달 거래대금 상위 13개, 신호 봉 거래량 1.5배, 12개 설정, BTC 100일선 하락장 스위치).
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .defense import _on_base, btc_daily_full, regimes
from .reentry import N_COINS, RECENT, _p
from .select_study import volume_ok
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
VOL_RULE = (20, 1.5)
# (평균 일수, 과열 기준, 과열일 때 위험 배수)
PLANS = [(100, x, s) for s in (0.5, 0.0) for x in (0.10, 0.20, 0.30, 0.40, 0.50)] + \
        [(50, x, 0.5) for x in (0.10, 0.20, 0.30)] + [(200, x, 0.5) for x in (0.30, 0.50, 0.80)]
BUCKETS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, np.inf]


def stretch(idx: pd.DatetimeIndex, interval: str, n: int) -> np.ndarray:
    """4시간봉 종가 시점에 알 수 있는 과열 정도 (데이터 부족이면 NaN)."""
    c = btc_daily_full()["close"]
    return np.asarray(_on_base(idx, c / c.rolling(n).mean() - 1, data.INTERVALS[interval], data.INTERVALS["1d"]), dtype=float)


def run(interval: str = "4h", log=print) -> Path:
    from . import universe as uv
    ppy = data.PERIODS_PER_YEAR[interval]
    syms, allowed, _ = uv.plan(N_COINS, interval, log=log)
    t_cut = pd.Timestamp.now(tz="UTC").tz_localize(None)

    def frozen(sym, start="2017-01-01", end=None, refresh=False, interval="1d"):
        df = uv.load_any(sym, start=start, end=end, refresh=refresh, interval=interval)
        return df[df.index + data.INTERVALS[interval] <= t_cut]

    base = "기준 (지금 운용안)"
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    scales = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(syms, interval, k=k, htf_k=hk, log=lambda *_: None, loader=frozen)
        if scales is None:
            bear = regimes(idx, interval)["sma100"]
            flip = bear & ~np.r_[False, bear[:-1]]
            st = {n: stretch(idx, interval, n) for n in (50, 100, 200)}
            scales = {base: np.where(bear, 0.0, 1.0)}
            hot_share = {}
            for n, x, s in PLANS:
                hot = np.nan_to_num(st[n], nan=-1.0) > x
                name = f"{n}일 평균 +{x * 100:.0f}% 넘으면 {'절반' if s else '중지'}"
                scales[name] = np.where(bear, 0.0, np.where(hot, s, 1.0))
                hot_share[name] = float((hot & ~bear).sum() / max((~bear).sum(), 1))
            st_entry = pd.Series(np.r_[np.nan, st[100][:-1]], index=idx)  # 진입 봉 기준: 직전 봉 종가에 알던 값
            mon = idx.to_period("M").to_timestamp()
            masks = {s: np.asarray(mon.isin(list(allowed[s]))) for s in syms}
            vok = {cd.sym: volume_ok(np.nan_to_num(frozen(cd.sym, start="2018-01-01", interval=interval)["volume"]
                                                   .reindex(idx).to_numpy()), cd.has, *VOL_RULE) for cd in coins}
        for cd in coins:
            cd.signal = cd.signal & masks[cd.sym] & vok[cd.sym]
        for name, sc in scales.items():
            res = pf.run(idx, coins, risk=0.01, heat_cap=0.06, risk_scale=sc, exit_all=flip)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            if len(res.trades):
                t = res.trades[res.trades["reason"] != "end"]
                trades.setdefault(name, []).append(
                    t.assign(setting=f"{k}/{hk}", stretch=st_entry.reindex(t["entry_time"]).to_numpy()))
        log(f"  설정 {k}/{hk} 완료 ({len(scales)}개 방식)")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    yr = pd.DataFrame({n: pf.yearly_returns(eq) for n, eq in blend.items()})

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    L = ["# 과열 경고 시험 (BTC가 평균보다 너무 높으면 덜 사기)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 운용: 매달 거래대금 상위 {N_COINS}개, {interval}, 거래량 1.5배, 12개 설정, 거래당 위험 1%, 총 위험 한도 6%, BTC 100일선 스위치",
         f"- 기간: {idx[0].date()} ~ {idx[-1].date()} / 최근 구간: {RECENT} 이후", "",
         "## 1. 성과 비교", "",
         "| 방식 | 정상 국면 중 과열 비율 | 연평균 | 최대 낙폭 | 연평균/낙폭 | Sharpe | 최근 연평균 | 최근 최대 낙폭 | 거래 수 | 가장 나쁜 해 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for n, eq in blend.items():
        m, r = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        rows.append({"방식": n, "과열비율": hot_share.get(n), **{k2: m[k2] for k2 in ("CAGR", "MDD", "CAGR/MDD", "Sharpe")},
                     "최근_CAGR": r["CAGR"], "최근_MDD": r["MDD"], "거래수": len(T[n]), "나쁜해": yr[n].min()})
        L.append(f"| {n} | {_p(hot_share.get(n))} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {m['Sharpe']:.2f} | "
                 f"{_p(r['CAGR'])} | {_p(r['MDD'])} | {len(T[n]):,} | {_p(yr[n].min())} |")
    pd.DataFrame(rows).to_csv(REPORT_DIR / f"overheat_{stamp}.csv", index=False, encoding="utf-8-sig")

    tb = T[base].dropna(subset=["stretch"])
    tb = tb.assign(구간=pd.cut(tb["stretch"], BUCKETS, right=False), 연도=tb["entry_time"].dt.year)
    L += ["", "## 2. 살 때의 과열 정도별 거래 결과 (지금 운용안, 100일 평균 기준)", "",
          "| 살 때 BTC가 100일 평균보다 | 거래 수 | 서로 다른 달 수 | 승률 | 평균 R | 중앙값 R | 합계 R | 합계 R이 플러스인 해 |",
          "|---|---|---|---|---|---|---|---|"]
    for b, g in tb.groupby("구간", observed=True):
        hi = "이상" if np.isinf(b.right) else f"~{b.right * 100:.0f}%"
        y = g.groupby("연도")["R"].sum()
        L.append(f"| +{b.left * 100:.0f}% {hi} | {len(g):,} | {g['entry_time'].dt.to_period('M').nunique()} | {_p((g['R'] > 0).mean())} | "
                 f"{g['R'].mean():+.2f} | {g['R'].median():+.2f} | {g['R'].sum():+.0f} | {int((y > 0).sum())}/{len(y)} |")
    pv = tb.pivot_table(index="연도", columns="구간", values="R", aggfunc="sum", observed=True)
    L += ["", "### 연도별 합계 R", "", "| 연도 | " + " | ".join(f"+{c.left * 100:.0f}%~" for c in pv.columns) + " |",
          "|---|" + "---|" * len(pv.columns)]
    for y, row in pv.iterrows():
        L.append(f"| {y} | " + " | ".join("-" if pd.isna(v) else f"{v:+.0f}" for v in row) + " |")

    L += ["", "## 3. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    path = REPORT_DIR / f"overheat_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
