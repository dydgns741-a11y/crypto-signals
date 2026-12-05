"""하락장 방어 시험.

질문: "비트코인 일봉 추세가 꺾였을 때 신규 진입을 멈추거나 위험을 줄이면 2022·2025 같은 손실이 줄어드나?"

운용 기준: 12개 설정(스윙 봉 수 × 큰 시간봉 스윙 봉 수)에 자금을 똑같이 나눠 동시 운용.
방어 방식마다 12개 설정을 모두 다시 돌려 비교한다.
하락장 판단은 '이미 마감된 BTC 일봉'만 사용 (4시간봉 종가 시점에 알 수 있는 정보).
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, structure as stc
from . import portfolio as pf
from .portfolio_study import COINS
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RECENT = "2024-04-01"


def btc_daily_full() -> pd.DataFrame:
    """캐시(2018~)에 상장 초기(2017-08~) BTC 일봉을 덧붙여 200일선이 2018년 초부터 계산되게 한다."""
    df = data.load("BTCUSDT", start="2017-01-01", interval="1d")
    if df.index[0] > pd.Timestamp("2017-09-01"):
        old = data.fetch_klines("BTCUSDT", "1d", start="2017-08-01", end=str(df.index[0].date()))
        df = pd.concat([old, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _on_base(idx: pd.DatetimeIndex, daily: pd.Series, base_step, day_step) -> np.ndarray:
    """일봉 값(마감 시각 기준)을 4시간봉 종가 시각에 붙인다."""
    s = pd.Series(daily.to_numpy(), index=daily.index + day_step).dropna()
    left = pd.DataFrame({"t": idx + base_step})
    right = s.rename("v").rename_axis("t").reset_index()
    return pd.merge_asof(left, right, on="t", direction="backward")["v"].to_numpy()


def regimes(idx: pd.DatetimeIndex, interval: str) -> dict[str, np.ndarray]:
    """하락장 여부 (True=하락장). 판단 불가 구간은 False(정상)로 둔다."""
    btc = btc_daily_full()
    bs, ds = data.INTERVALS[interval], data.INTERVALS["1d"]
    out = {}
    for n in (50, 100, 200):
        below = (btc["close"] < btc["close"].rolling(n).mean()).where(btc["close"].rolling(n).count() == n)
        v = _on_base(idx, below.astype(float), bs, ds)
        out[f"sma{n}"] = np.nan_to_num(v, nan=0.0) > 0.5
    lv = stc.swing_levels(btc, 3)
    st = pd.Series(stc.trend_state(btc, lv), index=btc.index).astype(float)
    out["struct"] = np.nan_to_num(_on_base(idx, st, bs, ds), nan=0.0) < 0
    return out


def variants(reg: dict[str, np.ndarray]) -> dict[str, dict]:
    ones = np.ones(len(reg["sma200"]))
    return {
        "방어 없음": {},
        "BTC 50일선 아래면 신규 진입 중지": {"risk_scale": np.where(reg["sma50"], 0.0, ones)},
        "BTC 100일선 아래면 신규 진입 중지": {"risk_scale": np.where(reg["sma100"], 0.0, ones)},
        "BTC 200일선 아래면 신규 진입 중지": {"risk_scale": np.where(reg["sma200"], 0.0, ones)},
        "BTC 일봉 하락 추세면 신규 진입 중지": {"risk_scale": np.where(reg["struct"], 0.0, ones)},
        "BTC 200일선 아래면 위험 절반": {"risk_scale": np.where(reg["sma200"], 0.5, ones)},
        "BTC 100일선 아래면 신규 중지 + 보유 전부 청산": {
            "risk_scale": np.where(reg["sma100"], 0.0, ones),
            "exit_all": reg["sma100"] & ~np.r_[False, reg["sma100"][:-1]]},  # 하락장 진입 순간에만 청산
    }


def _p(v):
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _n(v, d=2):
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def run(interval: str = "4h", risk: float = 0.01, heat: float = 0.06, log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    rets: dict[str, list[pd.Series]] = {}
    single: dict[str, pd.Series] = {}
    trades_n: dict[str, int] = {}
    vnames, reg = None, None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None)
        if reg is None:
            reg = regimes(idx, interval)
            vs = variants(reg)
            vnames = list(vs)
        for name, kw in vs.items():
            res = pf.run(idx, coins, risk=risk, heat_cap=heat, **kw)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            trades_n[name] = trades_n.get(name, 0) + len(res.trades)
            if (k, hk) == (5, 3):
                single[name] = res.equity
        log(f"  설정 k={k}, 큰봉 k={hk} 완료 (방어 방식 {len(vs)}개)")

    blend = {n: (1 + pd.concat(rets[n], axis=1).mean(axis=1)).cumprod() for n in vnames}
    share = {n: float(reg[key].mean()) for n, key in
             [("sma50", "sma50"), ("sma100", "sma100"), ("sma200", "sma200"), ("struct", "struct")]}

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    rows = []
    for n in vnames:
        eq = blend[n]
        m, r = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        m5 = pf.metrics(single[n], ppy)
        rows.append({"방식": n, **{f"전체_{c}": m[c] for c in ("총수익률", "CAGR", "MDD", "CAGR/MDD", "Sharpe")},
                     "최근_CAGR": r["CAGR"], "최근_MDD": r["MDD"], "k5_CAGR": m5["CAGR"], "k5_MDD": m5["MDD"],
                     "평균거래수": trades_n[n] / len(KS) / len(HTF_KS)})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(REPORT_DIR / f"defense_{stamp}.csv", index=False, encoding="utf-8-sig")
    idx0 = blend[vnames[0]].index

    L = ["# 하락장 방어 시험", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 기준 운용: ③ 추세 꺾임 따라가기 + 큰 시간봉 추세 필터, {interval}, 코인 {len(COINS)}개 한 계좌, "
         f"12개 설정에 자금을 똑같이 나눠 동시 운용",
         f"- 계좌: 거래당 위험 {risk * 100:.0f}%, 총 위험 한도 {heat * 100:.0f}%, 레버리지 없음, 수수료·슬리피지 포함",
         f"- 기간: {idx0[0].date()} ~ {idx0[-1].date()} / 최근 구간: {RECENT} 이후",
         "- 하락장 판단은 마감된 BTC 일봉만 사용 (미래 정보 없음)", "",
         "## 용어", "",
         "- **N일선**: 최근 N일 종가의 평균. BTC 가격이 이 선 아래면 '하락장'으로 봄. 50일선은 민감(자주 바뀜), 200일선은 둔감",
         "- **일봉 하락 추세**: BTC 일봉에서 직전 저점(스윙 저점, 좌우 3일)을 깨고 내려간 상태 (구조가 하락으로 바뀜)",
         "- **신규 진입 중지**: 하락장 동안 새로 사지 않음. 이미 산 코인은 원래 손절 규칙대로 둠",
         "- **보유 전부 청산**: 하락장으로 바뀌는 순간 들고 있던 코인도 다 팖", "",
         "## 하락장으로 판단된 기간 비율", "",
         f"- 50일선 아래: {_p(share['sma50'])} / 100일선 아래: {_p(share['sma100'])} / "
         f"200일선 아래: {_p(share['sma200'])} / 일봉 하락 추세: {_p(share['struct'])}", "",
         "## 1. 성과 비교 (12개 설정 나눠 운용)", "",
         "| 방식 | 총수익률 | 연평균 | 최대 낙폭 | 연평균/낙폭 | Sharpe | 최근 연평균 | 최근 최대 낙폭 | 설정당 거래수 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in tbl.iterrows():
        L.append(f"| {r['방식']} | {_p(r['전체_총수익률'])} | {_p(r['전체_CAGR'])} | {_p(r['전체_MDD'])} | "
                 f"{_n(r['전체_CAGR/MDD'])} | {_n(r['전체_Sharpe'])} | {_p(r['최근_CAGR'])} | {_p(r['최근_MDD'])} | "
                 f"{r['평균거래수']:.0f} |")

    yr = pd.DataFrame({n: pf.yearly_returns(blend[n]) for n in vnames})
    L += ["", "## 2. 연도별 수익률 (12개 설정 나눠 운용)", "",
          "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")
    yr_btc = pf.yearly_returns(btc_daily_full()["close"].loc["2018-01-01":])
    L +=["", "BTC 보유 연도별 수익률(참고): " + ", ".join(f"{y} {_p(v)}" for y, v in yr_btc.items())]

    L += ["", "## 3. 참고: 기존 단일 설정(스윙 5봉 / 큰 시간봉 3봉)에 같은 방어를 붙였을 때", "",
          "| 방식 | 연평균 | 최대 낙폭 |", "|---|---|---|"]
    for _, r in tbl.iterrows():
        L.append(f"| {r['방식']} | {_p(r['k5_CAGR'])} | {_p(r['k5_MDD'])} |")

    path = REPORT_DIR / f"defense_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot(blend, stamp, interval)
    return path


def _plot(curves: dict, stamp: str, interval: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.5]})
    for name, eq in curves.items():
        lw = 1.6 if name == "방어 없음" else 1.0
        ax.plot(eq.index, eq, lw=lw, label=name)
        ax_dd.plot(eq.index, (eq / eq.cummax() - 1) * 100, lw=0.8, label=name)
    ax.set_yscale("log")
    ax.set_title(f"하락장 방어 비교 ({interval}, 12개 설정 나눠 운용) — 자산 곡선 (로그, 시작=1)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"defense_{interval}_{stamp}.png", dpi=120)
    plt.close(fig)
