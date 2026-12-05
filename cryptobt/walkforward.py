"""구간별 설정 고르기 검증 (워크포워드).

질문: "그 시점까지의 과거 데이터만 보고 설정을 골랐다면, 다음 구간에서도 돈을 벌었을까?"

방법
  1. 후보 설정 12개(스윙 판정 봉 수 k × 큰 시간봉 스윙 봉 수 htf_k)로 포트폴리오를 전 기간 돌려 둔다.
  2. 6개월마다 멈춰서, 그 시점 이전 데이터로만 점수(CAGR/MDD 또는 Sharpe)를 매겨 1등 설정을 고른다.
  3. 다음 6개월은 고른 설정의 성과만 이어 붙인다. → 미래를 모르고 고른 '실전 같은' 자산 곡선.
  비교: 처음부터 k=5 고정 / 12개 설정에 자금을 똑같이 나눠 동시 운용(고르지 않기).
"""
from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .portfolio_study import COINS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
KS = (3, 5, 8, 13)
HTF_KS = (2, 3, 5)
BASE = (5, 3)


def _score(eq: pd.Series, ppy: int, metric: str) -> float:
    if len(eq) < ppy // 2:
        return np.nan
    m = pf.metrics(eq / eq.iloc[0], ppy)
    v = m["CAGR/MDD"] if metric == "calmar" else m["Sharpe"]
    return -np.inf if pd.isna(v) else v


def _p(v):
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _n(v, d=2):
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def run(interval: str = "4h", risk: float = 0.01, heat: float = 0.06, first_test: str = "2020-01-01",
        step_months: int = 6, log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]

    # 1) 후보 설정별 전 기간 자산 곡선
    eqs = {}
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(COINS, interval, k=k, htf_k=hk, log=lambda *_: None)
        eqs[(k, hk)] = pf.run(idx, coins, risk=risk, heat_cap=heat).equity
        log(f"  설정 k={k}, 큰봉 k={hk} 완료")
    E = pd.DataFrame(eqs)
    R = E.pct_change().fillna(0.0)

    # 2) 6개월 단위 검증 구간
    starts = pd.date_range(first_test, E.index[-1], freq=f"{step_months}MS")
    bounds = list(starts) + [E.index[-1] + pd.Timedelta(seconds=1)]

    rules = {"전체 과거 · CAGR/MDD": (None, "calmar"), "전체 과거 · Sharpe": (None, "sharpe"),
             "최근 2년 · CAGR/MDD": (2, "calmar"), "최근 2년 · Sharpe": (2, "sharpe")}
    oos_ret = {name: pd.Series(0.0, index=E.index) for name in rules}
    picks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        test = (E.index >= a) & (E.index < b)
        if not test.any():
            continue
        win = {"구간": f"{a:%Y-%m}"}
        # 이번 구간 각 설정의 실제 성과 (순위 계산용)
        seg = (1 + R[test]).prod() - 1
        for name, (yrs, metric) in rules.items():
            lo = E.index[0] if yrs is None else a - pd.DateOffset(years=yrs)
            train = E[(E.index >= lo) & (E.index < a)]
            scores = {c: _score(train[c], ppy, metric) for c in E.columns}
            best = max(scores, key=lambda c: scores[c])
            oos_ret[name][test] = R.loc[test, best]
            # 고른 설정이 이번 구간 12개 중 몇 등이었나 (1=최고)
            rank = int((seg > seg[best]).sum()) + 1
            win[name] = f"{best[0]}/{best[1]} ({rank}등)"
            win[f"_{name}_rank"] = rank
        win["k=5 고정 순위"] = int((seg > seg[BASE]).sum()) + 1
        win["구간 1등"] = f"{seg.idxmax()[0]}/{seg.idxmax()[1]}"
        win["구간 수익 범위"] = f"{_p(seg.min())} ~ {_p(seg.max())}"
        picks.append(win)
    picks = pd.DataFrame(picks)

    # 3) 검증 기간(first_test 이후) 자산 곡선 비교
    oos = E.index >= pd.Timestamp(first_test)
    curves = {name: (1 + r[oos]).cumprod() for name, r in oos_ret.items()}
    curves["k=5 고정 (기존 설정)"] = (1 + R.loc[oos, BASE]).cumprod()
    curves["12개 설정 똑같이 나눠 운용"] = (1 + R.loc[oos].mean(axis=1)).cumprod()
    each = {c: pf.metrics((1 + R.loc[oos, c]).cumprod(), ppy) for c in E.columns}

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    picks.to_csv(REPORT_DIR / f"walkforward_picks_{stamp}.csv", index=False, encoding="utf-8-sig")

    n_win = len(picks)
    L = ["# 구간별 설정 고르기 검증 (워크포워드)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 전략: ③ 추세 꺾임 따라가기 + 큰 시간봉 추세 필터, {interval}, 코인 {len(COINS)}개 한 계좌",
         f"- 계좌: 거래당 위험 {risk * 100:.0f}%, 총 위험 한도 {heat * 100:.0f}%, 레버리지 없음, 수수료·슬리피지 포함",
         f"- 후보 설정 {len(E.columns)}개: 스윙 판정 봉 수 {list(KS)} × 큰 시간봉 스윙 봉 수 {list(HTF_KS)}",
         f"- 검증: {first_test}부터 {step_months}개월마다 그 이전 데이터로만 설정을 골라 다음 {step_months}개월 운용 "
         f"(총 {n_win}구간)", "",
         "## 읽는 법", "",
         "- **전체 과거**: 2018년부터 그 시점까지 전부 보고 고름 / **최근 2년**: 직전 2년만 보고 고름",
         "- **CAGR/MDD**: 낙폭 대비 수익이 좋은 설정을 고름 / **Sharpe**: 수익의 들쭉날쭉함 대비 수익이 좋은 설정을 고름",
         "- **12개 설정 똑같이 나눠 운용**: 아예 고르지 않고 자금을 12등분해 모든 설정을 동시에 돌림",
         "- 설정 표기 `5/3` = 스윙 판정 5봉 / 큰 시간봉 스윙 3봉", "",
         f"## 1. 검증 기간({first_test} 이후) 성과", "",
         "| 방식 | 총수익률 | 연평균(CAGR) | 최대 낙폭(MDD) | CAGR/MDD | Sharpe | 최근(2024-04~) 연평균 | 최근 최대 낙폭 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, eq in curves.items():
        m = pf.metrics(eq, ppy)
        t = pf.metrics(eq.loc["2024-04-01":], ppy)
        L.append(f"| {name} | {_p(m['총수익률'])} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {_n(m['CAGR/MDD'])} | "
                 f"{_n(m['Sharpe'])} | {_p(t['CAGR'])} | {_p(t['MDD'])} |")

    cagr = pd.Series({c: v["CAGR"] for c, v in each.items()})
    L += ["", "## 2. 후보 설정 12개 각각의 검증 기간 성과 (고르지 않고 하나로 고정했을 때)", "",
          "| 스윙 봉 수 \\ 큰 시간봉 봉 수 | " + " | ".join(str(h) for h in HTF_KS) + " |",
          "|---|" + "---|" * len(HTF_KS)]
    for k in KS:
        L.append(f"| {k} | " + " | ".join(f"{_p(each[(k, h)]['CAGR'])} / {_p(each[(k, h)]['MDD'])}" for h in HTF_KS)
                 + " |")
    L += ["", f"값 = 연평균 / 최대 낙폭. 12개 중 연평균이 플러스인 설정: {(cagr > 0).sum()}개, "
          f"중앙값 {_p(cagr.median())}, 최저 {_p(cagr.min())}, 최고 {_p(cagr.max())}"]

    rank_cols = [c for c in picks.columns if c.endswith("_rank")]
    L += ["", "## 3. 고른 설정이 그 구간에서 실제로 몇 등이었나 (12개 중, 1등이 최고)", "",
          "무작위로 골라도 평균 6.5등입니다. 이보다 꾸준히 좋아야 '과거로 고르는 게 의미 있다'고 볼 수 있습니다.", "",
          "| 방식 | 평균 순위 | 상위 절반(1~6등) 비율 |", "|---|---|---|"]
    for c in rank_cols:
        r = picks[c]
        L.append(f"| {c[1:-5]} | {r.mean():.1f} | {_p((r <= 6).mean())} |")
    r = picks["k=5 고정 순위"]
    L.append(f"| k=5 고정 (기존 설정) | {r.mean():.1f} | {_p((r <= 6).mean())} |")

    show = ["구간"] + list(rules) + ["구간 1등", "구간 수익 범위"]
    L += ["", "## 4. 구간별로 고른 설정", "", "| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    for _, w in picks.iterrows():
        L.append("| " + " | ".join(str(w[c]) for c in show) + " |")

    yr = pd.DataFrame({n: pf.yearly_returns(curves[n]) for n in
                       ["전체 과거 · CAGR/MDD", "k=5 고정 (기존 설정)", "12개 설정 똑같이 나눠 운용"]})
    L += ["", "## 5. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    path = REPORT_DIR / f"walkforward_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot(curves, stamp, interval)
    return path


def _plot(curves: dict, stamp: str, interval: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for name, eq in curves.items():
        bold = name in ("전체 과거 · CAGR/MDD", "k=5 고정 (기존 설정)", "12개 설정 똑같이 나눠 운용")
        ax.plot(eq.index, eq, lw=1.5 if bold else 0.8, alpha=1 if bold else 0.5, label=name)
        if bold:
            ax_dd.plot(eq.index, (eq / eq.cummax() - 1) * 100, lw=0.9, label=name)
    ax.set_yscale("log")
    ax.set_title(f"워크포워드 검증 ({interval}) — 과거로만 설정을 골랐을 때의 자산 곡선 (로그, 시작=1)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.legend(fontsize=8, loc="lower left")
    ax_dd.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"walkforward_{interval}_{stamp}.png", dpi=120)
    plt.close(fig)
