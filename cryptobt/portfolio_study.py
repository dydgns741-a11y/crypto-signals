"""포트폴리오 시뮬레이션 실행 + 리포트."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .robust import DESIGN_COINS, NEW_COINS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
COINS = DESIGN_COINS + NEW_COINS


def _p(v):
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _n(v, d=2):
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def run(interval: str = "4h", train_ratio: float = 0.7, log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    idx, coins = pf.prepare(COINS, interval, k=5, log=log)
    split = idx[int(len(idx) * train_ratio)]

    ew = pf.equal_weight_hold(idx, coins)
    btc = pd.Series(coins[0].c, index=idx)
    btc = btc / btc.iloc[0]

    # 위험 비율 × 총 위험 한도 조합
    rows, results = [], {}
    for risk in (0.005, 0.01, 0.02):
        for heat in (None, 0.10, 0.06):
            res = pf.run(idx, coins, risk=risk, heat_cap=heat)
            key = (risk, heat)
            results[key] = res
            full = pf.metrics(res.equity, ppy, res.trades)
            test = pf.metrics(res.equity.loc[split:], ppy)
            rows.append({"거래당위험": risk, "총위험한도": heat, **full,
                         "검증_CAGR": test["CAGR"], "검증_MDD": test["MDD"],
                         "평균보유코인": res.n_open.mean(), "최대보유코인": int(res.n_open.max()),
                         "평균투입비중": res.gross.mean(), "최대열린위험": res.heat.max()})
            log(f"  위험 {risk * 100:.1f}% / 한도 {'없음' if heat is None else f'{heat * 100:.0f}%'} 완료")
    grid = pd.DataFrame(rows)

    # 스윙 봉 수 민감도 (거래당 1%, 한도 6%)
    sens = []
    for k in (5, 8, 13):
        i2, c2 = (idx, coins) if k == 5 else pf.prepare(COINS, interval, k=k, log=lambda *_: None)
        r = results[(0.01, 0.06)] if k == 5 else pf.run(i2, c2, risk=0.01, heat_cap=0.06)
        m = pf.metrics(r.equity, ppy, r.trades)
        t = pf.metrics(r.equity.loc[split:], ppy)
        sens.append({"k": k, **m, "검증_CAGR": t["CAGR"], "검증_MDD": t["MDD"]})
    sens = pd.DataFrame(sens)

    bench = {"동일비중 보유 바구니": ew, "BTC 단순 보유": btc}
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    REPORT_DIR.mkdir(exist_ok=True)
    grid.to_csv(REPORT_DIR / f"portfolio_grid_{stamp}.csv", index=False, encoding="utf-8-sig")
    main = results[(0.01, 0.06)]
    main.trades.to_csv(REPORT_DIR / f"portfolio_trades_{stamp}.csv", index=False, encoding="utf-8-sig")

    L = ["# 코인 13개 하나의 계좌 포트폴리오 시뮬레이션", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         f"- 전략: ③ 추세 꺾임 따라가기 + 큰 시간봉(일봉) 추세 필터, {interval}, 스윙 판정 5봉",
         f"- 코인: {', '.join(c.replace('USDT', '') for c in COINS)}",
         f"- 기간: {idx[0].date()} ~ {idx[-1].date()} / 검증 구간: {split.date()} 이후 (뒤 30%)",
         "- 레버리지 없음 (보유 금액 합계 ≤ 자산), 수수료 0.10% + 슬리피지 0.05% (편도)", "",
         "## 용어", "",
         "- **거래당 위험**: 한 번 손절되면 잃는 금액 (자산 대비 %)",
         "- **총 위험 한도**: 보유 중인 모든 코인이 동시에 손절될 때 잃는 금액 합계의 상한. "
         "폭락장에서 한꺼번에 당하는 손실을 막는 장치. 한도가 차면 새 진입을 줄이거나 건너뜀",
         "- **CAGR**: 연평균 수익률 / **MDD**: 최대 낙폭 / **CAGR/MDD**: 낙폭 1당 얻은 연수익 (클수록 효율적)",
         "- **투입 비중**: 자산 중 실제로 코인을 사 둔 비율", "",
         "## 1. 비교 기준", "",
         "| 기준 | 총수익률 | CAGR | MDD | CAGR/MDD | 검증 CAGR | 검증 MDD |", "|---|---|---|---|---|---|---|"]
    for name, eq in bench.items():
        m, t = pf.metrics(eq, ppy), pf.metrics(eq.loc[split:], ppy)
        L.append(f"| {name} | {_p(m['총수익률'])} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {_n(m['CAGR/MDD'])} | "
                 f"{_p(t['CAGR'])} | {_p(t['MDD'])} |")

    L += ["", "## 2. 전략: 거래당 위험 × 총 위험 한도", "",
          "| 거래당 위험 | 총 위험 한도 | 총수익률 | CAGR | MDD | CAGR/MDD | 검증 CAGR | 검증 MDD | 거래수 | 평균R | 평균 보유 코인 | 평균 투입 비중 | 최대 반납 위험* |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in grid.iterrows():
        heat = "없음" if pd.isna(r["총위험한도"]) else _p(r["총위험한도"])
        L.append(f"| {_p(r['거래당위험'])} | {heat} | {_p(r['총수익률'])} | {_p(r['CAGR'])} | {_p(r['MDD'])} | "
                 f"{_n(r['CAGR/MDD'])} | {_p(r['검증_CAGR'])} | {_p(r['검증_MDD'])} | {r['거래수']} | {_n(r['평균R'])} | "
                 f"{_n(r['평균보유코인'], 1)} | {_p(r['평균투입비중'])} | {_p(r['최대열린위험'])} |")

    L += ["", "\\* 최대 반납 위험: 보유 코인이 모두 지금 가격에서 손절가까지 떨어질 때 잃는 금액(쌓인 미실현 이익 포함). "
          "총 위험 한도는 '진입가→손절가' 기준이라 이익이 쌓인 포지션은 한도에 잡히지 않음.",
          "", "## 3. 스윙 판정 봉 수 민감도 (거래당 1%, 총 위험 한도 6%)", "",
          "| 스윙 봉 수 | CAGR | MDD | CAGR/MDD | 검증 CAGR | 검증 MDD | 거래수 | 평균R |", "|---|---|---|---|---|---|---|---|"]
    for _, r in sens.iterrows():
        L.append(f"| {int(r['k'])} | {_p(r['CAGR'])} | {_p(r['MDD'])} | {_n(r['CAGR/MDD'])} | {_p(r['검증_CAGR'])} | "
                 f"{_p(r['검증_MDD'])} | {r['거래수']} | {_n(r['평균R'])} |")

    yr = pd.DataFrame({"전략 (1%, 한도 6%)": pf.yearly_returns(main.equity),
                       "동일비중 보유": pf.yearly_returns(ew), "BTC 보유": pf.yearly_returns(btc)})
    L += ["", "## 4. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |",
          "|---|" + "---|" * len(yr.columns)]
    for y, r in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in r) + " |")

    by_coin = main.trades.groupby("coin")["R"].agg(거래수="count", 평균R="mean", 합계R="sum").sort_values("합계R")
    L += ["", "## 5. 코인별 기여 (거래당 1%, 한도 6%)", "", "| 코인 | 거래수 | 평균R | 합계R |", "|---|---|---|---|"]
    for c, r in by_coin.iterrows():
        L.append(f"| {c.replace('USDT', '')} | {r['거래수']} | {_n(r['평균R'])} | {_n(r['합계R'], 1)} |")

    path = REPORT_DIR / f"portfolio_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot(main, bench, split, stamp, interval)
    return path


def _plot(res: pf.PortResult, bench: dict, split, stamp: str, interval: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 1.2]})
    ax, ax_dd, ax_n = axes
    ax.plot(res.equity.index, res.equity, lw=1.4, label="전략 포트폴리오 (거래당 1%, 총 위험 6%)")
    for name, eq in bench.items():
        ax.plot(eq.index, eq, lw=0.9, alpha=0.7, label=name)
    ax.set_yscale("log")
    ax.axvline(split, color="gray", ls="--", lw=1)
    ax.set_title(f"코인 13개 포트폴리오 ({interval}) — 자산 곡선 (로그, 시작=1)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    for name, eq in [("전략", res.equity)] + list(bench.items()):
        ax_dd.plot(eq.index, (eq / eq.cummax() - 1) * 100, lw=0.9, label=name)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.grid(alpha=0.3)
    ax_n.fill_between(res.n_open.index, res.n_open, step="pre", alpha=0.5)
    ax_n.set_title("동시에 보유한 코인 수")
    ax_n.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"portfolio_{interval}_{stamp}.png", dpi=120)
    plt.close(fig)
