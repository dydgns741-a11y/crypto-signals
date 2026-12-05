"""여러 코인 × 시간 단위 × 전략 × 필터 조합을 한 번에 검증하고 리포트를 만든다.

검증 방식
  - 파라미터는 미리 정한 기본값으로 고정 (결과를 보고 고치지 않음 → 과최적화 방지)
  - 앞 70% 기간 = '학습 구간', 뒤 30% 기간 = '검증 구간'으로 나눠 둘 다 성과를 본다.
    학습 구간에서만 좋고 검증 구간에서 무너지면 우연이었을 가능성이 크다.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, structure as stc
from . import setups as su
from .engine import SimResult, simulate, trade_metrics

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"

HTF_OF = {"1h": "4h", "4h": "1d", "1d": "1w"}

VARIANTS: dict[str, list[str]] = {
    "기본": [],
    "+큰추세": ["htf"],
    "+싼구간": ["discount"],
    "+거래량": ["volume"],
    "+빈구간": ["fvg"],
    "+전부": ["htf", "discount", "volume", "fvg"],
}


def _slice(res: SimResult, start) -> SimResult:
    eq = res.equity.loc[start:]
    tr = res.trades
    if len(tr):
        tr = tr[tr["entry_time"] >= start]
    return SimResult(tr, eq / eq.iloc[0], res.in_pos.loc[start:])


def run_one(df: pd.DataFrame, htf_arr, interval: str, risk: float, fee: float, slip: float,
            train_ratio: float, k: int, strategies: list[str]) -> tuple[list[dict], dict]:
    ppy = data.PERIODS_PER_YEAR[interval]
    ctx = su.build_context(df, k=k, htf=htf_arr)
    split = df.index[int(len(df) * train_ratio)]
    rows, sims = [], {}
    # 비교 기준: 단순 보유 (전액 매수 후 보유)
    bh_eq = df["close"] / df["close"].iloc[0]
    bh = SimResult(pd.DataFrame(), bh_eq, pd.Series(1.0, index=df.index))
    for period, r in (("전체", bh), ("검증", _slice(bh, split))):
        rows.append({"strategy": "buy_hold", "variant": "-", "period": period,
                     **trade_metrics(r, ppy)})
    for name in strategies:
        base, trail = su.make_setups(ctx, name)
        for vname, flt in VARIANTS.items():
            ss = su.apply_filters(ctx, base, flt)
            res = simulate(df, ss, risk=risk, fee=fee, slippage=slip, trail=trail)
            sims[(name, vname)] = res
            for period, r in (("전체", res), ("검증", _slice(res, split))):
                rows.append({"strategy": name, "variant": vname, "period": period,
                             **trade_metrics(r, ppy)})
    return rows, {"split": split, "sims": sims, "bh": bh}


def run_study(symbols: list[str], intervals: list[str], start: str = "2018-01-01",
              risk: float = 0.01, fee: float = 0.001, slip: float = 0.0005,
              train_ratio: float = 0.7, k: int = 5,
              strategies: list[str] | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    strategies = strategies or list(su.STRATEGY_NAMES)
    all_rows, all_trades, extras = [], [], {}
    for itv in intervals:
        for sym in symbols:
            df = data.load(sym, start=start, interval=itv)
            htf_itv = HTF_OF[itv]
            hdf = data.load(sym, start=start, interval=htf_itv)
            htf_arr = stc.htf_trend_on_base(df, hdf, data.INTERVALS[itv], data.INTERVALS[htf_itv], k=3)
            log(f"  {sym} {itv}: {df.index[0].date()} ~ {df.index[-1].date()} ({len(df):,}봉)")
            rows, ex = run_one(df, htf_arr, itv, risk, fee, slip, train_ratio, k, strategies)
            for r in rows:
                r.update({"symbol": sym, "interval": itv})
            all_rows += rows
            extras[(sym, itv)] = ex
            for (name, vname), res in ex["sims"].items():
                if len(res.trades):
                    t = res.trades[["entry_time", "R", "pnl"]].copy()
                    t["test"] = t["entry_time"] >= ex["split"]
                    t["symbol"], t["interval"], t["strategy"], t["variant"] = sym, itv, name, vname
                    all_trades.append(t)
    detail = pd.DataFrame(all_rows)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    return detail, trades, extras


def summarize(detail: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """전략×필터별로 여러 코인 결과를 합친 요약표."""
    out = []
    keys = detail[detail["strategy"] != "buy_hold"][["interval", "strategy", "variant"]].drop_duplicates()
    for _, kk in keys.iterrows():
        m = (detail["interval"] == kk.interval) & (detail["strategy"] == kk.strategy) & \
            (detail["variant"] == kk.variant)
        full = detail[m & (detail["period"] == "전체")]
        test = detail[m & (detail["period"] == "검증")]
        tm = (trades["interval"] == kk.interval) & (trades["strategy"] == kk.strategy) & \
             (trades["variant"] == kk.variant) if len(trades) else None
        tr = trades[tm] if tm is not None else pd.DataFrame(columns=["R", "test"])
        tr_test = tr[tr["test"]]

        def pf(r):
            neg = -r[r <= 0].sum()
            return r[r > 0].sum() / neg if neg > 0 else np.nan

        out.append({
            "시간": kk.interval, "전략": su.STRATEGY_NAMES[kk.strategy], "필터": kk.variant,
            "거래수": len(tr), "승률": (tr["R"] > 0).mean() if len(tr) else np.nan,
            "평균R": tr["R"].mean() if len(tr) else np.nan, "PF": pf(tr["R"]) if len(tr) else np.nan,
            "수익코인비율": (full["총수익률"] > 0).mean(),
            "중앙CAGR": full["CAGR"].median(), "중앙MDD": full["MDD"].median(),
            "검증_거래수": len(tr_test),
            "검증_평균R": tr_test["R"].mean() if len(tr_test) else np.nan,
            "검증_수익코인비율": (test["총수익률"] > 0).mean(),
        })
    return pd.DataFrame(out)


# ───────────────────────── 리포트 ─────────────────────────
def _pct(v):
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _num(v, d=2):
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def verdict(row) -> str:
    """제안했던 합격 기준: 거래 30회↑, 평균R>0, 수익 코인 과반, 검증 구간도 평균R>0."""
    ok = (row["거래수"] >= 30 and row["평균R"] > 0 and row["수익코인비율"] > 0.5
          and row["검증_거래수"] >= 10 and row["검증_평균R"] > 0)
    return "합격" if ok else "-"


def write_report(summary: pd.DataFrame, detail: pd.DataFrame, extras: dict, symbols, intervals,
                 risk: float, fee: float, slip: float) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    summary = summary.copy()
    summary["판정"] = summary.apply(verdict, axis=1)
    summary.to_csv(REPORT_DIR / f"study_summary_{stamp}.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(REPORT_DIR / f"study_detail_{stamp}.csv", index=False, encoding="utf-8-sig")

    bh = detail[(detail["strategy"] == "buy_hold") & (detail["period"] == "전체")]
    lines = [
        "# 학습 자료 기반 전략 검증 리포트",
        "",
        f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
        f"- 코인: {', '.join(symbols)} / 시간 단위: {', '.join(intervals)}",
        f"- 거래당 위험: 자산의 {risk * 100:.1f}% / 수수료 {fee * 100:.2f}% + 슬리피지 {slip * 100:.2f}% (편도)",
        "- 앞 70% 기간 = 학습 구간, 뒤 30% 기간 = 검증 구간",
        "",
        "## 용어",
        "- **R**: 처음 정한 손절 금액 대비 손익. +2R = 손절 금액의 2배를 벌었다, -1R = 손절에 걸렸다.",
        "- **평균R**: 거래 1번당 평균 손익(R 단위). 0보다 크면 비용을 빼고도 남는다는 뜻.",
        "- **PF**: 번 돈 합계 ÷ 잃은 돈 합계. 1보다 크면 이익.",
        "- **수익코인비율**: 테스트한 코인 중 전체 기간 수익이 난 코인 비율.",
        "- **중앙CAGR / 중앙MDD**: 코인별 연평균 수익률 / 최대 낙폭의 중앙값.",
        "- **판정 '합격'**: 거래 30회 이상, 평균R > 0, 수익 코인 과반, 검증 구간(10회 이상)에서도 평균R > 0.",
        "",
        "## 비교 기준: 단순 보유 (전액 매수 후 보유)",
        "",
        "| 코인 | 시간 | 총수익률 | CAGR | MDD |",
        "|---|---|---|---|---|",
    ]
    for _, r in bh.iterrows():
        lines.append(f"| {r.symbol} | {r.interval} | {_pct(r['총수익률'])} | {_pct(r['CAGR'])} | {_pct(r['MDD'])} |")
    lines += ["", "> 전략은 거래당 1%만 위험에 걸기 때문에 수익률 자체는 단순 보유보다 작게 나오는 게 정상입니다. "
              "대신 낙폭(MDD)이 훨씬 작습니다. 평균R과 일관성(여러 코인·검증 구간)을 중심으로 보세요.", ""]

    for itv in intervals:
        lines += [f"## {itv} 결과 (코인 합산)", "",
                  "| 전략 | 필터 | 거래수 | 승률 | 평균R | PF | 수익코인 | 중앙CAGR | 중앙MDD | 검증 거래 | 검증 평균R | 판정 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in summary[summary["시간"] == itv].iterrows():
            lines.append(
                f"| {r['전략']} | {r['필터']} | {r['거래수']} | {_pct(r['승률'])} | {_num(r['평균R'])} | "
                f"{_num(r['PF'])} | {_pct(r['수익코인비율'])} | {_pct(r['중앙CAGR'])} | {_pct(r['중앙MDD'])} | "
                f"{r['검증_거래수']} | {_num(r['검증_평균R'])} | {r['판정']} |")
        lines.append("")

    path = REPORT_DIR / f"study_report_{stamp}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    _plot(extras, summary, stamp)
    return path


def _plot(extras: dict, summary: pd.DataFrame, stamp: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    for (sym, itv), ex in extras.items():
        if sym != "BTCUSDT":
            continue
        fig, ax = plt.subplots(figsize=(12, 6))
        for (name, vname), res in ex["sims"].items():
            if vname in ("기본", "+큰추세"):
                ax.plot(res.equity.index, res.equity, lw=1.1,
                        label=f"{su.STRATEGY_NAMES[name]} {vname}")
        ax.axvline(ex["split"], color="gray", ls="--", lw=1)
        ax.text(ex["split"], ax.get_ylim()[1], " 검증 구간 →", va="top", color="gray")
        ax.set_title(f"BTCUSDT {itv} 전략별 자산 곡선 (시작=1, 거래당 1% 위험)")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / f"study_BTC_{itv}_{stamp}.png", dpi=120)
        plt.close(fig)
