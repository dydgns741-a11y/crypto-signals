"""결과 출력 및 차트 저장."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest import Result

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"

PCT_KEYS = {"총수익률", "CAGR", "연변동성", "MDD", "노출비중", "승률", "평균거래수익"}


def fmt_metrics(results: list[Result]) -> pd.DataFrame:
    table = pd.DataFrame({_label(r): r.metrics for r in results})
    out = table.copy().astype(object)
    for k in table.index:
        for c in table.columns:
            v = table.loc[k, c]
            if pd.isna(v):
                out.loc[k, c] = "-"
            elif k in PCT_KEYS:
                out.loc[k, c] = f"{v * 100:,.1f}%"
            elif isinstance(v, (int,)) or k in ("거래횟수", "최장낙폭기간(일)"):
                out.loc[k, c] = f"{int(v):,}"
            else:
                out.loc[k, c] = f"{v:.2f}"
    return out


def _label(r: Result) -> str:
    if not r.params:
        return r.name
    return f"{r.name}(" + ",".join(f"{k}={v}" for k, v in r.params.items()) + ")"


def setup_korean_font():
    """설치된 한글 글꼴 하나만 골라 설정 (없는 글꼴 경고 방지)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot(df: pd.DataFrame, results: list[Result], symbol: str, filename: str) -> Path:
    plt = setup_korean_font()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 2]})
    ax_eq, ax_dd, ax_px = axes
    for r in results:
        ax_eq.plot(r.equity.index, r.equity, label=_label(r), lw=1.3)
        ax_dd.plot(r.equity.index, (r.equity / r.equity.cummax() - 1) * 100, lw=1)
    ax_eq.set_yscale("log")
    ax_eq.set_title(f"{symbol} 전략 누적 자산 (로그, 시작=1)")
    ax_eq.legend(fontsize=8, loc="upper left")
    ax_eq.grid(alpha=0.3)
    ax_dd.set_title("낙폭 (%)")
    ax_dd.grid(alpha=0.3)

    main = next((r for r in results if r.name != "buy_and_hold"), results[0])
    ax_px.plot(df.index, df["close"], color="black", lw=0.8)
    ax_px.set_yscale("log")
    ax_px.fill_between(df.index, df["close"].min(), df["close"].max(),
                       where=main.position > 0, color="tab:green", alpha=0.15, step="pre",
                       label="롱 보유")
    ax_px.fill_between(df.index, df["close"].min(), df["close"].max(),
                       where=main.position < 0, color="tab:red", alpha=0.15, step="pre",
                       label="숏 보유")
    ax_px.set_title(f"가격 및 {_label(main)} 보유 구간")
    ax_px.legend(fontsize=8, loc="upper left")
    ax_px.grid(alpha=0.3)

    fig.tight_layout()
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
