"""③ 추세 꺾임 따라가기 + 큰 시간봉 추세 필터의 '견고성' 검증.

견고하다 = 설정을 조금 바꿔도, 처음 보는 코인에서도, 해마다, 비용이 늘어도 성과가 유지된다.

검증 항목
  1. 설정 바꾸기 : 스윙 판정 봉 수(k), 큰 시간봉 스윙 봉 수(htf_k), 손절 여유(ATR 배수)
  2. 새 코인     : 설계에 쓰지 않은 코인 8개에 기본 설정 그대로 적용
  3. 연도별      : 해마다 평균R이 플러스였는지
  4. 비용 2배    : 수수료·슬리피지를 두 배로
  5. 위험 비율   : 거래당 0.5% / 1% / 2% 위험일 때 수익률·낙폭 변화
"""
from __future__ import annotations

import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, structure as stc
from . import setups as su
from .engine import simulate, trade_metrics

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
HTF_OF = {"4h": "1d", "1d": "1w"}

DESIGN_COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
NEW_COINS = ["ADAUSDT", "DOGEUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "TRXUSDT", "ATOMUSDT"]
DEFAULT = {"k": 5, "htf_k": 3, "buf": 0.0}


class Runner:
    """데이터와 계산 결과를 캐시해 같은 계산을 반복하지 않는다."""

    def __init__(self, start="2018-01-01", log=print):
        self.start, self.log = start, log
        self._df, self._ctx, self._htf = {}, {}, {}

    def df(self, sym, itv):
        key = (sym, itv)
        if key not in self._df:
            self._df[key] = data.load(sym, start=self.start, interval=itv)
        return self._df[key]

    def htf(self, sym, itv, htf_k):
        key = (sym, itv, htf_k)
        if key not in self._htf:
            h = HTF_OF[itv]
            self._htf[key] = stc.htf_trend_on_base(self.df(sym, itv), self.df(sym, h),
                                                   data.INTERVALS[itv], data.INTERVALS[h], k=htf_k)
        return self._htf[key]

    def ctx(self, sym, itv, k):
        key = (sym, itv, k)
        if key not in self._ctx:
            self._ctx[key] = su.build_context(self.df(sym, itv), k=k, with_fvg=False)
        return self._ctx[key]

    def run(self, sym, itv, k=5, htf_k=3, buf=0.0, use_htf=True, risk=0.01,
            fee=0.001, slip=0.0005):
        ctx = self.ctx(sym, itv, k)
        ctx.htf = self.htf(sym, itv, htf_k)
        ss, trail = su.breakout_setups(ctx, stop_buffer_atr=buf)
        if use_htf:
            ss = su.apply_filters(ctx, ss, ["htf"])
        res = simulate(self.df(sym, itv), ss, risk=risk, fee=fee, slippage=slip, trail=trail)
        return res, trade_metrics(res, data.PERIODS_PER_YEAR[itv])


def _pool(results) -> dict:
    """여러 코인 결과 합산: 거래 R을 모두 모아 평균, 수익 코인 비율 등."""
    rs = [r.trades["R"] for r, _ in results if len(r.trades)]
    allr = pd.concat(rs) if rs else pd.Series(dtype=float)
    ms = [m for _, m in results]
    neg = -allr[allr <= 0].sum()
    return {
        "거래수": len(allr),
        "승률": float((allr > 0).mean()) if len(allr) else np.nan,
        "평균R": float(allr.mean()) if len(allr) else np.nan,
        "PF": float(allr[allr > 0].sum() / neg) if neg > 0 else np.nan,
        "수익코인비율": float(np.mean([m["총수익률"] > 0 for m in ms])),
        "중앙CAGR": float(np.median([m["CAGR"] for m in ms])),
        "중앙MDD": float(np.median([m["MDD"] for m in ms])),
        "최악MDD": float(np.min([m["MDD"] for m in ms])),
    }


def run_all(intervals=("4h", "1d"), log=print) -> dict:
    R = Runner(log=log)
    out: dict = {}

    # 1) 설정 바꾸기 (설계 코인)
    grid = []
    for itv, k, hk, buf in itertools.product(intervals, [3, 5, 8, 13], [2, 3, 5], [0.0, 0.5]):
        res = [R.run(s, itv, k, hk, buf) for s in DESIGN_COINS]
        grid.append({"시간": itv, "k": k, "htf_k": hk, "손절여유": buf, **_pool(res)})
    out["grid"] = pd.DataFrame(grid)
    log("  1/5 설정 바꾸기 완료")

    # 필터 없는 기본형과 비교 (기본 설정)
    cmp_rows = []
    for itv in intervals:
        for use in (False, True):
            res = [R.run(s, itv, **DEFAULT, use_htf=use) for s in DESIGN_COINS]
            cmp_rows.append({"시간": itv, "큰추세필터": "적용" if use else "없음", **_pool(res)})
    out["filter_cmp"] = pd.DataFrame(cmp_rows)

    # 2) 새 코인
    rows = []
    for itv in intervals:
        per = []
        for s in NEW_COINS:
            try:
                r, m = R.run(s, itv, **DEFAULT)
            except Exception as e:  # 데이터 없음 등
                log(f"    {s} {itv} 건너뜀: {e}")
                continue
            per.append((r, m))
            bh = R.df(s, itv)["close"]
            rows.append({"시간": itv, "코인": s, "시작": R.df(s, itv).index[0].date(),
                         "거래수": m["거래수"], "승률": m["승률"], "평균R": m["평균R"],
                         "총수익률": m["총수익률"], "CAGR": m["CAGR"], "MDD": m["MDD"],
                         "보유_총수익률": bh.iloc[-1] / bh.iloc[0] - 1,
                         "보유_MDD": float((bh / bh.cummax() - 1).min())})
        rows.append({"시간": itv, "코인": "합산", **_pool(per)})
    out["new_coins"] = pd.DataFrame(rows)
    log("  2/5 새 코인 완료")

    # 3) 연도별 (설계 코인 + 새 코인, 기본 설정)
    yr = []
    for itv in intervals:
        trs = []
        for s in DESIGN_COINS + NEW_COINS:
            try:
                r, _ = R.run(s, itv, **DEFAULT)
            except Exception:
                continue
            if len(r.trades):
                trs.append(r.trades.assign(코인=s))
        t = pd.concat(trs)
        t["연도"] = pd.to_datetime(t["exit_time"]).dt.year
        g = t.groupby("연도")["R"].agg(거래수="count", 평균R="mean", 합계R="sum",
                                       승률=lambda x: (x > 0).mean())
        g["시간"] = itv
        yr.append(g.reset_index())
    out["yearly"] = pd.concat(yr, ignore_index=True)
    log("  3/5 연도별 완료")

    # 4) 비용 2배
    cost = []
    for itv in intervals:
        for label, fee, slip in (("기본 (0.10%+0.05%)", 0.001, 0.0005), ("2배 (0.20%+0.10%)", 0.002, 0.001)):
            res = [R.run(s, itv, **DEFAULT, fee=fee, slip=slip) for s in DESIGN_COINS + NEW_COINS
                   if _has(R, s, itv)]
            cost.append({"시간": itv, "비용": label, **_pool(res)})
    out["cost"] = pd.DataFrame(cost)
    log("  4/5 비용 2배 완료")

    # 5) 위험 비율
    rk = []
    for itv in intervals:
        for risk in (0.005, 0.01, 0.02):
            res = [R.run(s, itv, **DEFAULT, risk=risk) for s in DESIGN_COINS + NEW_COINS if _has(R, s, itv)]
            p = _pool(res)
            rk.append({"시간": itv, "거래당위험": risk, "중앙CAGR": p["중앙CAGR"],
                       "중앙MDD": p["중앙MDD"], "최악MDD": p["최악MDD"]})
    out["risk"] = pd.DataFrame(rk)
    log("  5/5 위험 비율 완료")

    # BTC 자산 곡선용
    out["curves"] = {itv: {lbl: R.run("BTCUSDT", itv, **DEFAULT, use_htf=u)[0].equity
                           for lbl, u in (("필터 없음", False), ("큰추세 필터", True))}
                     for itv in intervals}
    out["bh"] = {itv: R.df("BTCUSDT", itv)["close"] for itv in intervals}
    return out


def _has(R: Runner, s, itv) -> bool:
    try:
        R.df(s, itv)
        return True
    except Exception:
        return False


# ───────────────────────── 리포트 ─────────────────────────
def _p(v):
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _n(v, d=2):
    return "-" if pd.isna(v) else f"{v:.{d}f}"


def write_report(out: dict) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    for key in ("grid", "filter_cmp", "new_coins", "yearly", "cost", "risk"):
        out[key].to_csv(REPORT_DIR / f"robust_{key}_{stamp}.csv", index=False, encoding="utf-8-sig")

    L = ["# ③ 추세 꺾임 따라가기 + 큰 시간봉 추세 — 견고성 검증", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         "- 규칙: 종가가 직전 스윙 고점을 돌파하면(추세가 상승으로 바뀌면) 다음 봉 시가에 매수. "
         "손절은 최근 스윙 저점, 새 스윙 저점이 생기면 손절을 끌어올림. "
         "큰 시간봉(4시간봉→일봉, 일봉→주봉)도 상승 추세일 때만 진입.",
         "- 기본 설정: 스윙 판정 좌우 5봉(k=5), 큰 시간봉 스윙 3봉(htf_k=3), 손절 여유 없음, 거래당 1% 위험",
         "- R = 처음 정한 손절 금액 단위 손익 (+1R = 손절 금액만큼 벌었다)", ""]

    L += ["## 0. 큰 시간봉 필터 효과 (설계 코인 5개, 기본 설정)", "",
          "| 시간 | 큰추세 필터 | 거래수 | 승률 | 평균R | PF | 수익코인 | 중앙CAGR | 중앙MDD |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in out["filter_cmp"].iterrows():
        L.append(f"| {r['시간']} | {r['큰추세필터']} | {r['거래수']} | {_p(r['승률'])} | {_n(r['평균R'])} | "
                 f"{_n(r['PF'])} | {_p(r['수익코인비율'])} | {_p(r['중앙CAGR'])} | {_p(r['중앙MDD'])} |")

    L += ["", "## 1. 설정을 바꿔도 유지되는가 (설계 코인 5개)", "",
          "표 값 = 평균R (괄호: 수익 난 코인 비율). 칸 대부분이 플러스면 특정 설정에만 운 좋게 맞은 게 아니라는 뜻.", ""]
    g = out["grid"]
    for itv in g["시간"].unique():
        for buf in sorted(g["손절여유"].unique()):
            sub = g[(g["시간"] == itv) & (g["손절여유"] == buf)]
            hks = sorted(sub["htf_k"].unique())
            L += [f"**{itv}, 손절 여유 {buf}×ATR**", "",
                  "| 스윙 봉수 k \\ 큰시간봉 htf_k | " + " | ".join(str(h) for h in hks) + " |",
                  "|---|" + "---|" * len(hks)]
            for k in sorted(sub["k"].unique()):
                cells = []
                for h in hks:
                    r = sub[(sub["k"] == k) & (sub["htf_k"] == h)].iloc[0]
                    cells.append(f"{_n(r['평균R'])} ({_p(r['수익코인비율'])})")
                L.append(f"| {k} | " + " | ".join(cells) + " |")
            pos = (sub["평균R"] > 0).mean()
            L += ["", f"→ 플러스 칸 비율: {pos * 100:.0f}%", ""]

    L += ["## 2. 처음 보는 코인에서도 통하는가 (기본 설정 그대로)", "",
          "| 시간 | 코인 | 시작 | 거래수 | 승률 | 평균R | 총수익률 | MDD | 단순보유 총수익률 | 단순보유 MDD |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in out["new_coins"].iterrows():
        if r["코인"] == "합산":
            L.append(f"| {r['시간']} | **합산** | | {r['거래수']} | {_p(r['승률'])} | **{_n(r['평균R'])}** | "
                     f"수익코인 {_p(r['수익코인비율'])} | 중앙 {_p(r['중앙MDD'])} | | |")
        else:
            L.append(f"| {r['시간']} | {r['코인']} | {r['시작']} | {r['거래수']} | {_p(r['승률'])} | {_n(r['평균R'])} | "
                     f"{_p(r['총수익률'])} | {_p(r['MDD'])} | {_p(r['보유_총수익률'])} | {_p(r['보유_MDD'])} |")

    L += ["", "## 3. 해마다 통했는가 (코인 13개 합산, 기본 설정)", "",
          "| 시간 | 연도 | 거래수 | 승률 | 평균R | 합계R |", "|---|---|---|---|---|---|"]
    for _, r in out["yearly"].iterrows():
        L.append(f"| {r['시간']} | {r['연도']} | {r['거래수']} | {_p(r['승률'])} | {_n(r['평균R'])} | {_n(r['합계R'], 1)} |")

    L += ["", "## 4. 비용이 두 배여도 버티는가 (코인 13개 합산)", "",
          "| 시간 | 비용(편도 수수료+슬리피지) | 거래수 | 평균R | PF | 수익코인 |", "|---|---|---|---|---|---|"]
    for _, r in out["cost"].iterrows():
        L.append(f"| {r['시간']} | {r['비용']} | {r['거래수']} | {_n(r['평균R'])} | {_n(r['PF'])} | {_p(r['수익코인비율'])} |")

    L += ["", "## 5. 거래당 위험 비율에 따른 수익률·낙폭 (코인 13개, 코인별 중앙값)", "",
          "| 시간 | 거래당 위험 | 중앙 CAGR | 중앙 MDD | 최악 MDD |", "|---|---|---|---|---|"]
    for _, r in out["risk"].iterrows():
        L.append(f"| {r['시간']} | {r['거래당위험'] * 100:.1f}% | {_p(r['중앙CAGR'])} | {_p(r['중앙MDD'])} | {_p(r['최악MDD'])} |")
    L += ["", "> 위험 비율을 키우면 수익률과 낙폭이 함께 커집니다. 레버리지 없이 계산했기 때문에 "
          "손절폭이 넓은 거래는 위험 비율을 키워도 매수 금액이 자산 100%에서 막힙니다.", ""]

    path = REPORT_DIR / f"robust_report_{stamp}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    _plot(out, stamp)
    return path


def _plot(out: dict, stamp: str):
    from .report import setup_korean_font
    plt = setup_korean_font()
    for itv, curves in out["curves"].items():
        fig, ax = plt.subplots(figsize=(12, 5.5))
        for lbl, eq in curves.items():
            ax.plot(eq.index, eq, lw=1.2, label=f"③ 추세 꺾임 따라가기 · {lbl} (거래당 1% 위험)")
        ax.set_title(f"BTCUSDT {itv} — 기본 설정 자산 곡선 (시작=1)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / f"robust_BTC_{itv}_{stamp}.png", dpi=120)
        plt.close(fig)
