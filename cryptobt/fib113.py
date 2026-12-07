"""1.13 피보나치 되돌림(실패한 하락 파동) 반전 매수 시험.

시황 채널에서 자주 쓰는 '1.13 자리' 를 규칙으로 옮김:
  상승 파동 X(저점) → A(고점)가 확정되면, 가격이 X 아래로 파동 길이의 13%만큼 더 내려간 자리
  (X - 0.13×(A-X)) 에 지정가 매수. 직전 저점 X 를 살짝 깨서 손절을 쓸어낸 뒤 반전한다는 생각.

비교를 위해 같은 크기의 손절(파동 길이의 14%)로 진입 자리만 바꿔 봄:
  1.00 = X 바로 위(직전 저점 재확인), 1.13, 1.27
목표: X + 0.382×(A-X) (기본) / X 회복 / X + 0.618×(A-X)
주문은 30봉 유효, 체결 전에 A 를 넘으면 취소. 확정 전에 이미 진입가에 닿았으면 무효.
수수료 0.1% + 미끄러짐 0.05%, 거래당 위험 1%, 레버리지 없음 (코인별 따로 시뮬레이션 후 R 합산).
시장 국면: BTC 일봉 종가가 100일선 위/아래 (전날 기준, 신호 시점에 알 수 있는 값).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import structure as stc
from .engine import Setup, simulate
from .robust import DESIGN_COINS, NEW_COINS

COINS = DESIGN_COINS + NEW_COINS
REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RISK_W = 0.14  # 손절 거리 = 파동 길이 × 0.14


def fib_setups(df: pd.DataFrame, k: int, level: float, tgt: float, risk_w: float = RISK_W,
               expiry: int = 30) -> list[Setup]:
    lv = stc.swing_levels(df, k)
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    sh_i, psh_i = lv["sh_i"].to_numpy(), lv["psh_i"].to_numpy()
    out = []
    for t in range(1, len(df)):
        Ai = sh_i[t]
        if Ai < 0 or Ai == sh_i[t - 1]:
            continue
        start = psh_i[t] if psh_i[t] >= 0 else max(0, Ai - 50)
        Xi = start + int(lo[start:Ai + 1].argmin())
        A, X = hi[Ai], lo[Xi]
        if A <= X or Xi >= Ai:
            continue
        rng = A - X
        entry = X - (level - 1) * rng
        stop = entry - risk_w * rng
        target = X + tgt * rng
        if entry <= 0 or stop <= 0 or lo[Ai + 1:t + 1].min(initial=np.inf) <= entry:
            continue
        out.append(Setup(t=t, side=1, stop=stop, target=target, kind="limit", limit=entry,
                         expiry=expiry, cancel_beyond=A, ref_entry=entry, meta={"rr": (target - entry) / (entry - stop)}))
    return out


def btc_regime(idx: pd.DatetimeIndex) -> pd.Series:
    b = data.load("BTCUSDT", start="2017-01-01", interval="1d")["close"]
    up = (b > b.rolling(100).mean()).shift(1)  # 전날 종가 기준
    up.index = up.index + pd.Timedelta(days=1)  # 그날 0시부터 알 수 있음
    return up.reindex(idx, method="ffill").fillna(False).astype(bool)


def run_variant(dfs: dict, interval: str, k: int, level: float, tgt: float, reg: dict) -> pd.DataFrame:
    rows = []
    for sym, df in dfs.items():
        res = simulate(df, fib_setups(df, k, level, tgt))
        t = res.trades
        if t.empty:
            continue
        t = t[t["reason"] != "end"].copy()
        t["coin"] = sym
        t["bull"] = reg[sym].reindex(t["signal"]).to_numpy()
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"거래수": 0, "승률": np.nan, "평균R": np.nan, "PF": np.nan, "합계R": 0.0}
    r = t["R"]
    loss = -r[r <= 0].sum()
    return {"거래수": len(r), "승률": float((r > 0).mean()), "평균R": float(r.mean()),
            "PF": float(r[r > 0].sum() / loss) if loss > 0 else np.nan, "합계R": float(r.sum())}


def run(log=print) -> Path:
    out_rows, detail = [], {}
    for interval, k in (("4h", 5), ("1d", 3)):
        dfs = {}
        for s in COINS:
            df = data.load(s, start="2017-01-01", interval=interval)
            dfs[s] = df.loc["2018-01-01":]
        reg = {s: btc_regime(df.index) for s, df in dfs.items()}
        for level in (1.0, 1.13, 1.27):
            for tgt in (0.0, 0.382, 0.618):
                t = run_variant(dfs, interval, k, level, tgt, reg)
                key = (interval, level, tgt)
                detail[key] = t
                st = stats(t)
                sb, sr = stats(t[t["bull"]]) if not t.empty else stats(t), stats(t[~t["bull"]]) if not t.empty else stats(t)
                out_rows.append({"봉": interval, "진입": level, "목표": tgt, **st,
                                 "정상장 평균R": sb["평균R"], "정상장 거래": sb["거래수"],
                                 "하락장 평균R": sr["평균R"], "하락장 거래": sr["거래수"]})
                log(f"  {interval} 진입 {level} 목표 {tgt}: {st['거래수']}건, 평균 {st['평균R']:+.3f}R, 승률 {st['승률']:.0%}")
    tab = pd.DataFrame(out_rows)
    return _report(tab, detail)


def _f(v, fmt):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def _report(tab: pd.DataFrame, detail: dict) -> Path:
    L = [f"# 1.13 피보나치 반전 매수 시험 — {datetime.now():%Y-%m-%d %H:%M}", "",
         "- 코인 13개(고정 목록), 2018~, 4시간봉(스윙 5봉)·일봉(스윙 3봉), 수수료+미끄러짐 포함",
         "- 진입 1.00 = 직전 저점 X 자리, 1.13 = X 아래로 파동의 13%, 1.27 = 27%. 손절 거리는 모두 파동의 14%로 같음",
         "- 목표 0 = X 회복, 0.382 / 0.618 = X에서 파동의 38.2% / 61.8% 위",
         "- R = 손절 금액 대비 손익 (+1R = 손절 크기만큼 벌었음)", "",
         "| 봉 | 진입 | 목표 | 거래 | 승률 | 평균R | PF | 합계R | 정상장 평균R (거래) | 하락장 평균R (거래) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        L.append(f"| {r['봉']} | {r['진입']} | {r['목표']} | {r['거래수']} | {_f(r['승률'], '.0%')} | "
                 f"{_f(r['평균R'], '+.3f')} | {_f(r['PF'], '.2f')} | {r['합계R']:+.0f} | "
                 f"{_f(r['정상장 평균R'], '+.3f')} ({r['정상장 거래']}) | {_f(r['하락장 평균R'], '+.3f')} ({r['하락장 거래']}) |")
    for key in (("4h", 1.13, 0.382), ("1d", 1.13, 0.382)):
        t = detail.get(key)
        if t is None or t.empty:
            continue
        y = t.groupby(t["entry_time"].dt.year)["R"].agg(["count", "mean", "sum"])
        L += ["", f"## 연도별 — {key[0]}, 진입 1.13, 목표 0.382", "", "| 연도 | 거래 | 평균R | 합계R |", "|---|---|---|---|"]
        L += [f"| {i} | {int(r['count'])} | {r['mean']:+.3f} | {r['sum']:+.1f} |" for i, r in y.iterrows()]
        c = t.groupby("coin")["R"].agg(["count", "mean"]).sort_values("mean")
        L += ["", "코인별 평균R: " + ", ".join(f"{i.replace('USDT', '')} {r['mean']:+.2f}({int(r['count'])})"
                                            for i, r in c.iterrows())]
    REPORT_DIR.mkdir(exist_ok=True)
    p = REPORT_DIR / f"fib113_report_{datetime.now():%Y%m%d_%H%M}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p
