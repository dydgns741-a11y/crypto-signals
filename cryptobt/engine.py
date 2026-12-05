"""손절·목표가 기반 거래 시뮬레이터 (한 번에 포지션 1개).

전략은 '셋업(Setup)' 목록을 만든다. 셋업은 t번째 봉 종가에 조건이 확인된 매매 계획이다.
  - market: 다음 봉 시가에 진입
  - limit : 지정가 주문. 다음 봉부터 expiry봉 동안 가격이 닿으면 체결

체결 규칙 (보수적으로):
  - 손절가와 목표가가 같은 봉 안에 둘 다 닿으면 → 손절로 처리
  - 지정가가 체결된 그 봉에서는 목표가는 보지 않고 손절만 확인
  - 시가가 이미 손절가를 넘어 갭이 나면 → 시가에 손절 (더 나쁜 가격)
포지션 크기:
  - 손절에 걸리면 자산의 risk(기본 1%)를 잃도록 수량을 계산
  - 단, 총 매수 금액이 자산 × max_leverage(기본 1배 = 레버리지 없음)를 넘지 않게 제한
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Setup:
    t: int                       # 신호가 확인된 봉 번호
    side: int                    # +1 매수(롱), -1 매도(숏)
    stop: float                  # 손절가
    target: float | None         # 목표가 (None이면 손절/추적손절로만 청산)
    kind: str = "market"         # "market" 또는 "limit"
    limit: float | None = None   # 지정가
    expiry: int = 0              # 지정가 유효 봉 수
    cancel_beyond: float | None = None  # 체결 전 이 가격을 넘어가면 주문 취소 (롱: 위로)
    ref_entry: float = np.nan    # 필터 계산용 예상 진입가
    meta: dict = field(default_factory=dict)


@dataclass
class SimResult:
    trades: pd.DataFrame
    equity: pd.Series
    in_pos: pd.Series


def simulate(df: pd.DataFrame, setups: list[Setup], risk: float = 0.01, fee: float = 0.001,
             slippage: float = 0.0005, max_leverage: float = 1.0,
             trail: np.ndarray | None = None, max_bars: int | None = None,
             initial: float = 1.0) -> SimResult:
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    n = len(df)
    by_t: dict[int, Setup] = {}
    for s in setups:  # 같은 봉에 여러 셋업이면 마지막 것 사용
        by_t[s.t] = s

    equity = initial
    eq_curve = np.empty(n)
    in_pos = np.zeros(n)
    pos = None      # dict
    pending = None  # Setup
    trades = []

    def open_pos(s: Setup, price: float, b: int):
        per_unit = abs(price - s.stop)
        if per_unit <= 0:
            return None
        risk_amt = equity * risk
        qty = min(risk_amt / per_unit, equity * max_leverage / price)
        return {"s": s, "entry": price, "qty": qty, "bar": b, "stop": s.stop,
                "risk_amt": qty * per_unit, "eq_before": equity}

    def close_pos(p: dict, price: float, b: int, reason: str):
        nonlocal equity
        s = p["s"]
        gross = p["qty"] * (price - p["entry"]) * s.side
        fees = p["qty"] * (p["entry"] + price) * fee
        pnl = gross - fees
        equity += pnl
        trades.append({
            "signal": df.index[s.t], "entry_time": df.index[p["bar"]], "exit_time": df.index[b],
            "side": "long" if s.side > 0 else "short", "entry": p["entry"], "exit": price,
            "stop": s.stop, "target": s.target, "bars": b - p["bar"] + 1, "reason": reason,
            "pnl": pnl, "return": pnl / p["eq_before"],
            "R": pnl / p["risk_amt"] if p["risk_amt"] > 0 else np.nan,
            "equity": equity, **{f"m_{k}": v for k, v in s.meta.items()},
        })

    def stop_hit(p: dict, b: int, check_open: bool) -> float | None:
        side, st = p["s"].side, p["stop"]
        if side > 0:
            if check_open and o[b] <= st:
                return o[b] * (1 - slippage)
            if l[b] <= st:
                return st * (1 - slippage)
        else:
            if check_open and o[b] >= st:
                return o[b] * (1 + slippage)
            if h[b] >= st:
                return st * (1 + slippage)
        return None

    def target_hit(p: dict, b: int) -> float | None:
        s = p["s"]
        if s.target is None:
            return None
        if s.side > 0:
            if o[b] >= s.target:
                return o[b]
            if h[b] >= s.target:
                return s.target
        else:
            if o[b] <= s.target:
                return o[b]
            if l[b] <= s.target:
                return s.target
        return None

    def try_fill(s: Setup, b: int):
        """지정가 체결 시도. (체결가 또는 None, 주문 유지 여부)"""
        side, lim = s.side, s.limit
        if b > s.t + s.expiry:
            return None, False
        if s.cancel_beyond is not None:
            if (side > 0 and o[b] >= s.cancel_beyond) or (side < 0 and o[b] <= s.cancel_beyond):
                return None, False
        if side > 0 and l[b] <= lim:
            return min(o[b], lim), False
        if side < 0 and h[b] >= lim:
            return max(o[b], lim), False
        if s.cancel_beyond is not None:
            if (side > 0 and h[b] >= s.cancel_beyond) or (side < 0 and l[b] <= s.cancel_beyond):
                return None, False
        return None, True

    for b in range(n):
        # 1) 직전 봉에서 나온 새 셋업 접수 (포지션 없을 때만). 새 셋업은 기존 대기 주문을 대체
        if pos is None and (b - 1) in by_t:
            s = by_t[b - 1]
            if s.kind == "market":
                pending = None
                price = o[b] * (1 + s.side * slippage)
                bad = (s.side > 0 and price <= s.stop) or (s.side < 0 and price >= s.stop)
                done = s.target is not None and ((s.side > 0 and price >= s.target) or
                                                 (s.side < 0 and price <= s.target))
                if not bad and not done:
                    pos = open_pos(s, price, b)
                    if pos is not None:
                        px = stop_hit(pos, b, check_open=False)
                        if px is not None:
                            close_pos(pos, px, b, "stop")
                            pos = None
                        else:
                            px = target_hit(pos, b)
                            if px is not None:
                                close_pos(pos, px, b, "target")
                                pos = None
            else:
                pending = s

        # 2) 대기 중인 지정가 주문 체결 확인
        if pos is None and pending is not None:
            px, keep = try_fill(pending, b)
            if px is not None:
                s = pending
                pending = None
                bad = (s.side > 0 and px <= s.stop) or (s.side < 0 and px >= s.stop)
                if not bad:
                    pos = open_pos(s, px, b)
                    if pos is not None:
                        sp = stop_hit(pos, b, check_open=False)
                        if sp is not None:
                            close_pos(pos, sp, b, "stop")
                            pos = None
            elif not keep:
                pending = None

        # 3) 보유 포지션 관리 (진입한 봉 다음부터)
        if pos is not None and pos["bar"] < b:
            px = stop_hit(pos, b, check_open=True)
            reason = "stop"
            if px is None:
                px = target_hit(pos, b)
                reason = "target"
            if px is None and max_bars is not None and b - pos["bar"] >= max_bars:
                px, reason = c[b], "time"
            if px is not None:
                close_pos(pos, px, b, reason)
                pos = None

        # 4) 추적 손절 갱신 (이번 봉 종가에 알게 된 값 → 다음 봉부터 적용)
        if pos is not None and trail is not None and not np.isnan(trail[b]):
            if pos["s"].side > 0:
                pos["stop"] = max(pos["stop"], trail[b])
            else:
                pos["stop"] = min(pos["stop"], trail[b])

        # 5) 자산 평가 (종가 기준 미실현 손익 포함)
        if pos is not None:
            in_pos[b] = pos["s"].side
            eq_curve[b] = equity + pos["qty"] * (c[b] - pos["entry"]) * pos["s"].side
        else:
            eq_curve[b] = equity

    if pos is not None:  # 데이터 끝에서 강제 청산
        close_pos(pos, c[-1], n - 1, "end")
        eq_curve[-1] = equity

    tr = pd.DataFrame(trades)
    return SimResult(tr, pd.Series(eq_curve, index=df.index), pd.Series(in_pos, index=df.index))


def max_consecutive_losses(r: pd.Series) -> int:
    best = cur = 0
    for v in r:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def trade_metrics(res: SimResult, periods_per_year: int) -> dict:
    """성과 지표. 비율 항목은 0.12 = 12%."""
    eq = res.equity
    ret = eq.pct_change().fillna(0.0)
    years = len(eq) / periods_per_year
    final = eq.iloc[-1] / eq.iloc[0]
    cagr = final ** (1 / years) - 1 if years > 0 and final > 0 else np.nan
    sd = ret.std()
    sharpe = ret.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan
    dd = eq / eq.cummax() - 1
    t = res.trades
    n = len(t)
    m = {
        "총수익률": final - 1,
        "CAGR": cagr,
        "Sharpe": sharpe,
        "MDD": float(dd.min()),
        "거래수": n,
        "승률": np.nan, "평균R": np.nan, "평균이익R": np.nan, "평균손실R": np.nan,
        "손익분기승률": np.nan, "Profit Factor": np.nan, "최대연패": 0,
        "노출비중": float((res.in_pos != 0).mean()),
    }
    if n:
        r = t["R"]
        wins, losses = r[r > 0], r[r <= 0]
        avg_w = wins.mean() if len(wins) else 0.0
        avg_l = -losses.mean() if len(losses) else 0.0
        m.update({
            "승률": float((r > 0).mean()),
            "평균R": float(r.mean()),
            "평균이익R": float(avg_w) if len(wins) else np.nan,
            "평균손실R": float(avg_l) if len(losses) else np.nan,
            "손익분기승률": avg_l / (avg_w + avg_l) if (avg_w + avg_l) > 0 else np.nan,
            "Profit Factor": t.loc[t["pnl"] > 0, "pnl"].sum() / -t.loc[t["pnl"] <= 0, "pnl"].sum()
            if (t["pnl"] <= 0).any() else np.nan,
            "최대연패": max_consecutive_losses(r),
        })
    return m
