"""학습 자료(시장 구조·유동성·와이코프 개념) 기반 셋업 전략과 필터.

전략
  ① sweep    : 가짜 돌파 후 되돌림 — 직전 스윙 저점을 깼다가 종가가 다시 위로 복귀하면 매수
  ② ote      : 상승 추세 중 눌림목 — 마지막 상승폭의 61.8~78.6% 되돌림 지정가 매수
  ③ breakout : 추세 꺾임 따라가기 — 직전 스윙 고점 돌파 시 매수, 스윙 저점 추적 손절

필터 (셋업을 걸러냄, 신호 시점에 알 수 있는 정보만 사용)
  htf      : 큰 시간봉 추세가 상승일 때만
  discount : 최근 가격 범위의 아래쪽 절반(싼 구간)에서만
  volume   : 와이코프식 거래량 조건 (전략별 정의는 아래 참고)
  fvg      : 진입 자리 근처에 메워지지 않은 상승 빈 가격 구간이 있을 때만
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import structure as stc
from .engine import Setup


@dataclass
class Context:
    """한 종목·한 시간 단위에 대해 미리 계산해 두는 값들."""
    df: pd.DataFrame
    k: int
    lv: pd.DataFrame
    state: np.ndarray
    atr: np.ndarray
    vol_avg: np.ndarray
    range_hi: np.ndarray
    range_lo: np.ndarray
    fvg: list
    htf: np.ndarray | None = None


def build_context(df: pd.DataFrame, k: int = 5, htf: np.ndarray | None = None,
                  range_n: int = 50, with_fvg: bool = True) -> Context:
    lv = stc.swing_levels(df, k)
    return Context(
        df=df, k=k, lv=lv, state=stc.trend_state(df, lv), atr=stc.atr(df),
        vol_avg=df["volume"].rolling(20).mean().shift(1).to_numpy(),  # 이전 20봉 평균
        range_hi=df["high"].rolling(range_n).max().to_numpy(),
        range_lo=df["low"].rolling(range_n).min().to_numpy(),
        fvg=stc.bullish_fvg_zones(df) if with_fvg else [], htf=htf,
    )


# ───────────────────────── ① 가짜 돌파 후 되돌림 ─────────────────────────
def sweep_setups(ctx: Context, min_rr: float = 1.5, buffer_atr: float = 0.1,
                 max_sweep_atr: float = 1.5, vol_mult: float = 1.3) -> list[Setup]:
    """
    직전 스윙 저점 L을 저가가 깼는데 종가는 L 위로 복귀 (= 손절 사냥 후 반등, 와이코프 Spring)
      진입: 다음 봉 시가 / 손절: 이번 봉 최저가 - 0.1×ATR / 목표: 최근 스윙 고점(박스 위쪽)
      목표까지 손익비가 min_rr 미만이면 건너뜀
      한 번 깨진 스윙 저점은 다시 쓰지 않음
    volume 필터 정의: 깬 봉의 거래량이 평소(이전 20봉 평균)의 vol_mult배 이상
      → 큰 매도 '노력'에도 가격이 아래로 못 갔다(결과 없음) = 매수세 흡수
    """
    df, lv = ctx.df, ctx.lv
    lo, cl, vol = df["low"].to_numpy(), df["close"].to_numpy(), df["volume"].to_numpy()
    sl, sl_i, sh = lv["sl"].to_numpy(), lv["sl_i"].to_numpy(), lv["sh"].to_numpy()
    used: set[int] = set()
    out = []
    for t in range(len(df)):
        L, Li = sl[t], sl_i[t]
        if Li < 0 or Li in used or Li + ctx.k >= t or np.isnan(ctx.atr[t]):
            continue
        if lo[t] >= L:
            continue
        used.add(Li)
        if cl[t] <= L or (L - lo[t]) > max_sweep_atr * ctx.atr[t]:
            continue
        stop = lo[t] - buffer_atr * ctx.atr[t]
        target = sh[t]
        entry = cl[t]
        if np.isnan(target) or target <= entry or entry <= stop:
            continue
        rr = (target - entry) / (entry - stop)
        if rr < min_rr:
            continue
        out.append(Setup(t=t, side=1, stop=stop, target=target, kind="market", ref_entry=entry,
                         meta={"rr": rr, "vol_ok": bool(vol[t] >= vol_mult * ctx.vol_avg[t])
                               if not np.isnan(ctx.vol_avg[t]) else False}))
    return out


# ───────────────────────── ② 상승 추세 중 눌림목 (OTE) ─────────────────────────
def ote_setups(ctx: Context, entry_level: float = 0.705, stop_level: float = 0.886,
               expiry: int = 30, require_trend: bool = True) -> list[Setup]:
    """
    새 스윙 고점 H가 확정될 때마다, 그 상승 파동(직전 스윙 고점 이후 최저점 L → H)을 기준으로
      진입: H - 0.705×(H-L) 지정가 (61.8~78.6% 구간의 가운데)
      손절: H - 0.886×(H-L) / 목표: H (직전 고점)  → 손익비 약 3.9:1
      주문은 expiry봉 동안 유효, 체결 전에 H를 넘어가면 취소 (새 파동 시작)
      require_trend=True면 상승 추세(직전 고점 돌파 상태)에서만
    volume 필터 정의: 되돌림 구간 평균 거래량 < 상승 파동 평균 거래량
      → 와이코프의 '거래량 줄며 조용히 눌리는 재확인(Test)'
    """
    df, lv = ctx.df, ctx.lv
    hi, lo, vol = df["high"].to_numpy(), df["low"].to_numpy(), df["volume"].to_numpy()
    sh_i, psh_i = lv["sh_i"].to_numpy(), lv["psh_i"].to_numpy()
    out = []
    for t in range(1, len(df)):
        Hi = sh_i[t]
        if Hi < 0 or Hi == sh_i[t - 1]:
            continue  # 이번 봉에 새로 확정된 스윙 고점이 아님
        if require_trend and ctx.state[t] != 1:
            continue
        start = psh_i[t] if psh_i[t] >= 0 else max(0, Hi - 50)
        seg = lo[start:Hi + 1]
        Li = start + int(seg.argmin())
        H, L = hi[Hi], lo[Li]
        if H <= L or Li >= Hi:
            continue
        rng = H - L
        entry = H - entry_level * rng
        stop = H - stop_level * rng
        # 확정되기 전에 이미 손절 자리까지 내려갔다면 무효
        if lo[Hi + 1:t + 1].min(initial=np.inf) <= stop:
            continue
        up_vol = vol[Li:Hi + 1].mean()
        pb_vol = vol[Hi + 1:t + 1].mean() if t > Hi else np.nan
        out.append(Setup(t=t, side=1, stop=stop, target=H, kind="limit", limit=entry,
                         expiry=expiry, cancel_beyond=H, ref_entry=entry,
                         meta={"rr": (H - entry) / (entry - stop),
                               "vol_ok": bool(pb_vol < up_vol) if not np.isnan(pb_vol) else False}))
    return out


# ───────────────────────── ③ 추세 꺾임 따라가기 ─────────────────────────
def breakout_setups(ctx: Context, stop_buffer_atr: float = 0.0) -> tuple[list[Setup], np.ndarray]:
    """
    추세 상태가 하락/미정 → 상승으로 바뀌는 봉(종가가 직전 스윙 고점 돌파)에서 매수.
      손절: 최근 스윙 저점, 이후 새 스윙 저점이 생길 때마다 손절을 끌어올림(추적 손절)
            stop_buffer_atr > 0 이면 스윙 저점보다 ATR×배수만큼 더 아래에 손절 (흔들림 여유)
      목표: 없음 (추세가 꺾여 손절에 걸릴 때까지 보유)
    volume 필터 정의: 돌파 봉 거래량이 평소의 1.3배 이상 (와이코프 SOS: 힘 있는 돌파)
    """
    df, lv = ctx.df, ctx.lv
    cl, vol = df["close"].to_numpy(), df["volume"].to_numpy()
    a = np.nan_to_num(ctx.atr, nan=0.0)
    trail = lv["sl"].to_numpy() - stop_buffer_atr * a
    out = []
    for t in range(1, len(df)):
        if ctx.state[t] == 1 and ctx.state[t - 1] != 1 and not np.isnan(trail[t]) and trail[t] < cl[t]:
            out.append(Setup(t=t, side=1, stop=trail[t], target=None, kind="market", ref_entry=cl[t],
                             meta={"rr": np.nan,
                                   "vol_ok": bool(vol[t] >= 1.3 * ctx.vol_avg[t])
                                   if not np.isnan(ctx.vol_avg[t]) else False}))
    return out, trail


# ───────────────────────── 필터 ─────────────────────────
def _pass(ctx: Context, s: Setup, f: str) -> bool:
    t = s.t
    if f == "htf":
        return ctx.htf is not None and ctx.htf[t] == 1
    if f == "discount":
        hi, lo = ctx.range_hi[t], ctx.range_lo[t]
        if np.isnan(hi) or hi <= lo:
            return False
        return (s.ref_entry - lo) / (hi - lo) < 0.5
    if f == "volume":
        return bool(s.meta.get("vol_ok", False))
    if f == "fvg":
        lo_b, hi_b = s.stop, s.ref_entry
        return any(z_lo <= hi_b and z_hi >= lo_b for z_lo, z_hi, born in ctx.fvg[t] if born < t)
    raise KeyError(f"알 수 없는 필터: {f}")


def apply_filters(ctx: Context, setups: list[Setup], filters: list[str]) -> list[Setup]:
    return [s for s in setups if all(_pass(ctx, s, f) for f in filters)]


STRATEGY_NAMES = {
    "sweep": "① 가짜 돌파 후 되돌림",
    "ote": "② 상승 추세 눌림목(OTE)",
    "breakout": "③ 추세 꺾임 따라가기",
}

FILTER_NAMES = {
    "htf": "큰 시간봉 상승 추세",
    "discount": "싼 구간(아래쪽 절반)",
    "volume": "와이코프 거래량",
    "fvg": "빈 가격 구간 겹침",
}


def make_setups(ctx: Context, name: str) -> tuple[list[Setup], np.ndarray | None]:
    if name == "sweep":
        return sweep_setups(ctx), None
    if name == "ote":
        return ote_setups(ctx), None
    if name == "breakout":
        return breakout_setups(ctx)
    raise KeyError(name)
