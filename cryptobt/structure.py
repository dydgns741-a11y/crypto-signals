"""시장 구조 도구: 스윙 고점/저점, 추세 상태, 빈 가격 구간(FVG), 큰 시간봉 추세.

중요한 원칙 — 미래 데이터 사용 금지:
  스윙 고점은 '좌우 k봉보다 높은 봉'인데, 오른쪽 k봉이 지나야 확정된다.
  그래서 i번째 봉의 스윙은 i+k번째 봉이 끝난 뒤에야 '알게 된' 것으로 처리한다.
  아래 함수들이 돌려주는 t번째 행의 값은 모두 't번째 봉 종가 시점에 알 수 있는 정보'다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_pivots(high: np.ndarray, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """i번째 봉이 좌우 k봉 중 가장 높으면(낮으면) 스윙 고점(저점)."""
    n = len(high)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        wh = high[i - k:i + k + 1]
        wl = low[i - k:i + k + 1]
        if wh.argmax() == k:
            ph[i] = True
        if wl.argmin() == k:
            pl[i] = True
    return ph, pl


def swing_levels(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """
    각 봉 시점에서 '이미 확정된' 최근 스윙 고점/저점과 그 직전 스윙을 기록한다.
      sh, sh_i   : 가장 최근 확정 스윙 고점 가격과 위치(봉 번호)
      psh, psh_i : 그 이전 스윙 고점
      sl, sl_i / psl, psl_i : 스윙 저점도 동일
    """
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    n = len(df)
    ph, pl = find_pivots(h, l, k)
    out = {c: np.full(n, np.nan) for c in ["sh", "psh", "sl", "psl"]}
    idx = {c: np.full(n, -1, dtype=int) for c in ["sh_i", "psh_i", "sl_i", "psl_i"]}
    sh = psh = sl = psl = np.nan
    sh_i = psh_i = sl_i = psl_i = -1
    for t in range(n):
        i = t - k  # t번째 봉이 끝나면 i번째 봉의 스윙 여부가 확정됨
        if i >= 0 and ph[i]:
            psh, psh_i, sh, sh_i = sh, sh_i, h[i], i
        if i >= 0 and pl[i]:
            psl, psl_i, sl, sl_i = sl, sl_i, l[i], i
        out["sh"][t], out["psh"][t], out["sl"][t], out["psl"][t] = sh, psh, sl, psl
        idx["sh_i"][t], idx["psh_i"][t], idx["sl_i"][t], idx["psl_i"][t] = sh_i, psh_i, sl_i, psl_i
    return pd.DataFrame({**out, **idx}, index=df.index)


def trend_state(df: pd.DataFrame, lv: pd.DataFrame) -> np.ndarray:
    """
    추세 꺾임(MSB) 기준 추세 상태.
      +1 상승: 종가가 최근 스윙 고점을 돌파한 뒤 아직 최근 스윙 저점을 깨지 않음
      -1 하락: 종가가 최근 스윙 저점을 깬 뒤 아직 최근 스윙 고점을 돌파하지 않음
       0 미정: 아직 어느 쪽도 발생하지 않음 (데이터 초반)
    """
    c = df["close"].to_numpy()
    sh = lv["sh"].to_numpy()
    sl = lv["sl"].to_numpy()
    st = np.zeros(len(c), dtype=int)
    s = 0
    for t in range(len(c)):
        if not np.isnan(sh[t]) and c[t] > sh[t]:
            s = 1
        elif not np.isnan(sl[t]) and c[t] < sl[t]:
            s = -1
        st[t] = s
    return st


def atr(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    prev = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


def bullish_fvg_zones(df: pd.DataFrame, max_age: int = 100) -> list[list[tuple[float, float, int]]]:
    """
    상승 빈 가격 구간(FVG): 3개 캔들 중 1번 캔들 고가 < 3번 캔들 저가 → 그 사이가 빈 구간.
    각 봉 t에서 '아직 메워지지 않았고 max_age봉 이내에 생긴' 구간 목록 [(아래, 위, 생성봉)]을 돌려준다.
    구간 아래쪽 가격까지 가격이 내려오면 메워진 것으로 보고 목록에서 뺀다.
    """
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    n = len(df)
    active: list[tuple[float, float, int]] = []
    result: list[list[tuple[float, float, int]]] = []
    for t in range(n):
        # 이번 봉 저가로 메워진 구간 제거, 오래된 구간 제거
        active = [z for z in active if l[t] > z[0] and t - z[2] <= max_age]
        if t >= 2 and h[t - 2] < l[t]:
            active.append((h[t - 2], l[t], t))
        result.append(list(active))
    return result


def htf_trend_on_base(base: pd.DataFrame, htf: pd.DataFrame, base_step: pd.Timedelta,
                      htf_step: pd.Timedelta, k: int = 3) -> np.ndarray:
    """
    큰 시간봉(예: 일봉/주봉)의 추세 상태를 작은 시간봉 각 봉에 붙인다.
    작은 봉 t의 종가 시점까지 '이미 마감된' 큰 봉의 정보만 사용한다.
    """
    lv = swing_levels(htf, k)
    st = pd.Series(trend_state(htf, lv), index=htf.index + htf_step, name="htf")  # 큰 봉 마감 시각
    base_close = pd.DataFrame({"t": base.index + base_step})
    merged = pd.merge_asof(base_close, st.rename_axis("t").reset_index(), on="t", direction="backward")
    return merged["htf"].fillna(0).astype(int).to_numpy()
