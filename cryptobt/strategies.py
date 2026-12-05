"""매매 전략.

각 전략은 OHLCV DataFrame과 파라미터를 받아 '목표 포지션' Series를 반환한다.
  1 = 롱(전액 매수), 0 = 현금, -1 = 숏 (allow_short=True일 때만)
값은 해당 일봉 '종가 시점'에 결정되며, 백테스트 엔진이 다음 봉부터 적용한다(미래참조 방지).

새 전략 추가: 함수를 만들고 STRATEGIES 딕셔너리에 (함수, 기본파라미터, 그리드) 로 등록.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind


def _hold_state(enter: pd.Series, exit_: pd.Series) -> pd.Series:
    """진입/청산 신호를 상태(1/0)로 변환. 진입 후 청산 신호가 나올 때까지 보유."""
    state = pd.Series(np.nan, index=enter.index)
    state[enter] = 1.0
    state[exit_ & ~enter] = 0.0
    return state.ffill().fillna(0.0)


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def sma_cross(df: pd.DataFrame, fast: int = 20, slow: int = 60,
              allow_short: bool = False) -> pd.Series:
    """골든/데드 크로스: 단기 이평 > 장기 이평이면 롱."""
    f, s = ind.sma(df["close"], fast), ind.sma(df["close"], slow)
    pos = pd.Series(np.where(f > s, 1.0, -1.0 if allow_short else 0.0), index=df.index)
    return pos.where(s.notna(), 0.0)


def ema_cross(df: pd.DataFrame, fast: int = 12, slow: int = 26,
              allow_short: bool = False) -> pd.Series:
    f, s = ind.ema(df["close"], fast), ind.ema(df["close"], slow)
    pos = pd.Series(np.where(f > s, 1.0, -1.0 if allow_short else 0.0), index=df.index)
    pos.iloc[:slow] = 0.0
    return pos


def rsi_reversion(df: pd.DataFrame, n: int = 14, lower: float = 30,
                  upper: float = 70) -> pd.Series:
    """RSI 과매도(lower 하향) 시 매수, 과매수(upper 상향) 시 청산."""
    r = ind.rsi(df["close"], n)
    return _hold_state(r < lower, r > upper)


def bollinger_breakout(df: pd.DataFrame, n: int = 20, k: float = 2.0) -> pd.Series:
    """종가가 상단 밴드 돌파 시 매수, 중심선 아래로 내려오면 청산."""
    bb = ind.bollinger(df["close"], n, k)
    return _hold_state(df["close"] > bb["upper"], df["close"] < bb["mid"])


def donchian_breakout(df: pd.DataFrame, entry: int = 20, exit: int = 10) -> pd.Series:
    """터틀 스타일: entry일 최고가 돌파 시 매수, exit일 최저가 이탈 시 청산."""
    up = df["high"].rolling(entry).max().shift(1)
    dn = df["low"].rolling(exit).min().shift(1)
    return _hold_state(df["close"] > up, df["close"] < dn)


def macd_trend(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """MACD 선이 시그널 위에 있고 0선 위면 롱."""
    m = ind.macd(df["close"], fast, slow, signal)
    pos = ((m["macd"] > m["signal"]) & (m["macd"] > 0)).astype(float)
    pos.iloc[:slow + signal] = 0.0
    return pos


def momentum(df: pd.DataFrame, lookback: int = 90) -> pd.Series:
    """시계열 모멘텀: lookback일 수익률이 양수면 롱."""
    ret = df["close"].pct_change(lookback)
    return (ret > 0).astype(float)


# 이름: (함수, 기본 파라미터, 최적화 그리드)
STRATEGIES: dict[str, tuple] = {
    "buy_and_hold": (buy_and_hold, {}, {}),
    "sma_cross": (sma_cross, {"fast": 20, "slow": 60},
                  {"fast": [5, 10, 20, 30, 50], "slow": [50, 60, 100, 150, 200]}),
    "ema_cross": (ema_cross, {"fast": 12, "slow": 26},
                  {"fast": [5, 9, 12, 20], "slow": [26, 50, 100]}),
    "rsi_reversion": (rsi_reversion, {"n": 14, "lower": 30, "upper": 70},
                      {"n": [7, 14, 21], "lower": [20, 25, 30, 35], "upper": [60, 65, 70, 75]}),
    "bollinger_breakout": (bollinger_breakout, {"n": 20, "k": 2.0},
                           {"n": [10, 20, 30, 50], "k": [1.5, 2.0, 2.5]}),
    "donchian_breakout": (donchian_breakout, {"entry": 20, "exit": 10},
                          {"entry": [10, 20, 30, 55], "exit": [5, 10, 20]}),
    "macd_trend": (macd_trend, {"fast": 12, "slow": 26, "signal": 9},
                   {"fast": [8, 12], "slow": [21, 26, 35], "signal": [5, 9]}),
    "momentum": (momentum, {"lookback": 90},
                 {"lookback": [20, 30, 60, 90, 120, 180]}),
}


def get(name: str):
    if name not in STRATEGIES:
        raise KeyError(f"알 수 없는 전략: {name}. 사용 가능: {', '.join(STRATEGIES)}")
    return STRATEGIES[name]
