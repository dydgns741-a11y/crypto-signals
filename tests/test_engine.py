"""엔진 체결 규칙 검사 (가짜 데이터). 실행: python -m pytest tests  또는  python tests/test_engine.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptobt.engine import Setup, simulate  # noqa: E402
from cryptobt import structure as stc  # noqa: E402


def make(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="4h")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0)


def test_market_target():
    df = make([[100, 101, 99, 100], [100, 103, 99.5, 102], [102, 111, 101, 110], [110, 111, 109, 110]])
    s = Setup(t=0, side=1, stop=95, target=110)
    r = simulate(df, [s], risk=0.01, fee=0, slippage=0)
    t = r.trades.iloc[0]
    assert t.reason == "target" and t.entry == 100 and t.exit == 110
    assert abs(t.R - 2.0) < 1e-9          # (110-100)/(100-95) = 2R
    assert abs(r.equity.iloc[-1] - 1.02) < 1e-9  # 1% 위험 × 2R = +2%


def test_stop_and_target_same_bar_is_stop():
    df = make([[100, 101, 99, 100], [100, 120, 90, 100], [100, 100, 100, 100]])
    r = simulate(df, [Setup(t=0, side=1, stop=95, target=110)], fee=0, slippage=0)
    assert r.trades.iloc[0].reason == "stop"
    assert abs(r.trades.iloc[0].R + 1) < 1e-9


def test_gap_through_stop_uses_open():
    df = make([[100, 101, 99, 100], [100, 101, 99, 100], [90, 91, 89, 90]])
    r = simulate(df, [Setup(t=0, side=1, stop=95, target=120)], fee=0, slippage=0)
    t = r.trades.iloc[0]
    assert t.exit == 90 and abs(t.R + 2) < 1e-9


def test_limit_fill_and_cancel():
    df = make([[100, 101, 99, 100], [100, 100, 96, 97], [97, 106, 97, 105]])
    s = Setup(t=0, side=1, stop=94, target=105, kind="limit", limit=97, expiry=5, cancel_beyond=105)
    r = simulate(df, [s], fee=0, slippage=0)
    t = r.trades.iloc[0]
    assert t.entry == 97 and t.reason == "target"
    # 체결 전에 취소 가격을 넘으면 주문 취소
    df2 = make([[100, 101, 99, 100], [100, 106, 99, 105], [105, 105, 90, 95]])
    r2 = simulate(df2, [s], fee=0, slippage=0)
    assert len(r2.trades) == 0


def test_position_cap_no_leverage():
    df = make([[100, 101, 99, 100], [100, 101, 99.95, 100], [100, 105, 100, 105]])
    # 손절폭이 0.1%면 1% 위험 = 자산 10배 → 1배로 제한되어야 함
    r = simulate(df, [Setup(t=0, side=1, stop=99.9, target=105)], fee=0, slippage=0)
    assert abs(r.equity.iloc[-1] - 1.05) < 1e-9


def test_pivots_no_lookahead():
    h = np.array([1, 2, 5, 2, 1, 1, 1], float)
    df = pd.DataFrame({"open": h, "high": h, "low": h - 0.5, "close": h, "volume": 1.0},
                      index=pd.date_range("2024", periods=7, freq="D"))
    lv = stc.swing_levels(df, k=2)
    assert np.isnan(lv["sh"].iloc[3])   # 2번 봉 고점은 4번 봉이 끝나야 확정
    assert lv["sh"].iloc[4] == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
