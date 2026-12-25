"""매달 매매 대상 선정 규칙 검증 (인터넷 없이): python tests/test_universe.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptobt import universe as uv  # noqa: E402


def qv_of(start, end, **first):
    """first: 코인=거래대금 (그 값으로 전 기간) 또는 (거래대금, 상장 달)."""
    idx = pd.date_range(start, end, freq="MS")
    out = {}
    for name, v in first.items():
        val, since = v if isinstance(v, tuple) else (v, start)
        out[f"{name}USDT"] = pd.Series(float(val), index=idx).where(idx >= pd.Timestamp(since))
    return pd.DataFrame(out)


def test_non_coins_are_dropped():
    qv = qv_of("2026-01-01", "2026-12-01", BTC=9, XAUT=8, U=7, USDC=6, NVDAB=(5, "2026-06-01"), BNB=4, SHIB=3, ARB=2)
    assert set(uv.clean(qv).columns) == {"BTCUSDT", "BNBUSDT", "SHIBUSDT", "ARBUSDT"}


def test_real_coins_kept():
    qv = qv_of("2019-01-01", "2019-12-01", BTC=9, BCHABC=5, BCHSV=4)
    assert {"BCHABCUSDT", "BCHSVUSDT"} <= set(uv.clean(qv).columns)


def test_reused_name_is_split():
    q = uv.clean(qv_of("2022-01-01", "2022-12-01", LUNA=5))
    old, new = q["LUNAOLDUSDT"], q["LUNAUSDT"]
    assert old.last_valid_index() == pd.Timestamp("2022-05-01")
    assert new.first_valid_index() == pd.Timestamp("2022-06-01")
    months = pd.date_range("2022-04-01", "2022-12-01", freq="MS")
    end = {"LUNAOLDUSDT": pd.Timestamp("2022-05-13"), "LUNAUSDT": pd.Timestamp("2022-12-31")}
    u = uv.universe(q, 5, months, set(q.columns), end)
    assert u[pd.Timestamp("2022-05-01")] == ["LUNAOLDUSDT"]
    assert u[pd.Timestamp("2022-06-01")] == u[pd.Timestamp("2022-08-01")] == []  # 새 코인은 3개월을 채워야 함
    assert u[pd.Timestamp("2022-09-01")] == ["LUNAUSDT"]


def test_split_prices_do_not_mix():
    idx = pd.date_range("2022-05-01", "2022-06-30", freq="D")
    raw = pd.DataFrame({"close": np.where(idx < pd.Timestamp("2022-05-14"), 0.0001, 9.0)}, index=idx)
    raw = raw[(idx < pd.Timestamp("2022-05-14")) | (idx >= pd.Timestamp("2022-05-31"))]
    orig = uv._load_raw
    uv._load_raw = lambda *a, **k: raw
    try:
        assert (uv.load_any("LUNAOLDUSDT")["close"] < 1).all()
        assert (uv.load_any("LUNAUSDT")["close"] > 1).all()
    finally:
        uv._load_raw = orig


def test_unknown_peg_is_replaced_by_next_coin():
    qv = uv.clean(qv_of("2026-01-01", "2026-06-01", BTC=9, NEWUSD=8, SOL=7))
    days = pd.date_range("2026-01-01", "2026-05-31", freq="D")
    closes = {"NEWUSDUSDT": pd.Series(np.where(np.arange(len(days)) % 2, 1.0, 1.001), index=days),
              "BTCUSDT": pd.Series(np.linspace(100, 160, len(days)), index=days),
              "SOLUSDT": pd.Series(np.linspace(50, 90, len(days)), index=days)}
    m = pd.Timestamp("2026-06-01")
    assert uv.universe(qv, 2, [m], set(qv.columns), None, closes)[m] == ["BTCUSDT", "SOLUSDT"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
