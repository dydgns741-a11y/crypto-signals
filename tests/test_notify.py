"""늦은 알림·실행 여부 판단 검증 (인터넷·텔레그램 없이): python tests/test_notify.py"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptobt import due, notify as nt  # noqa: E402
from cryptobt.signals import KST, State  # noqa: E402

T = pd.Timestamp
STEP = pd.Timedelta(hours=4)


def state(close, bear=(), holds=(), entries=(), closed=(), delay="10min"):
    """close: 마지막 봉 마감(한국시간). bear: 하락장인 봉의 마감 시각(한국시간)들.
    holds·closed: (코인, 진입 시각 한국시간)."""
    close = T(close)
    ends = pd.date_range(end=close, periods=60, freq="4h")
    b = pd.Series(np.isin(ends, [T(x) for x in bear]), index=ends - STEP - KST)
    H = pd.DataFrame([{"coin": c + "USDT", "entry_time": T(t) - KST, "entry": 100.0, "stop": 90.0, "last": 105.0,
                       "setting": "5/3", "acct_weight": 0.05, "acct_risk": 0.001} for c, t in holds])
    E = pd.DataFrame([{"coin": c + "USDT", "setting": "5/3", "stop": 90.0, "last": 100.0, "blocked": False,
                       "acct_weight": 0.05} for c in entries])
    X = pd.DataFrame([{"coin": c + "USDT", "entry_time": T(t) - KST, "reason": "stop"} for c, t in closed])
    days = pd.date_range("2026-01-01", periods=120)
    px = pd.Series(100.0, index=days)
    return State(now_kst=close + pd.Timedelta(delay), bar_open_kst=close - STEP, bar_close_kst=close,
                 bear=bool(b.iloc[-1]), flip=bool(b.iloc[-1] and not b.iloc[-2]), btc_close=px,
                 btc_sma100=px.rolling(100).mean(), holds=H, entries=E, equity=px, btc_hold=px, hist=X, bear_series=b)


def text(s, prev):
    cur = nt.snapshot(s)
    return "\n".join(nt.build_messages(s, prev, cur)), cur


def prev(bar, daily, **kw):
    return {"bar": bar, "bear": False, "flip": False, "holds": {}, "stops": {}, "entries": [], "daily": daily, **kw}


def test_nothing_new_is_silent():
    assert text(state("2026-12-10 13:00"), prev("2026-12-10 09:00", "2026-12-10"))[0] == ""


def test_on_time_messages_have_no_late_mark():
    msg, _ = text(state("2026-12-10 13:00", entries=["SOL"]), prev("2026-12-10 09:00", "2026-12-10"))
    assert "다음 4시간봉 시가에 살 코인" in msg and "SOL" in msg and "늦은" not in msg and "⏰" not in msg
    # 지난 봉에서 이미 알린 매수가 체결된 것은 늦은 알림이 아님
    msg, _ = text(state("2026-12-10 17:00", holds=[("SOL", "2026-12-10 13:00")]),
                  prev("2026-12-10 13:00", "2026-12-10", entries=["SOL"]))
    assert "➕ 새로 보유: SOL" in msg and "늦은" not in msg


def test_late_run_of_same_bar_is_marked():
    msg, _ = text(state("2026-12-10 13:00", entries=["SOL"], delay="190min"), prev("2026-12-10 09:00", "2026-12-10"))
    assert "늦은 알림: 매수 신호 (약 3시간 전" in msg


def test_skipped_buy_is_reported_once():
    s = state("2026-12-11 01:00", holds=[("SOL", "2026-12-10 17:00")], closed=[("UNI", "2026-12-10 17:00")])
    msg, cur = text(s, prev("2026-12-10 13:00", "2026-12-10"))
    assert "봉 2개를 건너뛰" in msg and "SOL: 12-10 17:00에" in msg and "+5.0%" in msg
    assert "새로 보유" not in msg and "이미 판 코인: UNI" in msg
    assert text(s, cur)[0] == ""  # 같은 봉을 다시 돌려도 또 보내지 않음


def test_skipped_bear_flip_is_reported():
    p = prev("2026-12-10 13:00", "2026-12-10", holds={"SOL": 0.05})
    msg, _ = text(state("2026-12-11 01:00", bear=["2026-12-10 21:00", "2026-12-11 01:00"]), p)
    assert "늦은 알림: 12-10 21:00 봉에 하락장으로" in msg and "전부 매도" in msg
    msg, _ = text(state("2026-12-11 01:00", bear=["2026-12-10 17:00"]), p)
    assert "다시 풀렸습니다" in msg


def test_morning_summary_catches_up():
    msg, cur = text(state("2026-12-10 13:00"), prev("2026-12-10 05:00", "2026-12-09"))
    assert "늦은 알림: 12-10 아침분" in msg and cur["daily"] == "2026-12-10"
    msg, cur = text(state("2026-12-10 09:00"), prev("2026-12-10 05:00", "2026-12-09"))
    assert "📋 현황: 시장" in msg and cur["daily"] == "2026-12-10"
    # 새벽에 전날 아침분을 늦게 보내도, 그날 아침 9시 현황은 따로 나감
    msg, cur = text(state("2026-12-11 05:00"), prev("2026-12-10 05:00", "2026-12-09"))
    assert "12-10 아침분" in msg
    assert "📋 현황: 시장" in text(state("2026-12-11 09:00"), cur)[0]


def test_due():
    now = datetime(2026, 12, 26, 8, 7, tzinfo=timezone.utc)  # 한국 17:07
    assert due.last_close(now) == "2026-12-26 17:00"
    assert due.last_close(datetime(2026, 12, 26, 15, 59, tzinfo=timezone.utc)) == "2026-12-26 21:00"
    assert due.last_close(datetime(2026, 12, 26, 16, 0, tzinfo=timezone.utc)) == "2026-12-27 01:00"
    assert due.is_due(now, {"bar": "2026-12-26 13:00", "version": "a"}, "a")[0]
    assert not due.is_due(now, {"bar": "2026-12-26 17:00", "version": "a"}, "a")[0]
    assert due.is_due(now, {"bar": "2026-12-26 17:00", "version": "a"}, "b")[0]
    assert due.is_due(now, None, "a")[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
