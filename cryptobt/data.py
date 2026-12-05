"""Binance 공개 API에서 캔들(OHLCV) 데이터를 받아 CSV로 캐시한다. API 키 불필요.

지원 시간 단위 예: 1h, 4h, 1d, 1w
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

# 시세 전용 공개 주소를 먼저 사용 (미국 서버인 GitHub Actions에서도 접속 가능). 실패하면 기본 주소로 재시도.
BASE_URLS = ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LIMIT = 1000  # Binance 최대 반환 개수

INTERVALS = {
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(weeks=1),
}

# 연환산에 쓰는 1년당 봉 개수 (크립토는 365일 24시간 거래)
PERIODS_PER_YEAR = {"1h": 365 * 24, "4h": 365 * 6, "1d": 365, "1w": 52}


def _to_ms(ts: str | pd.Timestamp) -> int:
    return int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _get_batch(params: dict) -> list:
    last_err = None
    for url in BASE_URLS:
        for attempt in range(3):
            try:
                resp = requests.get(url, params=params, timeout=20)
                if resp.status_code in (403, 451):  # 지역 차단 → 다음 주소
                    last_err = requests.HTTPError(f"{resp.status_code} {url}")
                    break
                resp.raise_for_status()
                return resp.json()
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                time.sleep(1 + attempt)
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 400:
                    raise  # 잘못된 심볼 등은 재시도해도 같음
                last_err = e
                time.sleep(1 + attempt)
    raise RuntimeError(f"바이낸스 데이터 요청 실패: {last_err}")


def fetch_klines(symbol: str, interval: str = "1d", start: str = "2017-01-01",
                 end: str | None = None) -> pd.DataFrame:
    """Binance에서 [start, end] 구간의 캔들을 페이지 단위로 모두 받아온다."""
    if interval not in INTERVALS:
        raise ValueError(f"지원하지 않는 시간 단위: {interval} (가능: {', '.join(INTERVALS)})")
    start_ms = _to_ms(start)
    end_ms = _to_ms(end) if end else int(time.time() * 1000)
    rows: list[list] = []
    while start_ms < end_ms:
        batch = _get_batch({"symbol": symbol.upper(), "interval": interval,
                            "startTime": start_ms, "endTime": end_ms, "limit": LIMIT})
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1][0] + 1
        if len(batch) < LIMIT:
            break
        time.sleep(0.15)  # rate limit 여유

    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        raise ValueError(f"{symbol} {interval} 데이터를 받지 못했습니다. 심볼명을 확인하세요 (예: BTCUSDT).")
    df["date"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("date")[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float)
    df = df[~df.index.duplicated()]
    # 아직 마감되지 않은 마지막 캔들 제거 (미완성 봉으로 신호가 나는 것 방지)
    if len(df) and df.index[-1] + INTERVALS[interval] > _now():
        df = df.iloc[:-1]
    return df


def load(symbol: str, start: str = "2017-01-01", end: str | None = None,
         refresh: bool = False, interval: str = "1d") -> pd.DataFrame:
    """캐시가 있으면 읽고, 부족한 최신 구간만 추가로 받아 병합한다."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{symbol.upper()}_{interval}.csv"
    step = INTERVALS[interval]
    df = None
    if path.exists() and not refresh:
        cached = pd.read_csv(path, index_col="date", parse_dates=True)
        # 캐시 시작일이 요청보다 늦어도(상장일이 늦은 코인 등) 캐시를 그대로 쓴다.
        # 더 과거 데이터가 필요하면 --refresh 로 다시 받는다.
        if len(cached):
            nxt = cached.index[-1] + step
            if nxt + step <= _now():
                try:
                    new = fetch_klines(symbol, interval, start=str(nxt))
                    cached = pd.concat([cached, new])
                    cached = cached[~cached.index.duplicated(keep="last")]
                except ValueError:
                    pass
            df = cached
    if df is None:
        df = fetch_klines(symbol, interval, start=start)
    df = df.sort_index()
    df.to_csv(path)
    return df.loc[start:end] if end else df.loc[start:]
