"""생존 편향 점검 — '그때 기준'으로 코인을 골랐어도 운용안이 통했을까?

지금 코인 13개는 '오늘 살아남은 유명 코인'으로 고른 것이라, 과거 성과가 부풀려졌을 수 있다
(2018년엔 LUNA·FTT 같은 나중에 무너진 코인도 후보였음). 그래서:
  - 바이낸스 공개 보관소(data.binance.vision)에서 상장 폐지된 코인까지 포함한 USDT 거래쌍 전체 목록을 받고
  - 매달 '직전 3개월 거래대금(USDT 기준) 상위 N개'를 그 달의 매매 대상으로 정한다 (그때 알 수 있던 정보만 사용)
  - 신규 매수는 그 달 대상 코인에서만. 이미 산 코인은 대상에서 빠져도 손절가까지 들고 감
  - 상장 폐지된 코인은 마지막 거래 가격에 매도
진입·손절·12개 설정·하락장 스위치는 지금 운용안과 같음.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import data
from . import portfolio as pf
from .defense import btc_daily_full, regimes
from .portfolio_study import COINS
from .walkforward import HTF_KS, KS

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION = "https://data.binance.vision/"
UDIR = data.DATA_DIR / "universe"
REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RECENT = "2024-04-01"
LOOKBACK = 3  # 거래대금 순위에 쓰는 직전 개월 수

# 코인이 아닌 것: 달러·유로 연동 코인, 금 연동, 같은 코인의 포장판, 레버리지 토큰, 주식 토큰
STABLE = {"USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "USDS", "USDSB", "UST", "SUSD", "AEUR", "EUR",
          "EURI", "GBP", "AUD", "USD1", "XUSD", "BFUSD", "USDE", "RLUSD", "PAXG", "WBTC", "WBETH", "BKRW",
          "IDRT", "BIDR", "TRY", "BRL", "ZAR", "UAH", "NGN", "RUB", "PYUSD", "USTC",
          "XAUT", "USDG", "FRAX", "EURC", "U", "RWUSD", "KGST", "BNSOL"}
LEVER = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")
# 주식·ETF 토큰(NVDAB, SPYB …): 이름이 B로 끝나고 2026-06 이후 상장. BNB·SHIB·ARB 등은 그 전에 상장돼 걸리지 않음.
# (이후 상장되는 진짜 코인 이름이 B로 끝나면 같이 빠질 수 있음 — 잘못 넣는 것보다 빼는 쪽이 안전)
STOCK_FROM = pd.Timestamp("2026-06-01")
# 목록에 없는 새 연동 코인도 거르기: 직전 LOOKBACK 개월 일봉 종가의 최고/최저 차이가 이보다 작으면 제외
PEG_RANGE = 0.05
# 같은 심볼을 다른 코인이 이어받은 경우: 이 시각 전 = 옛 코인(이름 뒤에 OLD), 후 = 새 코인
SPLIT = {"LUNAUSDT": pd.Timestamp("2022-05-20")}
# 예전에 '코인 아님'으로 잘못 빼 두었던 진짜 코인 — 이미 저장된 거래대금 파일에 없으면 채워 넣음
RESTORED = ("BCHABCUSDT", "BCHSVUSDT", "ERDUSDT")

_sess = requests.Session()


def _get(url, **kw):
    for i in range(4):
        try:
            r = _sess.get(url, timeout=30, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 3:
                raise
    return None


def _ls(prefix: str) -> list[str]:
    out, marker = [], ""
    while True:
        t = _get(S3, params={"prefix": prefix, "delimiter": "/", "marker": marker}).text
        ps = re.findall(r"<Prefix>([^<]+)</Prefix>", t)[1:] + re.findall(r"<Key>([^<]+)</Key>", t)
        out += ps
        if "<IsTruncated>true</IsTruncated>" not in t:
            return out
        nm = re.findall(r"<NextMarker>([^<]+)</NextMarker>", t)
        marker = nm[0] if nm else ps[-1]


def candidates() -> list[str]:
    path = UDIR / "symbols.json"
    if path.exists():
        return json.loads(path.read_text())
    syms = [p.rstrip("/").split("/")[-1] for p in _ls("data/spot/monthly/klines/")]
    out = sorted(s for s in syms if s.endswith("USDT") and not LEVER.search(s) and s[:-4] not in STABLE)
    UDIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def active() -> set[str]:
    path = UDIR / "active.json"
    if path.exists() and (datetime.now().timestamp() - path.stat().st_mtime) < 86400 * 3:
        return set(json.loads(path.read_text()))
    info = _get("https://data-api.binance.vision/api/v3/exchangeInfo", params={"permissions": "SPOT"}).json()
    out = sorted(s["symbol"] for s in info["symbols"] if s["status"] == "TRADING" and s["quoteAsset"] == "USDT")
    path.write_text(json.dumps(out))
    return set(out)


def _read_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0]).decode()
    df = pd.read_csv(io.StringIO(raw), header=None)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():  # 머리글 줄이 있는 파일
        df = df.iloc[1:].astype(float)
    t = df[0].astype("int64")
    unit = np.where(t > 10**14, "us", "ms")[0]  # 2025년부터 마이크로초 단위
    out = pd.DataFrame({"open": df[1], "high": df[2], "low": df[3], "close": df[4], "volume": df[5],
                        "quote_volume": df[7]}).astype(float)
    out.index = pd.to_datetime(t, unit=str(unit))
    out.index.name = "date"
    return out


def vision_klines(sym: str, itv: str) -> pd.DataFrame:
    keys = [k for k in _ls(f"data/spot/monthly/klines/{sym}/{itv}/") if k.endswith(".zip")]
    with ThreadPoolExecutor(8) as ex:
        parts = [p for p in ex.map(lambda k: _get(VISION + k), keys) if p is not None]
    if not parts:
        return pd.DataFrame()
    df = pd.concat([_read_zip(p.content) for p in parts]).sort_index()
    return df[~df.index.duplicated(keep="last")]


# ---- 1) 월별 거래대금 ----

def _api_monthly(sym: str) -> pd.Series:
    try:
        rows = data._get_batch({"symbol": sym, "interval": "1M", "startTime": data._to_ms("2017-01-01"), "limit": 1000})
    except Exception:
        return pd.Series(dtype=float)
    return pd.Series({pd.to_datetime(r[0], unit="ms"): float(r[7]) for r in rows})


def _vision_monthly(sym: str, skip: set) -> pd.Series:
    keys = [k for k in _ls(f"data/spot/monthly/klines/{sym}/1mo/") if k.endswith(".zip")]
    out = {}
    for k in keys:
        m = pd.Timestamp(re.search(r"(\d{4}-\d{2})\.zip$", k).group(1))
        if m in skip:
            continue
        r = _get(VISION + k)
        if r is not None:
            d = _read_zip(r.content)
            if len(d):
                out[m] = float(d["quote_volume"].sum())
    return pd.Series(out, dtype=float)


def _ok(s: str) -> bool:
    return s.endswith("USDT") and not LEVER.search(s) and s[:-4] not in STABLE


def _old(sym: str) -> str:
    return f"{sym[:-4]}OLDUSDT"


def clean(qv: pd.DataFrame) -> pd.DataFrame:
    """매매 대상 후보만 남긴 월 거래대금: 코인이 아닌 것을 빼고, 이름을 이어받은 코인은 옛것·새것으로 나눔."""
    def stock(c):
        return c.endswith("BUSDT") and qv[c].first_valid_index() >= STOCK_FROM
    out = qv[[c for c in qv.columns if _ok(c) and qv[c].notna().any() and not stock(c)]].copy()
    for s, t in SPLIT.items():
        if s in out:
            m = t.normalize().replace(day=1)  # 바뀐 달은 옛 코인 몫 → 새 코인은 다음 달부터 3개월을 채워야 후보
            out[_old(s)] = out[s].where(out.index <= m)
            out[s] = out[s].where(out.index > m)
    return out


def relisted() -> set[str]:
    """지금 거래 중이지만 예전에 같은 이름의 다른 코인이 있던 심볼 (예: LUNA). 옛 기록은 보관소에서."""
    path = UDIR / "relisted.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def monthly_volume(log=print, refresh: bool = True) -> pd.DataFrame:
    """코인별 월 거래대금(USDT). 처음엔 전체를 받고, 이후엔 달이 바뀌면 거래 중인 코인만 바이낸스 API로 갱신."""
    path, rpath = UDIR / "monthly_qv.csv", UDIR / "relisted.json"
    this_month = pd.Timestamp.now().normalize().replace(day=1)
    if path.exists() and rpath.exists():
        qv = pd.read_csv(path, index_col=0, parse_dates=True)
        lost = [s for s in RESTORED if s not in qv]
        if lost:
            log(f"  빠져 있던 코인 거래대금 추가: {', '.join(s[:-4] for s in lost)}")
            add = pd.DataFrame({s: _vision_monthly(s, set()) for s in lost})
            qv = qv.join(add.reindex(qv.index))
            qv.to_csv(path)
        if refresh and qv.index.max() < this_month:
            act = sorted(s for s in active() if _ok(s))
            log(f"  월 거래대금 갱신 (거래 중 {len(act)}개)")
            with ThreadPoolExecutor(8) as ex:
                new = pd.DataFrame(dict(zip(act, ex.map(_api_monthly, act))))
            new = new.loc[:, [c for c in new.columns if new[c].notna().any()]]
            for c in relisted() & set(new.columns):  # 재상장 코인은 새 코인 기록만 덮어씀
                new[c] = new[c].where(new.index >= new[c].first_valid_index())
            qv = new.combine_first(qv).sort_index()
            qv.to_csv(path)
        return qv
    syms, act = candidates(), active()
    syms = sorted(set(syms) | {s for s in act if _ok(s)})
    log(f"  후보 {len(syms)}개 (현재 거래 중 {len(act & set(syms))}개) — 월별 거래대금 받는 중")
    rel = []

    def one(s):
        api = _api_monthly(s) if s in act else pd.Series(dtype=float)
        vis = _vision_monthly(s, set(api.index))  # 바이낸스 API에 없는 달만 보관소에서 (폐지·재상장 코인)
        if len(api) and len(vis) and vis.index.min() < api.index.min() - pd.Timedelta(days=40):
            rel.append(s)
        return s, pd.concat([api, vis]).sort_index()
    with ThreadPoolExecutor(12) as ex:
        res = dict(ex.map(one, syms))
    df = pd.DataFrame({s: v for s, v in res.items() if len(v)}).sort_index()
    df.to_csv(path)
    rpath.write_text(json.dumps(sorted(rel)))
    return df


def _pegged(close: pd.Series | None, m: pd.Timestamp) -> bool:
    """m 달 직전 LOOKBACK 개월 동안 가격이 거의 움직이지 않았는지 (달러 등 연동 코인)."""
    if close is None:
        return False
    w = close[(close.index < m) & (close.index >= m - pd.DateOffset(months=LOOKBACK))]
    return len(w) >= 30 and w.max() / w.min() - 1 < PEG_RANGE


def universe(qv: pd.DataFrame, n: int, months: pd.DatetimeIndex, usable: set[str],
             data_end: dict | None = None, closes: dict | None = None) -> dict[pd.Timestamp, list[str]]:
    """그 달 매매 대상 = 직전 LOOKBACK 개월 거래대금 합 상위 n개 (그 기간 내내 거래된 코인만).
    data_end: 코인별 가격 데이터 마지막 시각 — 그 달이 오기 전에 끝난 코인(폐지·이름 재사용)은 제외.
    closes: 코인별 일봉 종가 — 가격이 고정된 연동 코인을 거르는 데 씀."""
    out = {}
    for m in months:
        win = qv.loc[(qv.index < m) & (qv.index >= m - pd.DateOffset(months=LOOKBACK))]
        if len(win) < LOOKBACK:
            out[m] = []
            continue
        ok = win.notna().all() & (win > 0).all()
        tot = win.sum()[ok]
        tot = tot[[c for c in tot.index if c in usable and _ok(c)
                   and (data_end is None or data_end.get(c, m) >= m)]]
        picks = []
        for c in tot.sort_values(ascending=False).index:
            if len(picks) == n:
                break
            if not _pegged((closes or {}).get(c), m):
                picks.append(c)
        out[m] = picks
    return out


def _ready(names, interval: str, log) -> tuple[list[str], dict, dict]:
    """가격 데이터가 충분한 코인만. 반환: (코인, 데이터 마지막 시각, 일봉 종가)."""
    usable, data_end, closes = [], {}, {}
    for s in names:
        try:
            d4, d1 = load_any(s, interval=interval), load_any(s, interval="1d")
        except Exception as e:
            log(f"    {s} 건너뜀: {e}")
            continue
        if len(d4) >= 300 and len(d1) >= 60:
            usable.append(s)
            data_end[s], closes[s] = d4.index[-1], d1["close"]
    return usable, data_end, closes


def plan(n: int = 13, interval: str = "4h", log=print):
    """실전 운용용 코인 목록. 반환: (가격을 준비할 코인, 코인별 매매 허용 달, 달별 대상 목록)."""
    qv = clean(monthly_volume(log))
    months = pd.date_range("2018-01-01", pd.Timestamp.now().normalize(), freq="MS")
    pre = universe(qv, n + 5, months, set(qv.columns))  # 여유 있게 받아 두고 데이터 확인 후 n개로
    usable, data_end, closes = _ready(sorted({x for v in pre.values() for x in v}), interval, log)
    uni = universe(qv, n, months, set(usable), data_end, closes)
    syms = sorted({x for v in uni.values() for x in v})
    if "BTCUSDT" in syms:  # BTC 를 맨 앞에 (하락장 판단·비교용)
        syms.remove("BTCUSDT")
        syms.insert(0, "BTCUSDT")
    allowed = {s: {m for m, v in uni.items() if s in v} for s in syms}
    return syms, allowed, uni


# ---- 2) 가격 데이터 (폐지 코인은 보관소에서) ----

def load_any(sym: str, start: str = "2017-01-01", end=None, refresh=False, interval: str = "1d") -> pd.DataFrame:
    """_load_raw 와 같되, 이름을 이어받은 코인(SPLIT)은 옛 코인·새 코인 데이터를 섞지 않고 따로 돌려줌."""
    for s, t in SPLIT.items():
        if sym in (s, _old(s)):
            df = _load_raw(s, start, end, interval)
            return df[df.index < t] if sym == _old(s) else df[df.index >= t]
    return _load_raw(sym, start, end, interval)


def _load_raw(sym: str, start: str, end, interval: str) -> pd.DataFrame:
    """거래 중인 코인 = 바이낸스 API (data.load, 매번 최신 봉까지 이어 받음).
    상장 폐지·재상장 코인 = 공개 보관소에서 한 번 받아 data/universe/klines 에 저장."""
    if sym in active() and sym not in relisted():
        return data.load(sym, start=start, end=end, interval=interval)
    path = UDIR / "klines" / f"{sym}_{interval}.csv"
    if path.exists():
        df = pd.read_csv(path, index_col="date", parse_dates=True)
    else:
        df = vision_klines(sym, interval)
        if df.empty:
            raise ValueError(f"{sym} {interval} 보관소 데이터 없음")
        # 7일 넘게 거래가 끊긴 곳에서 자름 (폐지 후 같은 이름으로 재상장한 다른 코인 제외. 예: LUNA → 새 LUNA)
        gap = df.index.to_series().diff() > pd.Timedelta(days=7)
        if gap.any() and sym not in SPLIT:
            df = df.loc[:gap.idxmax() - pd.Timedelta(seconds=1)]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
    return df.loc[start:end] if end else df.loc[start:]


# ---- 3) 시험 ----

def run(interval: str = "4h", ns=(13, 20, 30), log=print) -> Path:
    ppy = data.PERIODS_PER_YEAR[interval]
    qv = clean(monthly_volume(log))
    months = pd.date_range("2018-01-01", pd.Timestamp.now().normalize(), freq="MS")
    pool = universe(qv, max(ns), months, set(qv.columns))
    members = sorted({s for v in pool.values() for s in v} | set(COINS))
    log(f"  한 번이라도 상위 {max(ns)}위에 든 코인 {len(members)}개 — 가격 데이터 준비")
    usable, data_end, closes = _ready(members, interval, log)
    act = active()
    delisted = [s for s in usable if s not in act]
    unis = {n: universe(qv, n, months, set(usable), data_end, closes) for n in ns}

    plans = {"① 지금 고정 13개 (기준)": None} | {f"② 매달 거래대금 상위 {n}개": n for n in ns}
    rets: dict[str, list] = {}
    trades: dict[str, list] = {}
    bear = None
    for k, hk in product(KS, HTF_KS):
        idx, coins = pf.prepare(usable, interval, k=k, htf_k=hk, log=lambda *_: None, loader=load_any)
        if bear is None:
            bear = regimes(idx, interval)["sma100"]
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
            mon = idx.to_period("M").to_timestamp()
            elig = {}
            for name, n in plans.items():
                for ci, cd in enumerate(coins):
                    if n is None:
                        elig[(name, ci)] = np.full(len(idx), cd.sym in COINS)
                    else:
                        allowed = {m for m, v in unis[n].items() if cd.sym in v}
                        elig[(name, ci)] = np.asarray(mon.isin(list(allowed)))
        base_sig = [cd.signal.copy() for cd in coins]
        for name in plans:
            sel = [ci for ci in range(len(coins)) if elig[(name, ci)].any()]
            sub = []
            for ci in sel:
                cd = coins[ci]
                cd.signal = base_sig[ci] & elig[(name, ci)]
                sub.append(cd)
            res = pf.run(idx, sub, risk=0.01, heat_cap=0.06, risk_scale=scale, exit_all=flip)
            rets.setdefault(name, []).append(res.equity.pct_change().fillna(0.0))
            if len(res.trades):
                trades.setdefault(name, []).append(res.trades[res.trades["reason"] != "end"].assign(setting=f"{k}/{hk}"))
        for ci, cd in enumerate(coins):
            cd.signal = base_sig[ci]
        log(f"  설정 {k}/{hk} 완료")

    blend = {n: (1 + pd.concat(r, axis=1).mean(axis=1)).cumprod() for n, r in rets.items()}
    T = {n: pd.concat(t, ignore_index=True) for n, t in trades.items()}
    return _report(blend, T, unis, usable, delisted, members, ppy)


def _p(v):
    return "-" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def _report(blend, T, unis, usable, delisted, members, ppy) -> Path:
    btc = btc_daily_full()["close"].loc["2018-01-01":]
    first = next(iter(blend.values()))
    L = ["# 생존 편향 점검 — 그때 기준으로 코인을 골랐다면", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M} / 기간 {first.index[0].date()} ~ {first.index[-1].date()} / 최근 구간 {RECENT}~",
         f"- 대상 선정: 매달 1일, 직전 {LOOKBACK}개월 USDT 거래대금 상위 N개 (달러 연동 코인·금·주식 토큰·레버리지 토큰 제외). "
         "신규 매수는 그 달 대상에서만, 이미 산 코인은 손절가까지 보유, 상장 폐지 코인은 마지막 가격에 매도",
         f"- 한 번이라도 후보에 든 코인 {len(members)}개 중 가격 데이터 사용 {len(usable)}개, 그중 지금은 상장 폐지 {len(delisted)}개",
         "- 진입·손절·12개 설정·거래당 위험 1%·하락장 스위치는 지금 운용안과 동일", "",
         "## 1. 성과 비교", "",
         "| 방식 | 연 수익률 | 최대 낙폭 | 수익÷낙폭 | 최근 연 수익률 | 최근 최대 낙폭 | 거래 수 | 승률 | 거래당 평균 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, eq in blend.items():
        m, mr = pf.metrics(eq, ppy), pf.metrics(eq.loc[RECENT:], ppy)
        t = T[name]
        L.append(f"| {name} | {_p(m['CAGR'])} | {_p(m['MDD'])} | {m['CAGR/MDD']:.2f} | {_p(mr['CAGR'])} | {_p(mr['MDD'])} | "
                 f"{len(t):,} | {(t['R'] > 0).mean() * 100:.0f}% | {t['R'].mean():+.3f}R |")

    yr = pd.DataFrame({n: pf.yearly_returns(e) for n, e in blend.items()})
    yr["BTC 보유"] = pf.yearly_returns(btc)
    L += ["", "## 2. 연도별 수익률", "", "| 연도 | " + " | ".join(yr.columns) + " |", "|---|" + "---|" * len(yr.columns)]
    for y, row in yr.iterrows():
        L.append(f"| {y} | " + " | ".join(_p(v) for v in row) + " |")

    L += ["", "## 3. 코인별 R 합계 (매달 상위 20개 방식, 12개 설정 합계)", ""]
    key = next((n for n in T if "20" in n), list(T)[-1])
    t = T[key]
    g = t.groupby("coin")["R"].agg(["count", "sum", "mean"]).sort_values("sum")
    L += ["| 코인 | 거래 수 | R 합계 | 거래당 평균 | 지금 상태 |", "|---|---|---|---|---|"]
    for c, r in pd.concat([g.head(8), g.tail(8)]).iterrows():
        L.append(f"| {c[:-4]} | {int(r['count'])} | {r['sum']:+.1f}R | {r['mean']:+.2f}R | "
                 f"{'상장 폐지' if c in delisted else ('지금 13개에 포함' if c in COINS else '거래 중')} |")
    dl = t[t["coin"].isin(delisted)]
    L += ["", f"- 상장 폐지 코인 거래: {len(dl)}건, R 합계 {dl['R'].sum():+.1f}R "
              f"(강제 매도로 끝난 거래 {int((dl['reason'] == 'delist').sum())}건)"]
    out13 = t[~t["coin"].isin(COINS)]
    L.append(f"- 지금 13개에 없는 코인 거래: {len(out13)}건, R 합계 {out13['R'].sum():+.1f}R / "
             f"13개 코인 거래: {len(t) - len(out13)}건, R 합계 {t[t['coin'].isin(COINS)]['R'].sum():+.1f}R")

    L += ["", "## 4. 시기별 매매 대상 (상위 13개)", ""]
    u13 = unis[min(unis)]
    for m in sorted(u13):
        if m.month in (1, 7):
            L.append(f"- {m:%Y-%m}: " + ", ".join(s[:-4] + ("†" if s in delisted else "") for s in u13[m]))
    L.append("- † = 지금은 상장 폐지")
    path = REPORT_DIR / f"universe_report_{datetime.now():%Y%m%d_%H%M}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
