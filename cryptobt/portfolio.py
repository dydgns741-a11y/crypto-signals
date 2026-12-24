"""여러 코인을 하나의 계좌로 동시에 운용하는 포트폴리오 시뮬레이션.

전략: ③ 추세 꺾임 따라가기 + 큰 시간봉 추세 필터 (코인마다 독립적으로 신호 발생)
계좌 규칙:
  - 거래당 위험: 손절에 걸리면 '현재 자산'의 risk(예 1%)를 잃도록 수량 계산
  - 총 위험 한도(heat): 열려 있는 모든 포지션이 동시에 손절될 때 잃는 금액 합계가
    자산의 heat(예 6%)를 넘으면 새 진입을 줄이거나 건너뜀 → 폭락장에서 한꺼번에 당하는 손실 제한
  - 레버리지 없음: 보유 포지션 매수 금액 합계 ≤ 자산 × max_gross(기본 1.0)
  - 같은 시각에 여러 코인 신호가 나면 코인 목록 순서대로 처리
체결 규칙은 단일 코인 엔진과 같음 (다음 봉 시가 진입, 손절은 봉 안에서, 갭이면 시가).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data, structure as stc
from . import setups as su


@dataclass
class CoinData:
    sym: str
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    has: np.ndarray          # 전체 시간축에서 이 코인 데이터가 있는 봉인지
    signal: np.ndarray       # 이 봉 종가에 매수 신호가 확인됨 (다음 봉 시가 진입)
    init_stop: np.ndarray    # 신호 시 손절가
    trail: np.ndarray        # 추적 손절 후보 (이 봉 종가에 알게 된 값)
    # 마지막 마감 봉 기준 상태 (대기 현황표용)
    last_state: int = 0          # +1 상승 추세 / -1 하락 / 0 미정
    last_trigger: float = np.nan  # 넘으면 상승 전환되는 가격 (최근 스윙 고점)
    last_htf: int = 0            # 큰 시간봉(일봉) 추세 +1 상승
    level: np.ndarray | None = None  # 신호 봉에서 뚫은 직전 꼭지 가격 (되돌림 지정가용)


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """가격을 위아래로 뒤집은 차트 (고가↔저가). 상승 신호 로직을 그대로 쓰면 하락(숏) 신호가 된다."""
    out = df.copy()
    out["open"], out["close"] = -df["open"], -df["close"]
    out["high"], out["low"] = -df["low"], -df["high"]
    return out


def prepare(symbols: list[str], interval: str = "4h", start: str = "2018-01-01", k: int = 5,
            htf_k: int = 3, use_htf: bool = True, log=print,
            short: bool = False, loader=None) -> tuple[pd.DatetimeIndex, list[CoinData]]:
    """short=True: 뒤집은 차트에서 신호를 찾아 숏 신호로 쓴다.
    반환되는 가격(o,h,l,c)은 실제 가격, 손절가·추적 손절도 실제 가격(손절은 진입가 위).
    loader: 데이터 불러오는 함수 (기본 data.load). 상장 폐지 코인 시험에서 다른 함수를 넘김."""
    htf_itv = {"4h": "1d", "1d": "1w", "1h": "4h"}[interval]
    load = loader or data.load
    frames = {}
    for s in symbols:
        frames[s] = load(s, start=start, interval=interval)
    idx = pd.DatetimeIndex(sorted(set().union(*[f.index for f in frames.values()])))
    coins = []
    for s, real in frames.items():
        hdf = load(s, start=start, interval=htf_itv)
        df = mirror(real) if short else real
        if short:
            hdf = mirror(hdf)
        htf = stc.htf_trend_on_base(df, hdf, data.INTERVALS[interval], data.INTERVALS[htf_itv], k=htf_k)
        ctx = su.build_context(df, k=k, htf=htf, with_fvg=False)
        ss, trail = su.breakout_setups(ctx)
        if use_htf:
            ss = su.apply_filters(ctx, ss, ["htf"])
        sig = np.zeros(len(df), dtype=bool)
        stop = np.full(len(df), np.nan)
        level = np.full(len(df), np.nan)
        sh_arr = ctx.lv["sh"].to_numpy()
        for st in ss:
            sig[st.t] = True
            stop[st.t] = st.stop
            level[st.t] = sh_arr[st.t]  # 이번에 뚫은 직전 꼭지 가격
        if short:
            stop, trail, level = -stop, -trail, -level
        r = real.reindex(idx)
        pos_map = pd.Series(np.arange(len(df)), index=df.index).reindex(idx)
        has = pos_map.notna().to_numpy()

        def expand(a, fill):
            out = np.full(len(idx), fill, dtype=float if fill is np.nan else a.dtype)
            out[has] = a
            return out

        coins.append(CoinData(
            sym=s, o=r["open"].to_numpy(), h=r["high"].to_numpy(), l=r["low"].to_numpy(),
            c=r["close"].ffill().to_numpy(), has=has,
            signal=expand(sig, False).astype(bool), init_stop=expand(stop, np.nan),
            trail=expand(trail, np.nan), level=expand(level, np.nan),
            last_state=int(ctx.state[-1]),
            last_trigger=float(-ctx.lv["sh"].iloc[-1] if short else ctx.lv["sh"].iloc[-1]),
            last_htf=int(htf[-1]),
        ))
    log(f"  시간축: {idx[0]} ~ {idx[-1]} ({len(idx):,}봉), 코인 {len(coins)}개")
    return idx, coins


@dataclass
class PortResult:
    equity: pd.Series
    trades: pd.DataFrame
    n_open: pd.Series
    gross: pd.Series      # 보유 매수금액 / 자산
    heat: pd.Series       # 열린 위험 합계 / 자산
    open_positions: list | None = None  # 마지막 봉 종가 기준 보유 중 포지션 (신호 점검용)


def run(idx: pd.DatetimeIndex, coins: list[CoinData], risk: float = 0.01, heat_cap: float | None = 0.06,
        max_gross: float = 1.0, fee: float = 0.001, slippage: float = 0.0005,
        risk_scale: np.ndarray | None = None, exit_all: np.ndarray | None = None,
        settle_end: bool = True, priority: np.ndarray | None = None) -> PortResult:
    """settle_end=False: 마지막 봉 자산을 '수수료 떼고 전부 판 값' 대신 평가액(현재가×수량)으로 둔다 (실전 기록용).
    risk_scale[b]: b봉 종가 시점의 위험 배수 (0이면 다음 봉 신규 진입 금지).
    exit_all[b]: True면 다음 봉 시가에 보유 포지션 전부 청산 (하락장 스위치용).
    priority[ci, b]: 같은 봉에 신호가 겹칠 때 값이 큰 코인부터 처리 (없으면 코인 목록 순서)."""
    n = len(idx)
    cash_eq = 1.0                      # 실현 손익 반영 자산
    pos: dict[int, dict] = {}          # 코인 번호 → 포지션
    eq_curve = np.empty(n)
    n_open = np.zeros(n)
    gross_a = np.zeros(n)
    heat_a = np.zeros(n)
    trades = []
    last_c = np.full(len(coins), np.nan)
    prev_eq = 1.0
    # 상장 폐지: 데이터가 전체 끝보다 7일 넘게 일찍 끝난 코인은 마지막 봉 종가에 강제 매도
    delist_bar = {}
    for ci, cd in enumerate(coins):
        hb = np.flatnonzero(cd.has)
        if len(hb) and idx[-1] - idx[hb[-1]] > pd.Timedelta(days=7):
            delist_bar[ci] = int(hb[-1])

    def close(ci, price, b, reason):
        nonlocal cash_eq
        p = pos.pop(ci)
        pnl = p["qty"] * (price - p["entry"]) - p["qty"] * (p["entry"] + price) * fee
        cash_eq += pnl
        trades.append({"coin": coins[ci].sym, "entry_time": idx[p["bar"]], "exit_time": idx[b],
                       "entry": p["entry"], "exit": price, "pnl": pnl,
                       "R": pnl / p["risk_amt"] if p["risk_amt"] > 0 else np.nan, "reason": reason})

    for b in range(n):
        # 0) 하락장 스위치: 직전 봉 종가에 청산 신호 → 이번 봉 시가에 전부 청산
        if b > 0 and exit_all is not None and exit_all[b - 1]:
            for ci in list(pos):
                if coins[ci].has[b]:
                    close(ci, coins[ci].o[b] * (1 - slippage), b, "regime")
        # 1) 신호 → 이번 봉 시가 진입 (자산 평가는 직전 봉 종가 기준)
        scale = 1.0 if (b == 0 or risk_scale is None) else float(risk_scale[b - 1])
        if b > 0 and scale > 0:
            order = range(len(coins))
            if priority is not None:
                order = sorted(order, key=lambda j: -priority[j, b - 1])
            for ci in order:
                cd = coins[ci]
                if ci in pos or not cd.has[b] or not cd.signal[b - 1]:
                    continue
                stop = cd.init_stop[b - 1]
                price = cd.o[b] * (1 + slippage)
                if np.isnan(stop) or price <= stop:
                    continue
                per_unit = price - stop
                risk_amt = prev_eq * risk * scale
                if heat_cap is not None:
                    open_risk = sum(max(0.0, p["qty"] * (p["entry"] - p["stop"])) for p in pos.values())
                    room = prev_eq * heat_cap - open_risk
                    risk_amt = min(risk_amt, room)
                    if risk_amt <= prev_eq * risk * scale * 0.25:  # 남은 여유가 너무 작으면 건너뜀
                        continue
                used = sum(p["qty"] * last_c[j] for j, p in pos.items())
                cash_room = prev_eq * max_gross - used
                qty = min(risk_amt / per_unit, max(cash_room, 0.0) / price)
                if qty * price < prev_eq * 0.01:  # 너무 작은 주문은 건너뜀
                    continue
                pos[ci] = {"entry": price, "qty": qty, "stop": stop, "bar": b,
                           "risk_amt": qty * per_unit}
                # 진입 봉 안에서 손절 확인
                if cd.l[b] <= stop:
                    close(ci, stop * (1 - slippage), b, "stop")

        # 2) 보유 포지션 손절 확인 (진입 다음 봉부터)
        for ci in list(pos):
            p, cd = pos[ci], coins[ci]
            if not cd.has[b] or p["bar"] == b:
                continue
            if cd.o[b] <= p["stop"]:
                close(ci, cd.o[b] * (1 - slippage), b, "stop")
            elif cd.l[b] <= p["stop"]:
                close(ci, p["stop"] * (1 - slippage), b, "stop")
        for ci in list(pos):
            if delist_bar.get(ci) == b:
                close(ci, coins[ci].c[b] * (1 - slippage), b, "delist")

        # 3) 추적 손절 갱신, 평가
        for ci, cd in enumerate(coins):
            if cd.has[b]:
                last_c[ci] = cd.c[b]
            if ci in pos and cd.has[b] and not np.isnan(cd.trail[b]):
                pos[ci]["stop"] = max(pos[ci]["stop"], cd.trail[b])
        unreal = sum(p["qty"] * (last_c[ci] - p["entry"]) for ci, p in pos.items())
        eq = cash_eq + unreal
        eq_curve[b] = eq
        n_open[b] = len(pos)
        gross_a[b] = sum(p["qty"] * last_c[ci] for ci, p in pos.items()) / eq if eq > 0 else 0
        heat_a[b] = sum(max(0.0, p["qty"] * (last_c[ci] - p["stop"])) for ci, p in pos.items()) / eq if eq > 0 else 0
        prev_eq = eq

    final_eq = eq_curve[-1] if n else 1.0
    snapshot = [{"coin": coins[ci].sym, "entry_time": idx[p["bar"]], "entry": p["entry"], "stop": p["stop"],
                 "last": last_c[ci], "weight": p["qty"] * last_c[ci] / final_eq,
                 "risk_to_stop": max(0.0, p["qty"] * (last_c[ci] - p["stop"])) / final_eq}
                for ci, p in pos.items()]
    for ci in list(pos):
        close(ci, last_c[ci], n - 1, "end")
    if settle_end:
        eq_curve[-1] = cash_eq
    s = lambda a: pd.Series(a, index=idx)  # noqa: E731
    return PortResult(s(eq_curve), pd.DataFrame(trades), s(n_open), s(gross_a), s(heat_a), snapshot)


def equal_weight_hold(idx: pd.DatetimeIndex, coins: list[CoinData]) -> pd.Series:
    """비교 기준: 상장된 코인들을 같은 비중으로 들고 매 봉 재조정한 바구니."""
    rets = []
    for cd in coins:
        c = pd.Series(np.where(cd.has, cd.c, np.nan), index=idx)
        rets.append(c.pct_change(fill_method=None))
    r = pd.concat(rets, axis=1).mean(axis=1, skipna=True).fillna(0.0)
    return (1 + r).cumprod()


def metrics(eq: pd.Series, ppy: int, trades: pd.DataFrame | None = None) -> dict:
    ret = eq.pct_change().fillna(0.0)
    years = len(eq) / ppy
    final = eq.iloc[-1] / eq.iloc[0]
    dd = eq / eq.cummax() - 1
    m = {"총수익률": final - 1,
         "CAGR": final ** (1 / years) - 1 if final > 0 else np.nan,
         "MDD": float(dd.min()),
         "Sharpe": ret.mean() / ret.std() * np.sqrt(ppy) if ret.std() > 0 else np.nan}
    m["CAGR/MDD"] = m["CAGR"] / abs(m["MDD"]) if m["MDD"] < 0 else np.nan
    if trades is not None and len(trades):
        m.update({"거래수": len(trades), "승률": float((trades["R"] > 0).mean()),
                  "평균R": float(trades["R"].mean())})
    return m


def yearly_returns(eq: pd.Series) -> pd.Series:
    y = eq.groupby(eq.index.year).last()
    first = eq.iloc[0]
    return y / y.shift(1).fillna(first) - 1
