"""벡터화 백테스트 엔진 + 성과 지표 + 파라미터 최적화."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import strategies

PERIODS_PER_YEAR = 365  # 크립토는 365일 거래


@dataclass
class Result:
    name: str
    params: dict
    returns: pd.Series          # 일별 전략 수익률 (비용 차감 후)
    equity: pd.Series           # 누적 자산 (시작 = 1.0)
    position: pd.Series         # 실제 보유 포지션 (신호를 1봉 지연 적용)
    trades: pd.DataFrame        # 개별 거래 내역
    metrics: dict = field(default_factory=dict)


def run(df: pd.DataFrame, position: pd.Series, fee: float = 0.001,
        slippage: float = 0.0005, name: str = "", params: dict | None = None) -> Result:
    """
    position: t일 종가에 결정된 목표 포지션. t+1일 수익률부터 반영한다.
    fee/slippage: 포지션 변화량(turnover) 1단위당 비율 비용. 바이낸스 현물 기본 수수료 0.1%.
    """
    close = df["close"]
    mkt_ret = close.pct_change().fillna(0.0)
    held = position.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    strat_ret = held * mkt_ret - turnover * (fee + slippage)
    equity = (1 + strat_ret).cumprod()
    trades = _extract_trades(held, strat_ret, close)
    res = Result(name, params or {}, strat_ret, equity, held, trades)
    res.metrics = compute_metrics(strat_ret, equity, held, trades)
    return res


def _extract_trades(held: pd.Series, strat_ret: pd.Series, close: pd.Series) -> pd.DataFrame:
    seg_id = (held != held.shift()).cumsum()
    rows = []
    for _, idx in held.groupby(seg_id).groups.items():
        side = held.loc[idx[0]]
        if side == 0:
            continue
        r = (1 + strat_ret.loc[idx]).prod() - 1
        rows.append({"entry": idx[0], "exit": idx[-1], "side": "long" if side > 0 else "short",
                     "days": len(idx), "return": r})
    return pd.DataFrame(rows, columns=["entry", "exit", "side", "days", "return"])


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    peak = equity.cummax()
    dd = equity / peak - 1
    # 최장 낙폭 기간(일)
    underwater = dd < 0
    longest = (underwater.groupby((~underwater).cumsum()).cumsum()).max()
    return float(dd.min()), int(longest)


def compute_metrics(ret: pd.Series, equity: pd.Series, held: pd.Series,
                    trades: pd.DataFrame) -> dict:
    n = len(ret)
    years = n / PERIODS_PER_YEAR
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else np.nan
    vol = ret.std() * np.sqrt(PERIODS_PER_YEAR)
    sharpe = ret.mean() / ret.std() * np.sqrt(PERIODS_PER_YEAR) if ret.std() > 0 else np.nan
    downside = ret[ret < 0].std()
    sortino = ret.mean() / downside * np.sqrt(PERIODS_PER_YEAR) if downside > 0 else np.nan
    mdd, mdd_days = max_drawdown(equity)
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    wins = trades["return"] > 0 if len(trades) else pd.Series(dtype=bool)
    gross_win = trades.loc[wins, "return"].sum() if len(trades) else 0
    gross_loss = -trades.loc[~wins, "return"].sum() if len(trades) else 0
    return {
        "총수익률": total,
        "CAGR": cagr,
        "연변동성": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MDD": mdd,
        "최장낙폭기간(일)": mdd_days,
        "Calmar": calmar,
        "노출비중": float((held != 0).mean()),
        "거래횟수": len(trades),
        "승률": float(wins.mean()) if len(trades) else np.nan,
        "평균거래수익": float(trades["return"].mean()) if len(trades) else np.nan,
        "Profit Factor": gross_win / gross_loss if gross_loss > 0 else np.nan,
    }


def run_strategy(df: pd.DataFrame, name: str, params: dict | None = None,
                 fee: float = 0.001, slippage: float = 0.0005) -> Result:
    fn, defaults, _ = strategies.get(name)
    p = {**defaults, **(params or {})}
    pos = fn(df, **p)
    return run(df, pos, fee, slippage, name, p)


def optimize(df: pd.DataFrame, name: str, train_ratio: float = 0.7, metric: str = "Sharpe",
             top: int = 5, fee: float = 0.001, slippage: float = 0.0005) -> pd.DataFrame:
    """
    그리드 서치를 학습 구간(앞쪽 train_ratio)에서만 수행하고,
    상위 파라미터를 검증 구간(뒤쪽)에서 다시 평가해 과최적화 여부를 확인한다.
    지표 워밍업을 위해 검증 구간 계산 시 전체 데이터로 신호를 만든 뒤 잘라낸다.
    """
    fn, defaults, grid = strategies.get(name)
    if not grid:
        raise ValueError(f"{name} 전략은 최적화할 파라미터가 없습니다.")
    split = df.index[int(len(df) * train_ratio)]
    train = df.loc[:split]
    keys = list(grid)
    rows = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = {**defaults, **dict(zip(keys, combo))}
        if "fast" in p and "slow" in p and p["fast"] >= p["slow"]:
            continue
        if "lower" in p and "upper" in p and p["lower"] >= p["upper"]:
            continue
        r = run(train, fn(train, **p), fee, slippage, name, p)
        rows.append({**{k: p[k] for k in keys}, **{f"train_{metric}": r.metrics[metric],
                                                     "train_CAGR": r.metrics["CAGR"],
                                                     "train_MDD": r.metrics["MDD"]}})
    table = pd.DataFrame(rows).sort_values(f"train_{metric}", ascending=False).head(top)

    test_cols = {f"test_{metric}": [], "test_CAGR": [], "test_MDD": []}
    for _, row in table.iterrows():
        p = {**defaults, **{k: _cast(row[k], grid[k]) for k in keys}}
        full_pos = fn(df, **p)
        test_df = df.loc[split:].iloc[1:]
        r = run(test_df, full_pos.loc[test_df.index], fee, slippage, name, p)
        test_cols[f"test_{metric}"].append(r.metrics[metric])
        test_cols["test_CAGR"].append(r.metrics["CAGR"])
        test_cols["test_MDD"].append(r.metrics["MDD"])
    for c, v in test_cols.items():
        table[c] = v
    table.attrs["split"] = split
    return table.reset_index(drop=True)


def _cast(value, choices):
    return type(choices[0])(value)
