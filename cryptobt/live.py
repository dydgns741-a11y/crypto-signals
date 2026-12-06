"""실전 흐름 검증 (가상 계좌 기록장).

대시보드가 4시간마다 '그 순간 알려준 내용'을 그대로 기록장(live_journal.jsonl)에 남기고,
나중에 최신 데이터로 처음부터 다시 계산한 결과와 비교한다.

  1) 재계산 일치: 그때 '보유'라고 알려준 코인·설정과 자산 값이, 지금 다시 계산해도 똑같은가?
     다르면 → 신호가 나중에 바뀌는(미래 정보를 몰래 쓰는) 문제가 있다는 뜻. 백테스트를 믿을 수 없게 됨.
  2) 예상 범위: 운영 시작 이후 수익률이 백테스트에서 같은 기간 길이로 나왔던 범위(하위 10% ~ 상위 10%) 안인가?
  3) 실전 거래: 운영 시작 이후 거래의 승률·평균 R 이 백테스트와 비슷한가? (30건 이상 쌓여야 의미 있음)

기록장은 실행 사이에 Actions 캐시로 이어지고, 캐시가 사라져도 공개 페이지에 올린 사본을 다시 받아 합친다.
같은 봉 기록이 여러 개면 '가장 먼저 남긴 기록'을 정본으로 쓴다 (나중 기록으로 덮어쓰지 않음).
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

JOURNAL = Path(__file__).resolve().parent.parent / "reports" / "live_journal.jsonl"
PAGES_COPY = os.environ.get("LIVE_JOURNAL_URL",
                            "https://dydgns741-a11y.github.io/crypto-signals/live_journal.jsonl")
EQ_TOL = 1e-4  # 자산 값 허용 오차 (0.01%) — 계산 환경 차이 정도만 허용


def _key(setting: str, coin: str) -> str:
    return f"{setting}|{coin}"


def _parse(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def load(fetch: bool = True) -> list[dict]:
    recs = _parse(JOURNAL.read_text(encoding="utf-8")) if JOURNAL.exists() else []
    if fetch and PAGES_COPY:
        try:
            with urllib.request.urlopen(PAGES_COPY, timeout=15) as r:
                recs += _parse(r.read().decode("utf-8"))
        except Exception:
            pass
    best: dict[str, dict] = {}
    for r in recs:
        if "bar" not in r:
            continue
        key = (r.get("plan", ""), r["bar"])
        cur = best.get(key)
        if cur is None or r.get("recorded", "") < cur.get("recorded", ""):
            best[key] = r
    return sorted(best.values(), key=lambda r: (r["bar"], r.get("plan", "")))


def record(s) -> dict:
    """지금 대시보드가 알려주는 내용을 한 줄로."""
    H = s.holds
    holds = sorted(_key(r["setting"], r["coin"]) for _, r in H.iterrows()) if not H.empty else []
    stops = {_key(r["setting"], r["coin"]): float(r["stop"]) for _, r in H.iterrows()} if not H.empty else {}
    E = s.entries
    ent = sorted(_key(r["setting"], r["coin"]) for _, r in E[~E["blocked"]].iterrows()) if not E.empty else []
    t = s.equity.index[-1]
    return {"bar": t.strftime("%Y-%m-%dT%H:%M"), "recorded": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%S"),
            "bear": bool(s.bear), "flip": bool(s.flip), "equity": float(s.equity.iloc[-1]),
            "btc": float(s.btc_hold.iloc[-1]), "holds": holds, "stops": stops, "entries": ent,
            "version": os.environ.get("GITHUB_SHA", "local")[:7], "plan": _plan_id()}


def _plan_id() -> str:
    from .signals import PLAN_ID
    return PLAN_ID


def current(recs: list[dict]) -> list[dict]:
    """지금 운용안으로 남긴 기록만 (운용안을 바꾸기 전 기록은 비교 대상이 아님)."""
    pid = _plan_id()
    return [r for r in recs if r.get("plan") == pid]


def update(s, site_dir: Path | None = None) -> list[dict]:
    recs = load()
    rec = record(s)
    if (rec["plan"], rec["bar"]) not in {(r.get("plan", ""), r["bar"]) for r in recs}:
        recs.append(rec)
    recs.sort(key=lambda r: (r["bar"], r.get("plan", "")))
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
    JOURNAL.parent.mkdir(exist_ok=True)
    JOURNAL.write_text(text, encoding="utf-8")
    if site_dir is not None:
        Path(site_dir).mkdir(parents=True, exist_ok=True)
        (Path(site_dir) / "live_journal.jsonl").write_text(text, encoding="utf-8")
    return recs


def held_at(hist: pd.DataFrame, t: pd.Timestamp) -> set[str]:
    """다시 계산한 거래 목록에서 t 봉 마감 시점에 들고 있던 (설정|코인)."""
    if hist is None or hist.empty:
        return set()
    open_ = (hist["entry_time"] <= t) & ((hist["reason"] == "end") | (hist["exit_time"] > t))
    return {_key(r["setting"], r["coin"]) for _, r in hist[open_].iterrows()}


def verify(s, recs: list[dict]) -> dict:
    recs = current(recs)
    rows, bad = [], []
    for r in recs:
        t = pd.Timestamp(r["bar"])
        if t not in s.equity.index:
            bad.append({"bar": t, "kind": "봉 없음", "detail": "다시 계산한 데이터에 이 봉이 없음"})
            continue
        eq_now = float(s.equity.loc[t])
        diff = eq_now / r["equity"] - 1
        then, now = set(r["holds"]), held_at(s.hist, t)
        ok = abs(diff) <= EQ_TOL and then == now
        rows.append({"bar": t, "ok": ok, "diff": diff})
        if abs(diff) > EQ_TOL:
            bad.append({"bar": t, "kind": "자산 값 다름", "detail": f"기록 {r['equity']:.6f} → 재계산 {eq_now:.6f} ({diff * 100:+.3f}%)"})
        if then != now:
            gone, new = sorted(then - now), sorted(now - then)
            bad.append({"bar": t, "kind": "보유 목록 다름",
                        "detail": "기록에만: " + (", ".join(gone) or "-") + " / 재계산에만: " + (", ".join(new) or "-")})
    step = data.INTERVALS["4h"]
    gaps = 0
    if len(recs) >= 2:
        span = (pd.Timestamp(recs[-1]["bar"]) - pd.Timestamp(recs[0]["bar"])) / step + 1
        gaps = int(round(span)) - len(recs)
    return {"n": len(rows), "ok": sum(r["ok"] for r in rows), "bad": bad, "gaps": max(gaps, 0)}


def expected_band(s, start: pd.Timestamp, q=(0.1, 0.5, 0.9)) -> dict | None:
    """운영 시작 이후와 같은 길이의 기간을 백테스트에서 전부 뽑아, 수익률 분포의 하위10%·중앙·상위10%.
    같은 조건(시작 시점이 하락장인지)인 구간만 따로도 계산."""
    eq = s.equity
    live = eq.loc[start:]
    h = len(live) - 1
    past = eq.loc[:start]
    if h < 1 or len(past) <= h + 50:
        return None
    fwd = (past.shift(-h) / past - 1).dropna()
    actual = float(live.iloc[-1] / live.iloc[0] - 1)
    out = {"bars": h, "days": h * data.INTERVALS["4h"] / pd.Timedelta(days=1), "actual": actual,
           "all": [float(fwd.quantile(x)) for x in q]}
    bear = s.bear_series.reindex(fwd.index)
    cond = fwd[bear == bool(s.bear_series.loc[:start].iloc[-1])]
    if len(cond) > 50:
        out["cond"] = [float(cond.quantile(x)) for x in q]
        out["cond_flat"] = float((cond.abs() < 1e-9).mean())
    return out


def replay(cutoffs: list[pd.Timestamp] | None = None, n: int = 8, seed: int = 7, log=print) -> Path:
    """과거 시점 재현 시험 — 실전 기록이 쌓이길 기다리지 않고 지금 바로 '미래 정보 사용' 여부를 확인.

    과거의 어느 4시간봉 t 를 골라, 그 봉이 마감된 순간까지의 데이터만 남기고(이후 데이터는 잘라냄)
    운용안을 처음부터 계산 → 그때 알려줬을 보유 목록·자산 값을 기록. 그 다음 전체 데이터로 계산한 결과의
    t 시점 값과 비교한다. 같으면 '그 순간에 알 수 있는 정보만으로 신호를 냈다'는 뜻."""
    from datetime import datetime
    from . import signals
    full = signals.compute(log=lambda *_: None)
    idx = full.equity.index
    if cutoffs is None:
        rng = np.random.default_rng(seed)
        pool = np.arange(len(idx) // 10, len(idx) - 1)
        held = np.array([len(held_at(full.hist, idx[i])) for i in pool])
        # 보유가 있는 시점 위주로 (보유 없음만 비교하면 시험이 약함) + 가장 최근 봉 하나
        pick = rng.choice(pool[held > 0], size=min(n - 1, int((held > 0).sum())), replace=False)
        cutoffs = sorted(idx[i] for i in pick) + [idx[-2]]
    from . import universe as uv
    orig, orig_any = data.load, uv.load_any
    step4 = data.INTERVALS["4h"]
    rows = []

    def cutter(fn, _t):
        def f(symbol, start="2017-01-01", end=None, refresh=False, interval="1d"):
            df = fn(symbol, start=start, end=end, refresh=refresh, interval=interval)
            return df[df.index + data.INTERVALS[interval] <= _t]
        return f
    try:
        for t in cutoffs:
            data.load, uv.load_any = cutter(orig, t + step4), cutter(orig_any, t + step4)
            past = signals.compute(log=lambda *_: None)
            data.load, uv.load_any = orig, orig_any
            rec = record(past)
            v = verify(full, [rec])
            rows.append({"t": t, "rec": rec, "ok": v["ok"] == v["n"] == 1, "bad": v["bad"]})
            log(f"  {t + pd.Timedelta(hours=9):%Y-%m-%d %H:%M} KST: 보유 {len(rec['holds'])}건 → "
                f"{'일치' if rows[-1]['ok'] else '불일치'}")
    finally:
        data.load, uv.load_any = orig, orig_any

    L = ["# 과거 시점 재현 시험 (미래 정보 사용 여부 확인)", "",
         f"- 생성: {datetime.now():%Y-%m-%d %H:%M}",
         "- 방법: 과거 4시간봉 하나를 골라 그 봉 마감 순간까지의 데이터만으로 운용안을 계산 → "
         "전체 데이터로 계산한 같은 시점 값과 비교 (보유 목록 + 자산 값)", "",
         f"## 결과: {sum(r['ok'] for r in rows)}/{len(rows)} 일치", "",
         "| 시점 (한국시간) | 하락장 | 보유 (설정×코인) | 자산 (2018=1) | 결과 |", "|---|---|---|---|---|"]
    for r in rows:
        rec = r["rec"]
        L.append(f"| {r['t'] + pd.Timedelta(hours=9):%Y-%m-%d %H:%M} | {'예' if rec['bear'] else '아니오'} | "
                 f"{len(rec['holds'])} | {rec['equity']:.4f} | {'일치' if r['ok'] else '불일치'} |")
    for r in rows:
        for b in r["bad"]:
            L.append(f"- {r['t']:%Y-%m-%d %H:%M} {b['kind']}: {b['detail']}")
    path = JOURNAL.parent / f"replay_report_{datetime.now():%Y%m%d_%H%M}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def trade_compare(s, start: pd.Timestamp) -> dict:
    h = s.hist
    if h is None or h.empty:
        return {}
    closed = h[h["reason"] != "end"]
    bt, lv = closed[closed["entry_time"] < start], closed[closed["entry_time"] >= start]

    def st(t):
        if t.empty:
            return {"n": 0, "win": np.nan, "avgR": np.nan}
        return {"n": len(t), "win": float((t["R"] > 0).mean()), "avgR": float(t["R"].mean())}
    return {"bt": st(bt), "live": st(lv), "open": int((h["reason"] == "end").sum())}
