"""신호 점검 도구 (알림용, 주문 기능 없음).

최종 운용안을 최신 데이터까지 그대로 돌려서 '지금 이 순간' 해야 할 일을 정리한다.
  - 운용안: ③ 추세 꺾임 따라가기 + 큰 시간봉 추세 필터, 4시간봉, 한 계좌
            매매 대상 = 매달 1일 기준 직전 3개월 거래대금 상위 13개 코인 (빠진 코인도 산 건 손절가까지 보유)
            (달러 연동·금·주식 토큰은 코인이 아니므로 제외 — universe.clean)
            신호 봉 거래량이 직전 20봉 평균의 1.5배 이상일 때만 매수 (거래량 없는 가짜 돌파 거르기)
            12개 설정에 자금을 똑같이 나눠 운용 (설정 하나 = 계좌의 1/12)
            BTC가 100일선 아래면 신규 진입 중지 + 하락장으로 바뀌는 순간 보유분 전부 매도
  - 출력: 보유해야 할 코인과 비중, 손절가(설정마다 다름 → 묶음별), 다음 봉 시가에 할 일
마지막 4시간봉은 '마감된 봉'만 사용한다 (진행 중인 봉은 data.load 에서 버림).
시각은 모두 한국시간(KST)으로 표시한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import portfolio as pf
from .defense import btc_daily_full, regimes
from .portfolio_study import COINS
from .select_study import volume_ok
from .walkforward import HTF_KS, KS

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
RISK, HEAT = 0.01, 0.06
KST = pd.Timedelta(hours=9)


def fmt_price(v: float) -> str:
    if v >= 100:
        return f"{v:,.2f}"
    if v >= 1:
        return f"{v:,.4f}"
    if v <= 0 or v != v:
        return f"{v}"
    digits = max(6, int(-np.floor(np.log10(v))) + 3)  # 유효숫자 4자리 정도 (PEPE 같은 아주 싼 코인)
    return f"{v:.{digits}f}"


def short(sym: str) -> str:
    return sym.replace("USDT", "")


@dataclass
class State:
    now_kst: pd.Timestamp
    bar_open_kst: pd.Timestamp
    bar_close_kst: pd.Timestamp
    bear: bool
    flip: bool
    btc_close: pd.Series        # BTC 일봉 종가
    btc_sma100: pd.Series
    holds: pd.DataFrame         # 설정별 보유 포지션
    entries: pd.DataFrame       # 설정별 다음 봉 진입 예정
    equity: pd.Series           # 최종 운용안 자산 곡선 (2018~, 시작=1)
    btc_hold: pd.Series         # 비교: BTC 단순 보유 (같은 시간축, 시작=1)
    equity_nodef: pd.Series | None = None  # 비교: 하락장 스위치 없이 12개 설정
    watch: pd.DataFrame | None = None      # 설정×코인별 추세 상태 (대기 현황표)
    trades: pd.DataFrame | None = None     # 운용안 백테스트 거래 목록 (설정별)
    hist: pd.DataFrame | None = None       # 보유 중(end) 포함 전체 거래 — 실전 검증용
    bear_series: pd.Series | None = None   # 봉별 하락장 여부
    universe_now: list | None = None       # 이번 달 매매 대상 코인


LIVE_START = "2026-12-06"  # 대시보드 운영 시작일 → 이후 구간이 '가상 계좌(실전 검증)'
N_COINS = 13               # 매달 직전 3개월 거래대금 상위 몇 개를 매매 대상으로 할지
VOL_RULE = (20, 1.5)       # 신호 봉 거래량 >= 직전 20봉 평균 x 1.5 일 때만 매수 (python main.py select)
PLAN_ID = "top13-coins-vol1.5"  # 운용안이 바뀌면 이름을 바꿈 → 실전 기록장에서 예전 운용안 기록은 비교 제외


def compute(interval: str = "4h", log=print) -> State:
    from . import universe as uv
    settings = list(product(KS, HTF_KS))
    share = 1 / len(settings)
    holds, entries, rets, rets_nd, watch, trades, hist = [], [], [], [], [], [], []
    bear_now = flip_now = None
    syms, allowed, uni = uv.plan(N_COINS, interval, log=log)
    # 실행 도중 새 4시간봉이 마감돼도 12개 설정이 모두 같은 데이터를 쓰도록 시작 시각 기준으로 고정
    t_cut = pd.Timestamp.now(tz="UTC").tz_localize(None)

    def frozen(sym, start="2017-01-01", end=None, refresh=False, interval="1d"):
        df = uv.load_any(sym, start=start, end=end, refresh=refresh, interval=interval)
        return df[df.index + data.INTERVALS[interval] <= t_cut]
    for k, hk in settings:
        idx, coins = pf.prepare(syms, interval, k=k, htf_k=hk, log=lambda *_: None, loader=frozen)
        if bear_now is None:
            bear = regimes(idx, interval)["sma100"]
            bear_now, flip_now = bool(bear[-1]), bool(bear[-1] and not bear[-2])
            scale = np.where(bear, 0.0, 1.0)
            flip = bear & ~np.r_[False, bear[:-1]]
            btc_c = pd.Series(next(cd for cd in coins if cd.sym == "BTCUSDT").c, index=idx)
            mon = idx.to_period("M").to_timestamp()
            masks = {s: np.asarray(mon.isin(list(allowed[s]))) for s in syms}
            now_list = uni.get(mon[-1], [])
            vok = {cd.sym: volume_ok(np.nan_to_num(frozen(cd.sym, start="2018-01-01", interval=interval)["volume"]
                                                   .reindex(idx).to_numpy()), cd.has, *VOL_RULE) for cd in coins}
        for cd in coins:  # 그 달 매매 대상이고 신호 봉 거래량이 충분할 때만 신규 매수 신호 인정
            cd.signal = cd.signal & masks[cd.sym] & vok[cd.sym]
        res = pf.run(idx, coins, risk=RISK, heat_cap=HEAT, risk_scale=scale, exit_all=flip, settle_end=False)
        rets.append(res.equity.pct_change().fillna(0.0))
        nd = pf.run(idx, coins, risk=RISK, heat_cap=HEAT)
        rets_nd.append(nd.equity.pct_change().fillna(0.0))
        if len(res.trades):
            hist.append(res.trades.assign(setting=f"{k}/{hk}"))
            trades.append(res.trades[res.trades["reason"] != "end"].assign(setting=f"{k}/{hk}"))
        held = set()
        for p in res.open_positions:
            held.add(p["coin"])
            holds.append({**p, "setting": f"{k}/{hk}", "acct_weight": p["weight"] * share,
                          "acct_risk": p["risk_to_stop"] * share})
        for cd in coins:
            if cd.sym not in now_list and cd.sym not in held:
                continue
            watch.append({"coin": cd.sym, "setting": f"{k}/{hk}", "state": cd.last_state,
                          "trigger": cd.last_trigger, "htf": cd.last_htf, "last": cd.c[-1],
                          "held": cd.sym in held})
        if not flip_now:  # 하락장 전환 순간이면 전부 매도, 신규 없음
            for cd in coins:  # 마지막 봉 종가에 새 신호 → 다음 봉 시가 진입 예정
                if cd.sym in held or not cd.has[-1] or not cd.signal[-1]:
                    continue
                stop, last = cd.init_stop[-1], cd.c[-1]
                if np.isnan(stop) or last <= stop:
                    continue
                entries.append({"coin": cd.sym, "setting": f"{k}/{hk}", "stop": stop, "last": last,
                                "blocked": bear_now,
                                "acct_weight": min(RISK * last / (last - stop), 1.0) * share})
        log(f"  설정 {k}/{hk} 확인 완료")

    btc = btc_daily_full()["close"]
    step = data.INTERVALS[interval]
    return State(
        now_kst=pd.Timestamp.now(tz="UTC").tz_localize(None) + KST,
        bar_open_kst=idx[-1] + KST, bar_close_kst=idx[-1] + step + KST,
        bear=bear_now, flip=flip_now, btc_close=btc, btc_sma100=btc.rolling(100).mean(),
        holds=pd.DataFrame(holds), entries=pd.DataFrame(entries),
        equity=(1 + pd.concat(rets, axis=1).mean(axis=1)).cumprod(), btc_hold=btc_c / btc_c.iloc[0],
        equity_nodef=(1 + pd.concat(rets_nd, axis=1).mean(axis=1)).cumprod(),
        watch=pd.DataFrame(watch), trades=pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(),
        hist=pd.concat(hist, ignore_index=True) if hist else pd.DataFrame(),
        bear_series=pd.Series(bear, index=idx), universe_now=now_list)


# ---- 요약 표 (마크다운·대시보드 공용) ----

def hold_summary(H: pd.DataFrame) -> pd.DataFrame:
    if H.empty:
        return pd.DataFrame()
    return H.groupby("coin").agg(설정수=("setting", "count"), 비중=("acct_weight", "sum"),
                                위험=("acct_risk", "sum"), 현재가=("last", "last"),
                                최초진입=("entry_time", "min")).sort_values("비중", ascending=False)


def stop_tranches(H: pd.DataFrame) -> list[dict]:
    out = []
    for c in hold_summary(H).index:
        sub = H[H["coin"] == c].groupby("stop").agg(비중=("acct_weight", "sum"),
                                                    설정=("setting", lambda s: ", ".join(s)))
        for stop, r in sub.sort_index(ascending=False).iterrows():
            out.append({"coin": c, "stop": stop, "비중": r["비중"], "설정": r["설정"]})
    return out


def entry_summary(E: pd.DataFrame, blocked: bool) -> pd.DataFrame:
    if E.empty:
        return pd.DataFrame()
    sub = E[E["blocked"] == blocked]
    if sub.empty:
        return pd.DataFrame()
    return sub.groupby("coin").agg(설정수=("setting", "count"), 비중=("acct_weight", "sum"),
                                  최저손절=("stop", "min"), 최고손절=("stop", "max"), 현재가=("last", "last"))


def watch_summary(W: pd.DataFrame | None) -> pd.DataFrame:
    """코인별 대기 현황: 몇 개 설정이 상승 추세인지, 다음 매수 신호까지 얼마나 남았는지."""
    if W is None or W.empty:
        return pd.DataFrame()
    rows = []
    for c, sub in W.groupby("coin", sort=False):
        last = float(sub["last"].iloc[0])
        up = int((sub["state"] == 1).sum())
        htf_up = int((sub["htf"] == 1).sum())
        cand = sub[(sub["state"] != 1) & (sub["htf"] == 1) & sub["trigger"].notna()]
        wait = sub[(sub["state"] != 1) & sub["trigger"].notna()]
        if not cand.empty:
            trig = float(cand["trigger"].min())
            note = "일봉 통과 — 거래량 1.5배로 이 가격 위에 마감하면 신호"
        elif not wait.empty:
            trig = float(wait["trigger"].min())
            note = "일봉 하락 중 — 일봉도 돌아서야 신호"
        else:
            trig = np.nan
            note = "이미 상승 추세 — 한 번 꺾인 뒤 새 신호"
        rows.append({"coin": c, "현재가": last, "상승설정": up, "일봉상승": htf_up, "돌파가": trig,
                     "거리": trig / last - 1 if trig == trig else np.nan, "보유": bool(sub["held"].any()),
                     "설명": note, "후보": not cand.empty})
    df = pd.DataFrame(rows).set_index("coin")
    return df.sort_values(["후보", "거리"], ascending=[False, True])


def bear_exit_level(s: State) -> tuple[float, float]:
    """하락장 해제 조건: BTC 일봉 종가 > 100일선. (필요한 가격, 지금 대비 %)"""
    lvl = float(s.btc_sma100.iloc[-1])
    return lvl, lvl / float(s.btc_close.iloc[-1]) - 1


def status_text(s: State) -> tuple[str, str]:
    """(상태 등급, 설명) — 등급: critical / warning / good"""
    if s.flip:
        return "critical", "BTC가 방금 100일선 아래로 내려갔습니다 → 다음 봉 시가에 보유 코인 전부 매도, 신규 진입 중지"
    if s.bear:
        return "warning", "BTC가 100일선 아래 (하락장) → 신규 진입 중지. 이미 보유한 코인은 손절가만 지키면 됨"
    return "good", "BTC가 100일선 위 (정상) → 신호가 나면 진입"


def write_markdown(s: State) -> Path:
    gap = s.btc_close.iloc[-1] / s.btc_sma100.iloc[-1] - 1
    level, msg = status_text(s)
    icon = {"critical": "🔴", "warning": "🟠", "good": "🟢"}[level]
    L = [f"# 신호 점검 — {s.now_kst:%Y-%m-%d %H:%M} (한국시간)", "",
         f"- 기준 봉: 4시간봉 {s.bar_open_kst:%m-%d %H:%M} ~ {s.bar_close_kst:%m-%d %H:%M} (한국시간, 마감된 봉)",
         "- 운용안: 매달 거래대금 상위 13개 코인 / 신호 봉 거래량 1.5배 이상일 때만 매수 / 12개 설정 나눠 운용 / 거래당 위험 1% / BTC 100일선 하락장 스위치",
         f"- 이번 달 매매 대상: {', '.join(short(c) for c in (s.universe_now or []))}",
         "- **알림용입니다. 주문은 직접 판단해서 넣으세요. 과거 성과가 미래를 보장하지 않습니다.**", "",
         "## 1. 시장 상태", "",
         f"- BTC 일봉 종가 {s.btc_close.iloc[-1]:,.0f} ({s.btc_close.index[-1]:%Y-%m-%d}) / "
         f"100일선 {s.btc_sma100.iloc[-1]:,.0f} → 100일선 대비 {gap * 100:+.1f}%",
         f"- {icon} **{msg}**", "", "## 2. 지금 보유해야 할 코인", ""]
    g = hold_summary(s.holds)
    if g.empty or s.flip:
        L.append("- 없음" if g.empty else "- (전부 매도 예정)")
    else:
        L += [f"총 투입 비중: 계좌의 **{g['비중'].sum() * 100:.1f}%** / "
              f"모두 손절가에 걸리면 잃는 금액: 계좌의 {g['위험'].sum() * 100:.2f}%", "",
              "| 코인 | 계좌 대비 보유 비중 | 보유 중인 설정 수 (12개 중) | 현재가 | 최초 진입 (한국시간) |",
              "|---|---|---|---|---|"]
        for c, r in g.iterrows():
            L.append(f"| {short(c)} | {r['비중'] * 100:.1f}% | {int(r['설정수'])} | {fmt_price(r['현재가'])} | "
                     f"{r['최초진입'] + KST:%Y-%m-%d %H:%M} |")
        L += ["", "### 손절가 (설정마다 달라서 묶음별로 나눠 걸기)", "",
              "보유량을 아래 비중대로 나눠 각각 손절 주문을 걸면 백테스트와 같은 방식입니다. "
              "손절가는 4시간봉이 마감될 때마다 올라갈 수 있습니다(내려가지는 않음).", "",
              "| 코인 | 손절가 | 계좌 대비 비중 | 해당 설정 |", "|---|---|---|---|"]
        for t in stop_tranches(s.holds):
            L.append(f"| {short(t['coin'])} | {fmt_price(t['stop'])} | {t['비중'] * 100:.1f}% | {t['설정']} |")

    L += ["", "## 3. 다음 4시간봉 시가에 새로 살 코인", ""]
    any_entry = False
    for blocked, title in ((False, None), (True, "하락장이라 건너뜀 (참고)")):
        g = entry_summary(s.entries, blocked)
        if g.empty:
            continue
        any_entry = True
        if title:
            L += ["", f"**{title}**", ""]
        L += ["| 코인 | 신호 난 설정 수 | 대략 매수 비중(계좌 대비) | 손절가 범위 | 현재가 |", "|---|---|---|---|---|"]
        for c, r in g.iterrows():
            rng = fmt_price(r["최저손절"]) if r["최저손절"] == r["최고손절"] else \
                f"{fmt_price(r['최저손절'])} ~ {fmt_price(r['최고손절'])}"
            L.append(f"| {short(c)} | {int(r['설정수'])} | {r['비중'] * 100:.1f}% | {rng} | {fmt_price(r['현재가'])} |")
    L.append("" if any_entry else "- 없음")
    if any_entry:
        L.append("매수 비중은 '손절되면 그 설정 몫의 1%를 잃는' 크기로 계산한 근사치입니다 (시가에 따라 조금 달라짐).")

    L += ["", "## 읽는 법", "",
          "- **설정 표기 `5/3`**: 스윙(꼭지·바닥) 판정 5봉 / 큰 시간봉(일봉) 스윙 판정 3봉",
          "- **보유 중인 설정 수**: 12개 설정 중 몇 개가 이 코인을 들고 있는지. 많을수록 여러 기준에서 상승 추세가 확인된 것",
          "- **100일선**: BTC 최근 100일 종가 평균. 이 아래면 하락장으로 봄"]
    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / "signals_latest.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def append_log(s: State) -> Path:
    """실행할 때마다 한 줄씩 기록. 같은 기준 봉이 이미 있으면 덮어씀."""
    path = REPORT_DIR / "signals_log.csv"
    g = hold_summary(s.holds)
    ent = entry_summary(s.entries, False)
    rec = {"실행시각": f"{s.now_kst:%Y-%m-%d %H:%M}", "기준봉": f"{s.bar_close_kst:%Y-%m-%d %H:%M}",
           "하락장": s.bear, "하락장전환": s.flip,
           "투입비중": round(float(g["비중"].sum()) if not g.empty else 0.0, 4),
           "보유": ";".join(f"{short(c)}:{w * 100:.1f}%" for c, w in g["비중"].items()) if not g.empty else "",
           "신규": ";".join(short(c) for c in ent.index) if not ent.empty else "",
           "모의자산": round(float(s.equity.iloc[-1]), 6), "BTC": round(float(s.btc_hold.iloc[-1]), 6)}
    old = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    if not old.empty and "기준봉" in old:
        old = old[old["기준봉"] != rec["기준봉"]]
    pd.concat([old, pd.DataFrame([rec])], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def run(interval: str = "4h", site_dir: Path | None = None, log=print) -> Path:
    s = compute(interval, log)
    path = write_markdown(s)
    log_path = append_log(s)
    from . import live
    recs = live.update(s, site_dir)
    chk = live.verify(s, recs)
    log(f"  실전 검증: 기록 {len(live.current(recs))}개 / 재계산 일치 {chk['ok']}/{chk['n']} / 누락 봉 {chk['gaps']}")
    from .notify import notify
    log(f"  텔레그램: {notify(s)}")
    if site_dir is not None:
        from .dashboard import write_site
        write_site(s, Path(site_dir), log_path, recs=recs, chk=chk)
        log(f"  대시보드 생성: {Path(site_dir) / 'index.html'}")
        import json
        from .notify import bot_texts
        (Path(site_dir) / "bot.json").write_text(json.dumps(bot_texts(s), ensure_ascii=False), encoding="utf-8")
    return path
