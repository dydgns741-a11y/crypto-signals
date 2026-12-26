"""신호 점검 결과를 정적 웹페이지(대시보드) 한 장으로 만든다. GitHub Pages 에 그대로 올릴 수 있다."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import portfolio as pf
from .signals import (KST, LIVE_START, State, bear_exit_level, entry_summary, fmt_price, hold_summary, short,
                      status_text, stop_tranches, watch_summary)

STATUS = {"good": ("●", "정상", "var(--good)"), "warning": ("▲", "하락장", "var(--warning)"),
          "critical": ("■", "전부 매도", "var(--critical)")}


def _e(v) -> str:
    return html.escape(str(v))


def _table(head: list[str], rows: list[list], num_cols: set[int] = frozenset()) -> str:
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{_e(h)}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{_e(c)}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _series_json(s: pd.Series, digits: int = 6) -> tuple[list[str], list[float]]:
    s = s.dropna()
    return [d.strftime("%Y-%m-%d") for d in s.index], [round(float(v), digits) for v in s.to_numpy()]


def _pct(v, d=1) -> str:
    return "-" if v is None or pd.isna(v) else f"{v * 100:+.{d}f}%"


def _detail(s: State) -> str:
    """백테스트 상세 탭: 비교표, 연도별 수익률, 거래 통계, 코인별 통계, 최근 거래."""
    curves = {"운용안 (하락장 스위치 O)": s.equity, "스위치 없이 (12개 설정만)": s.equity_nodef,
              "BTC 단순 보유": s.btc_hold}
    curves = {k: v for k, v in curves.items() if v is not None}
    rows = []
    for name, eq in curves.items():
        m, mr = pf.metrics(eq, 2190), pf.metrics(eq.loc["2024-04-01":], 2190)
        y = pf.yearly_returns(eq)
        rows.append([name, _pct(m["CAGR"]), _pct(m["MDD"]), _pct(mr["CAGR"]), _pct(mr["MDD"]), _pct(y.get(2022))])
    out = ["<h3>전체 비교 (2018~, 수수료·슬리피지 포함)</h3>",
           _table(["", "연 수익률", "최대 낙폭", "최근(2024.4~) 연 수익률", "최근 최대 낙폭", "2022년 (큰 하락장)"],
                  rows, {1, 2, 3, 4, 5})]

    ys = {k: pf.yearly_returns(v) for k, v in curves.items()}
    years = sorted(set().union(*[set(v.index) for v in ys.values()]))
    out += ["<h3>연도별 수익률</h3>",
            _table(["연도", *curves.keys()], [[str(y), *[_pct(ys[k].get(y)) for k in curves]] for y in years],
                   set(range(1, len(curves) + 1)))]

    T = s.trades
    if T is not None and not T.empty:
        T = T.copy()
        T["ret"] = T["exit"] / T["entry"] - 1
        T["days"] = (T["exit_time"] - T["entry_time"]).dt.total_seconds() / 86400
        win, loss = T[T["R"] > 0], T[T["R"] <= 0]
        stats = [["거래 수 (12개 설정 합계)", f"{len(T):,}"],
                 ["이긴 거래 비율 (승률)", f"{len(win) / len(T) * 100:.1f}%"],
                 ["이긴 거래 평균 (손절 폭 대비 배수)", f"{win['R'].mean():.2f}R"],
                 ["진 거래 평균", f"{loss['R'].mean():.2f}R"],
                 ["거래당 평균", f"{T['R'].mean():+.3f}R"],
                 ["평균 보유 기간", f"{T['days'].mean():.1f}일 (이긴 거래 {win['days'].mean():.1f}일 / 진 거래 {loss['days'].mean():.1f}일)"],
                 ["가장 큰 수익 거래", f"{T['R'].max():.1f}R"],
                 ["하락장 전환으로 매도", f"{int((T['reason'] == 'regime').sum()):,}회"]]
        out += ["<h3>거래 통계</h3>", _table(["항목", "값"], stats, {1}),
                '<p class="gloss">R = 손절 폭 대비 배수. 1R = 손절에 걸렸을 때 잃는 금액(그 설정 몫 자금의 1%). '
                "승률이 낮아도 이긴 거래가 진 거래보다 훨씬 크면 전체는 이익입니다.</p>"]
        pc = T.groupby("coin").agg(n=("R", "size"), wr=("R", lambda r: (r > 0).mean()), avg=("R", "mean"),
                                   tot=("R", "sum"), days=("days", "mean")).sort_values("tot", ascending=False)
        out += ["<h3>코인별 성적</h3>",
                _table(["코인", "거래 수", "승률", "거래당 평균", "합계 (12로 나눔)", "평균 보유"],
                       [[short(c), int(r["n"]), f"{r['wr'] * 100:.0f}%", f"{r['avg']:+.2f}R",
                         f"{r['tot'] / 12:+.1f}R", f"{r['days']:.1f}일"] for c, r in pc.iterrows()], {1, 2, 3, 4, 5})]
        rec = T.sort_values("exit_time").tail(20).iloc[::-1]
        reason = {"stop": "손절", "regime": "하락장 매도"}
        out += ["<h3>최근 끝난 거래 20개</h3>",
                _table(["코인", "설정", "진입 (한국시간)", "청산", "수익률", "R", "이유"],
                       [[short(r["coin"]), r["setting"], f"{r['entry_time'] + KST:%Y-%m-%d %H:%M}",
                         f"{r['exit_time'] + KST:%Y-%m-%d %H:%M}", _pct(r["ret"]), f"{r['R']:+.2f}",
                         reason.get(r["reason"], r["reason"])] for _, r in rec.iterrows()], {4, 5})]
    return "".join(out)


def _verify_html(s: State, recs: list | None, chk: dict | None) -> str:
    """실전 검증: 재계산 일치 / 예상 범위 / 실전 거래."""
    from . import live
    recs = live.current(recs or [])
    if not recs or chk is None:
        return '<p class="empty">기록장이 아직 없습니다.</p>'
    start = pd.Timestamp(LIVE_START)
    first, last = pd.Timestamp(recs[0]["bar"]) + KST, pd.Timestamp(recs[-1]["bar"]) + KST
    if chk["n"] == 0:
        badge = '<span>재계산 일치 <b>확인할 기록 없음</b></span>'
    elif not chk["bad"]:
        badge = (f'<span>재계산 일치 <b style="color:var(--good)">✔ 정상</b> '
                 f'<b>{chk["ok"]}/{chk["n"]}</b>회</span>')
    else:
        badge = (f'<span>재계산 일치 <b style="color:var(--critical)">✖ 문제 발견</b> '
                 f'<b>{chk["ok"]}/{chk["n"]}</b>회</span>')
    out = [f'<div class="kv"><span>기록 {first:%m-%d %H:%M} ~ {last:%m-%d %H:%M} (한국시간)</span>'
           f'<span>기록 수 <b>{len(recs)}</b></span><span>빠진 봉 <b>{chk["gaps"]}</b></span>{badge}</div>']
    if chk["bad"]:
        out.append(_table(["봉 (한국시간)", "문제", "내용"],
                          [[f"{b['bar'] + KST:%m-%d %H:%M}", b["kind"], b["detail"]] for b in chk["bad"][-10:]]))

    out.append("<h3>운영 시작 이후 수익률 vs 백테스트 예상 범위</h3>")
    band = live.expected_band(s, start)
    if band is None:
        out.append('<p class="empty">아직 비교할 만큼 시간이 지나지 않았습니다 (4시간봉 2개 이상 필요).</p>')
    else:
        def judge(lo, hi):
            a = band["actual"]
            return "범위 안" if lo - 1e-9 <= a <= hi + 1e-9 else ("범위보다 나쁨" if a < lo else "범위보다 좋음")
        rows = [["모든 시기", f"{band['actual'] * 100:+.2f}%", *(f"{v * 100:+.2f}%" for v in band["all"]),
                 judge(band["all"][0], band["all"][2])]]
        if "cond" in band:
            tag = "하락장에서 시작한 시기" if s.bear_series.loc[:start].iloc[-1] else "정상장에서 시작한 시기"
            rows.append([tag, f"{band['actual'] * 100:+.2f}%", *(f"{v * 100:+.2f}%" for v in band["cond"]),
                         judge(band["cond"][0], band["cond"][2])])
        out.append(f'<p class="gloss">경과 {band["days"]:.1f}일. 백테스트(2018~운영 시작 전)에서 같은 길이의 기간을 '
                   f'전부 뽑아 수익률을 줄 세운 결과와 비교합니다.</p>')
        out.append(_table(["비교 대상", "실제(가상 계좌)", "하위 10%", "중앙값", "상위 10%", "판정"], rows, {1, 2, 3, 4}))

    out.append("<h3>운영 시작 이후 거래 vs 백테스트 거래</h3>")
    tc = live.trade_compare(s, start)
    if tc:
        f = lambda v, p: "-" if v != v else (f"{v * 100:.0f}%" if p else f"{v:+.2f}R")
        out.append(_table(["구분", "끝난 거래 수", "승률", "거래당 평균"],
                          [["백테스트 (운영 시작 전)", f"{tc['bt']['n']:,}", f(tc['bt']['win'], 1), f(tc['bt']['avgR'], 0)],
                           ["운영 시작 이후", f"{tc['live']['n']:,}", f(tc['live']['win'], 1), f(tc['live']['avgR'], 0)]],
                          {1, 2, 3}))
        out.append(f'<p class="gloss">거래 수는 12개 설정 합계(거래 하나 = 계좌의 1/12). 지금 보유 중 {tc["open"]}건. '
                   '승률·평균은 30건 이상 쌓여야 비교할 의미가 있습니다.</p>')
    return "".join(out)


def write_site(s: State, site: Path, log_path: Path, recs: list | None = None, chk: dict | None = None) -> Path:
    site.mkdir(parents=True, exist_ok=True)
    level, msg = status_text(s)
    icon, label, color = STATUS[level]
    gap = s.btc_close.iloc[-1] / s.btc_sma100.iloc[-1] - 1
    g = hold_summary(s.holds)
    weight = 0.0 if g.empty or s.flip else float(g["비중"].sum())
    m_all = pf.metrics(s.equity, 2190)
    m_rec = pf.metrics(s.equity.loc["2024-04-01":], 2190)

    # 차트 데이터 (일 단위로 줄임)
    eq_d = s.equity.groupby(s.equity.index.date).last()
    bh_d = s.btc_hold.groupby(s.btc_hold.index.date).last()
    eq_d.index = pd.to_datetime(eq_d.index)
    bh_d.index = pd.to_datetime(bh_d.index)
    x1, y_eq = _series_json(eq_d, 4)
    _, y_bh = _series_json(bh_d.reindex(eq_d.index).ffill(), 4)
    last_year = s.btc_close.index[-1] - pd.Timedelta(days=365)
    bc = s.btc_close.loc[last_year:]
    x2, y_btc = _series_json(bc, 0)
    _, y_sma = _series_json(s.btc_sma100.reindex(bc.index), 0)
    charts = {
        "equity": {"x": x1, "log": True, "fmt": "x", "series": [
            {"name": "운용안 (12개 설정 + 하락장 스위치)", "values": y_eq, "color": "var(--s1)"},
            {"name": "BTC 단순 보유", "values": y_bh, "color": "var(--s2)"}]},
        "btc": {"x": x2, "log": False, "fmt": "usd", "series": [
            {"name": "BTC 일봉 종가", "values": y_btc, "color": "var(--s1)"},
            {"name": "100일선 (최근 100일 평균)", "values": y_sma, "color": "var(--s2)"}]},
    }

    # 보유 / 손절 / 신규 표
    if g.empty or s.flip:
        hold_html = f'<p class="empty">{"보유할 코인 없음" if g.empty else "전부 매도 예정"}</p>'
    else:
        hold_html = _table(["코인", "계좌 대비 보유 비중", "보유 중인 설정 (12개 중)", "현재가", "최초 진입"],
                           [[short(c), f"{r['비중'] * 100:.1f}%", int(r["설정수"]), fmt_price(r["현재가"]),
                             f"{r['최초진입'] + KST:%m-%d %H:%M}"] for c, r in g.iterrows()], {1, 2, 3})
        hold_html += "<h3>손절가 — 보유량을 이 비중대로 나눠서 각각 걸기</h3>" + _table(
            ["코인", "손절가", "계좌 대비 비중", "해당 설정"],
            [[short(t["coin"]), fmt_price(t["stop"]), f"{t['비중'] * 100:.1f}%", t["설정"]]
             for t in stop_tranches(s.holds)], {1, 2})
    ent = entry_summary(s.entries, False)
    ent_b = entry_summary(s.entries, True)

    def ent_table(e):
        return _table(["코인", "신호 난 설정 수", "대략 매수 비중", "손절가 범위", "현재가"],
                      [[short(c), int(r["설정수"]), f"{r['비중'] * 100:.1f}%",
                        fmt_price(r["최저손절"]) if r["최저손절"] == r["최고손절"]
                        else f"{fmt_price(r['최저손절'])} ~ {fmt_price(r['최고손절'])}", fmt_price(r["현재가"])]
                       for c, r in e.iterrows()], {1, 2, 4})
    ent_html = ent_table(ent) if not ent.empty else '<p class="empty">새로 살 코인 없음</p>'
    if not ent_b.empty:
        ent_html += "<h3>하락장이라 건너뛴 신호 (참고)</h3>" + ent_table(ent_b)

    lg = pd.read_csv(log_path, encoding="utf-8-sig").tail(30).iloc[::-1] if log_path.exists() else pd.DataFrame()
    log_html = _table(["기준 봉 마감", "시장", "투입 비중", "보유", "신규"],
                      [[r["기준봉"], "하락장" if str(r["하락장"]) == "True" else "정상",
                        f"{float(r['투입비중']) * 100:.1f}%" if "투입비중" in r and pd.notna(r["투입비중"]) else "-",
                        r["보유"] if pd.notna(r["보유"]) else "", r["신규"] if pd.notna(r["신규"]) else ""]
                       for _, r in lg.iterrows()], {2}) if not lg.empty else '<p class="empty">기록 없음</p>'

    # 코인별 대기 현황
    ws = watch_summary(s.watch)
    if ws.empty:
        watch_html = '<p class="empty">데이터 없음</p>'
    else:
        watch_html = _table(
            ["코인", "현재가", "상승 추세 설정 (12개 중)", "일봉 추세 통과 (12개 중)", "신호 가격", "신호까지", "상태"],
            [[short(c) + (" (보유)" if r["보유"] else ""), fmt_price(r["현재가"]), int(r["상승설정"]),
              int(r["일봉상승"]), "-" if pd.isna(r["돌파가"]) else fmt_price(r["돌파가"]),
              "-" if pd.isna(r["거리"]) else f"{r['거리'] * 100:+.1f}%", r["설명"]]
             for c, r in ws.iterrows()], {1, 2, 3, 4, 5})
    lvl, need = bear_exit_level(s)
    bear_note = (f"하락장 해제 조건: BTC 일봉 종가가 100일선({lvl:,.0f}) 위로 마감 — 지금보다 {need * 100:+.1f}%"
                 if s.bear else f"하락장 전환 조건: BTC 일봉 종가가 100일선({lvl:,.0f}) 아래로 마감 — 지금보다 {need * 100:+.1f}%")

    # 가상 계좌 (대시보드 운영 시작 이후 = 실전 검증 구간)
    live = s.equity.loc[LIVE_START:]
    live_btc = s.btc_hold.reindex(live.index).ffill()
    if len(live) >= 2:
        lx = [(t + KST).strftime("%Y-%m-%d %H:%M") for t in live.index]
        charts["paper"] = {"x": lx, "log": False, "fmt": "pct", "series": [
            {"name": "운용안 가상 계좌", "values": [round(float(v), 6) for v in live / live.iloc[0]], "color": "var(--s1)"},
            {"name": "BTC 단순 보유", "values": [round(float(v), 6) for v in live_btc / live_btc.iloc[0]],
             "color": "var(--s2)"}]}
        p_ret, b_ret = live.iloc[-1] / live.iloc[0] - 1, live_btc.iloc[-1] / live_btc.iloc[0] - 1
        p_dd = float((live / live.cummax() - 1).min())
        paper_html = (f'<div class="kv"><span>시작 {pd.Timestamp(LIVE_START):%Y-%m-%d}</span>'
                      f'<span>운용안 <b>{p_ret * 100:+.2f}%</b></span><span>BTC 보유 <b>{b_ret * 100:+.2f}%</b></span>'
                      f'<span>최대 낙폭 <b>{p_dd * 100:.2f}%</b></span></div><div class="chart" id="paper"></div>')
    else:
        paper_html = '<p class="empty">기록이 쌓이는 중입니다 (4시간마다 한 점씩 추가).</p>'

    # 백테스트 상세
    detail_html = _detail(s)

    tiles = [
        ("시장 상태", f'<span style="color:{color}">{icon}</span> {label}', msg),
        ("BTC vs 100일선", f"{gap * 100:+.1f}%",
         f"종가 {s.btc_close.iloc[-1]:,.0f} / 100일선 {s.btc_sma100.iloc[-1]:,.0f} · 해제까지 {need * 100:+.1f}%"
         if s.bear else f"종가 {s.btc_close.iloc[-1]:,.0f} / 100일선 {s.btc_sma100.iloc[-1]:,.0f}"),
        ("지금 투입 비중", f"{weight * 100:.1f}%", f"보유 코인 {0 if g.empty or s.flip else len(g)}개"),
        ("백테스트 (2018~)", f"연 {m_all['CAGR'] * 100:.1f}%",
         f"최대 낙폭 {m_all['MDD'] * 100:.1f}% · 최근(2024.4~) 연 {m_rec['CAGR'] * 100:.1f}%"),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="tl">{_e(t)}</div><div class="tv">{v}</div>'
                         f'<div class="ts">{_e(sub)}</div></div>' for t, v, sub in tiles)

    page = TEMPLATE.replace("{{TILES}}", tiles_html).replace("{{HOLD}}", hold_html) \
        .replace("{{ENTRY}}", ent_html).replace("{{LOG}}", log_html) \
        .replace("{{WATCH}}", watch_html).replace("{{BEARNOTE}}", _e(bear_note)) \
        .replace("{{PAPER}}", paper_html).replace("{{DETAIL}}", detail_html) \
        .replace("{{VERIFY}}", _verify_html(s, recs, chk)) \
        .replace("{{UNIVERSE}}", _e(f"이번 달({s.now_kst:%Y-%m}) 매매 대상 — 직전 3개월 거래대금 상위 {len(s.universe_now or [])}개: "
                                    + ", ".join(short(c) for c in (s.universe_now or [])))) \
        .replace("{{UPDATED}}", f"{s.now_kst:%Y-%m-%d %H:%M}") \
        .replace("{{BAR}}", f"{s.bar_open_kst:%m-%d %H:%M} ~ {s.bar_close_kst:%m-%d %H:%M}") \
        .replace("{{DATA}}", json.dumps(charts, ensure_ascii=False))
    path = site / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>크립토 신호 대시보드</title>
<style>
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,0.10);--s1:#257de0;--s2:#f47230;--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,0.10);--s1:#338ced;--s2:#e76624}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
main{max-width:1080px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:0 0 12px}h3{font-size:14px;margin:18px 0 8px;color:var(--ink2);font-weight:600}
.meta{color:var(--ink2);font-size:13px;margin-bottom:16px}
.warn{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:13px;color:var(--ink2);margin-bottom:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.card{margin-bottom:16px}
.tl{font-size:13px;color:var(--ink2)}.tv{font-size:24px;font-weight:650;margin:2px 0}.ts{font-size:12px;color:var(--ink2)}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--ink2);font-weight:600;font-size:13px}.num{text-align:right;font-variant-numeric:tabular-nums}
.empty{color:var(--ink2);margin:4px 0}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin-bottom:6px}
.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px;border-radius:1px}
.chart{position:relative}.chart svg{display:block;width:100%;height:280px}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:6px 10px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;white-space:nowrap}
.tip b{display:block;margin-bottom:2px}.tip i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
details{margin-top:8px}summary{cursor:pointer;color:var(--ink2);font-size:13px}
.gloss{font-size:13px;color:var(--ink2)}.gloss li{margin:3px 0}
.tabs{display:flex;gap:4px;margin-bottom:16px;border-bottom:1px solid var(--grid)}
.tabs button{background:none;border:0;border-bottom:2px solid transparent;color:var(--ink2);font:inherit;font-weight:600;padding:8px 14px;cursor:pointer}
.tabs button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--s1)}
.kv{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;color:var(--ink2);margin-bottom:8px}.kv b{color:var(--ink)}
</style></head><body><main>
<h1>크립토 신호 대시보드</h1>
<div class="meta">마지막 업데이트 {{UPDATED}} (한국시간) · 기준 4시간봉 {{BAR}} · 4시간봉 마감 뒤 자동 갱신 (GitHub 사정으로 몇 시간 늦을 수 있음)</div>
<div class="warn">알림용 페이지입니다. 주문 기능은 없고, 실제 매매는 직접 판단하세요. 백테스트(과거 데이터 시험) 결과는 미래 수익을 보장하지 않습니다.</div>
<nav class="tabs" role="tablist"><button role="tab" data-tab="main" aria-selected="true">신호</button><button role="tab" data-tab="detail" aria-selected="false">백테스트 상세</button></nav>
<section id="tab-main">
<div class="tiles">{{TILES}}</div>
<div class="card"><h2>지금 보유해야 할 코인</h2>{{HOLD}}</div>
<div class="card"><h2>다음 4시간봉 시가에 새로 살 코인</h2>{{ENTRY}}</div>
<div class="card"><h2>코인별 대기 현황 — 다음 신호까지 얼마나 남았나</h2><p class="gloss">{{UNIVERSE}}</p><p class="gloss">{{BEARNOTE}}</p>{{WATCH}}
<p class="gloss">신호 가격 = 4시간봉 종가가 이 가격을 넘으면 '추세가 위로 꺾였다'고 보고 매수 신호 (일봉 추세도 상승이고, 그 봉의 거래량이 직전 20봉 평균의 1.5배 이상이어야 함). 설정마다 기준이 달라 가장 가까운 값을 표시. 하락장 동안에는 신호가 나도 사지 않습니다.</p></div>
<div class="card"><h2>가상 계좌 — 대시보드 운영 시작 이후 실제 흐름</h2>{{PAPER}}
<p class="gloss">운영 시작일부터 신호대로 정확히 사고팔았다고 가정한 결과. 과거 데이터에 맞춘 백테스트와 달리 '미래'에서 확인하는 진짜 검증 구간입니다.</p></div>
<div class="card"><h2>실전 흐름 검증 — 그때 알려준 내용이 지금 다시 계산해도 같은가</h2>{{VERIFY}}
<p class="gloss">4시간마다 그 순간의 보유 목록·자산 값을 <a href="live_journal.jsonl">기록장</a>에 남기고(나중에 고치지 않음), 매번 최신 데이터로 처음부터 다시 계산해 비교합니다. 다르면 신호가 나중에 바뀌는(미래 정보를 몰래 쓰는) 문제라서, 백테스트 결과도 믿을 수 없다는 경고입니다. 빠진 봉 = GitHub 자동 실행이 건너뛴 4시간봉 수(신호 자체에는 영향 없음).</p></div>
<div class="card"><h2>BTC 가격과 100일선 (최근 1년)</h2><div class="chart" id="btc"></div>
<p class="gloss">BTC 종가가 100일선 아래로 내려가면 하락장으로 보고 신규 진입을 멈춥니다.</p></div>
<div class="card"><h2>운용안 백테스트 자산 곡선 (2018~, 시작=1, 로그 눈금)</h2><div class="chart" id="equity"></div>
<p class="gloss">로그 눈금: 같은 높이 차이 = 같은 비율의 변화. 수수료·슬리피지 포함, 레버리지 없음.</p></div>
<div class="card"><h2>최근 기록 (최대 30회)</h2>{{LOG}}</div>
</section>
<section id="tab-detail" hidden><div class="card"><h2>백테스트 상세</h2>{{DETAIL}}</div></section>
<div class="card"><h2>용어 풀이</h2><ul class="gloss">
<li><b>운용안</b>: 매달 1일, 직전 3개월 거래대금(사고판 금액) 상위 13개 코인이 그 달의 매매 대상(달러 연동 코인·금·주식 토큰은 제외). 대상에서 빠져도 이미 산 코인은 손절가까지 보유. 4시간봉. 직전 꼭지(스윙 고점)를 뚫고 추세가 위로 꺾이고, 그 봉의 거래량이 직전 20봉 평균의 1.5배 이상이면 매수, 직전 바닥(스윙 저점)을 손절가로 두고 따라 올림</li>
<li><b>12개 설정</b>: 꼭지·바닥을 판정하는 봉 수(3·5·8·13) × 일봉 추세 판정 봉 수(2·3·5). 하나만 고르지 않고 자금을 12등분해 모두 운용</li>
<li><b>설정 표기 5/3</b>: 4시간봉 꼭지·바닥 판정 5봉 / 일봉 판정 3봉</li>
<li><b>거래당 위험 1%</b>: 손절되면 (그 설정 몫 자금의) 1%를 잃도록 수량을 정함</li>
<li><b>100일선</b>: BTC 최근 100일 종가 평균</li>
<li><b>최대 낙폭</b>: 고점 대비 가장 크게 빠졌던 비율</li>
<li><b>신호 가격</b>: 직전 꼭지(스윙 고점). 4시간봉 종가가 거래량 1.5배 이상으로 이 위에 마감하면 매수 신호</li>
<li><b>일봉 추세 통과</b>: 일봉 기준으로도 상승 추세인 설정 수. 통과해야 4시간봉 신호가 유효</li>
<li><b>R</b>: 손절 폭 대비 배수. +3R = 손절했으면 잃었을 금액의 3배를 벎</li>
<li><b>가상 계좌</b>: 실제 돈 없이 신호대로 매매했다고 가정한 기록 (모의 투자)</li></ul></div>
</main>
<script>
const DATA = {{DATA}};
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v.replace(/var\((.*)\)/,'$1')).trim();
function fmtV(v, f){ if(f==='usd') return '$'+Math.round(v).toLocaleString(); if(f==='pct') return ((v-1)*100).toFixed(2)+'%'; return v>=10? v.toFixed(1)+'배' : v.toFixed(2)+'배'; }
function draw(id){
  const d = DATA[id], el = document.getElementById(id);
  const lg = document.createElement('div'); lg.className='legend';
  lg.innerHTML = d.series.map(s=>`<span><i style="background:${s.color}"></i>${s.name}</span>`).join('');
  el.before(lg);
  const W = el.clientWidth || 800, H = 280, m = {l:64, r:16, t:10, b:26};
  const n = d.x.length, tx = i => m.l + (W-m.l-m.r) * i/(n-1);
  const all = d.series.flatMap(s=>s.values).filter(v=>v>0);
  let lo = Math.min(...all), hi = Math.max(...all);
  const f = d.log ? Math.log : (v=>v);
  if(!d.log){ const p=(hi-lo)*0.05; lo-=p; hi+=p; }
  const ty = v => m.t + (H-m.t-m.b) * (1 - (f(v)-f(lo))/(f(hi)-f(lo)));
  let g = '';
  // 눈금
  let ticks = [];
  if(d.log){ for(let e=Math.floor(Math.log10(lo)); e<=Math.ceil(Math.log10(hi)); e++) [1,2,5].forEach(k=>{const v=k*10**e; if(v>=lo&&v<=hi) ticks.push(v);}); }
  else { const st = Math.pow(10, Math.floor(Math.log10((hi-lo)/4))); const step = [1,2,5,10].map(k=>k*st).find(s=>(hi-lo)/s<=6); for(let v=Math.ceil(lo/step)*step; v<=hi; v+=step) ticks.push(v); }
  ticks.forEach(v=>{ const y=ty(v); g+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y}" y2="${y}" stroke="var(--grid)" stroke-width="1"/>`+
    `<text x="${m.l-8}" y="${y+4}" text-anchor="end" font-size="11" fill="var(--ink2)">${fmtV(v,d.fmt)}</text>`; });
  // x 눈금 (연/월)
  const intraday = d.x[0].length > 10, yearly = !intraday && n > 500;
  const key = x => intraday ? x.slice(0,10) : yearly ? x.slice(0,4) : x.slice(0,7);
  const show = k => intraday ? k.slice(5).replace('-','.') : yearly ? k : k.slice(2).replace('-','.');
  let marks = []; d.x.forEach((x,i)=>{ if(i>0 && key(x)!==key(d.x[i-1])) marks.push([i, show(key(x))]); });
  const every = Math.max(1, Math.ceil(marks.length/8));
  marks.filter((_,j)=>j%every===0).forEach(([i,lab])=>{
     g+=`<text x="${tx(i)}" y="${H-8}" text-anchor="middle" font-size="11" fill="var(--ink2)">${lab}</text>`; });
  g += `<line x1="${m.l}" x2="${W-m.r}" y1="${H-m.b}" y2="${H-m.b}" stroke="var(--axis)"/>`;
  d.series.forEach(s=>{ let p=''; s.values.forEach((v,i)=>{ if(v>0) p += (p?'L':'M')+tx(i).toFixed(1)+','+ty(v).toFixed(1); });
    g += `<path d="${p}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`; });
  g += `<line id="${id}-x" y1="${m.t}" y2="${H-m.b}" stroke="var(--axis)" stroke-dasharray="3 3" visibility="hidden"/>`;
  d.series.forEach((s,k)=>{ g += `<circle id="${id}-d${k}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="2" visibility="hidden"/>`; });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${g}<rect x="${m.l}" y="0" width="${W-m.l-m.r}" height="${H}" fill="transparent" id="${id}-hit"/></svg><div class="tip" id="${id}-tip"></div>`;
  const svg = el.querySelector('svg'), tip = document.getElementById(id+'-tip'), xl = document.getElementById(id+'-x');
  function move(ev){
    const r = svg.getBoundingClientRect(), px = (ev.touches?ev.touches[0].clientX:ev.clientX) - r.left;
    const sx = px * W / r.width; const i = Math.max(0, Math.min(n-1, Math.round((sx-m.l)/(W-m.l-m.r)*(n-1))));
    xl.setAttribute('x1', tx(i)); xl.setAttribute('x2', tx(i)); xl.setAttribute('visibility','visible');
    d.series.forEach((s,k)=>{ const c=document.getElementById(`${id}-d${k}`); const v=s.values[i];
      if(v>0){ c.setAttribute('cx',tx(i)); c.setAttribute('cy',ty(v)); c.setAttribute('visibility','visible'); } else c.setAttribute('visibility','hidden'); });
    tip.innerHTML = `<b>${d.x[i]}</b>` + d.series.map(s=>`<div><i style="background:${s.color}"></i>${s.name}: ${s.values[i]>0?fmtV(s.values[i],d.fmt):'-'}</div>`).join('');
    tip.style.display='block'; const left = tx(i)/W*r.width; tip.style.left = (left > r.width*0.6 ? left - tip.offsetWidth - 12 : left + 12) + 'px'; tip.style.top = '8px';
  }
  function leave(){ tip.style.display='none'; xl.setAttribute('visibility','hidden'); d.series.forEach((s,k)=>document.getElementById(`${id}-d${k}`).setAttribute('visibility','hidden')); }
  svg.addEventListener('mousemove', move); svg.addEventListener('touchmove', move, {passive:true});
  svg.addEventListener('mouseleave', leave); svg.addEventListener('touchend', leave);
}
Object.keys(DATA).filter(id=>document.getElementById(id) && DATA[id].x.length>1).forEach(draw);
document.querySelectorAll('.tabs button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('.tabs button').forEach(x=>x.setAttribute('aria-selected', x===b));
  document.getElementById('tab-main').hidden = b.dataset.tab!=='main';
  document.getElementById('tab-detail').hidden = b.dataset.tab!=='detail';
}));
</script></body></html>
"""
