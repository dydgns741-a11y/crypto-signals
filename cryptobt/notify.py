"""텔레그램 알림. 신호 점검 결과가 '바뀌었을 때만' 메시지를 보낸다.

보내는 경우
  - 시장 상태 변화 (정상 ↔ 하락장, 하락장 전환 = 전부 매도)
  - 다음 봉 시가에 새로 살 코인이 생김
  - 보유 코인이 늘거나 줄어듦 (손절 등)
  - 보유 코인의 손절가가 올라감
  - 하루 한 번 (한국시간 아침 9시 봉) 짧은 현황 요약
자동 실행이 건너뛴 봉이 있으면, 그 사이의 매수·전부 매도·아침 현황을 다음 실행 때 '늦은 알림'으로 보낸다.

환경 변수 (GitHub 저장소 Settings → Secrets 에 등록)
  TELEGRAM_BOT_TOKEN : BotFather 가 준 봇 토큰
  TELEGRAM_CHAT_ID   : 메시지를 받을 대화방 번호 (python main.py telegram 으로 확인)
둘 중 하나라도 없으면 아무것도 보내지 않는다.
이전 상태는 reports/notify_state.json 에 저장한다.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import requests

from .signals import (KST, REPORT_DIR, State, bear_exit_level, entry_summary, fmt_price, hold_summary, short,
                      stop_tranches, watch_summary)

STATE_PATH = REPORT_DIR / "notify_state.json"
PAGE_URL = "https://dydgns741-a11y.github.io/crypto-signals/"
API = "https://api.telegram.org/bot{token}/{method}"


def _creds() -> tuple[str | None, str | None]:
    return os.environ.get("TELEGRAM_BOT_TOKEN") or None, os.environ.get("TELEGRAM_CHAT_ID") or None


def send(text: str, token: str, chat_id: str) -> None:
    r = requests.post(API.format(token=token, method="sendMessage"),
                      json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True}, timeout=20)
    if not r.ok:
        raise RuntimeError(f"텔레그램 전송 실패: {r.status_code} {r.text[:200]}")


def snapshot(s: State) -> dict:
    g = hold_summary(s.holds)
    stops = {}
    for t in stop_tranches(s.holds):
        stops.setdefault(short(t["coin"]), []).append(round(float(t["stop"]), 8))
    ent = entry_summary(s.entries, False)
    return {"bar": f"{s.bar_close_kst:%Y-%m-%d %H:%M}", "bear": s.bear, "flip": s.flip,
            "holds": {} if (g.empty or s.flip) else {short(c): round(float(w), 4) for c, w in g["비중"].items()},
            "stops": {} if s.flip else stops,
            "entries": [short(c) for c in ent.index] if not ent.empty else []}


STEP = pd.Timedelta(hours=4)
LATE = pd.Timedelta(hours=1)  # 봉 마감 뒤 이만큼 지나서 보내면 늦었다고 표시


def missed(s: State, prev: dict | None) -> dict:
    """지난 실행 이후 건너뛴 봉에서 일어난 일. 시각은 모두 봉 마감(한국시간) 기준.
    bears: 하락장으로 바뀐 시각들, buys: 그때 샀어야 하고 지금도 보유 중, gone: 그 사이 샀다가 이미 끝난 코인."""
    out = {"n": 0, "bears": [], "buys": pd.DataFrame(), "gone": []}
    if prev is None or not prev.get("bar"):
        return out
    a, b = pd.Timestamp(prev["bar"]), s.bar_close_kst
    out["n"] = max(int((b - a) / STEP) - 1, 0)
    if not out["n"]:
        return out
    if s.bear_series is not None:
        x = s.bear_series.astype(bool)
        flips = x.index[(x & ~x.shift(1, fill_value=False)).to_numpy()] + STEP + KST
        out["bears"] = [t for t in flips if a < t < b]
    # 진입 시각 = 신호 봉 마감 시각. a 봉의 신호는 이미 알렸고, b 봉의 신호는 이번에 '살 코인'으로 나감
    H = s.holds
    if not H.empty and not s.flip:
        t = H["entry_time"] + KST
        out["buys"] = H[(t > a) & (t < b)]
    T = s.hist
    if T is not None and not T.empty:
        t = T["entry_time"] + KST
        done = T[(t > a) & (t < b) & (T["reason"] != "end")]
        held = set(H["coin"]) if not H.empty else set()
        out["gone"] = sorted({short(c) for c in done["coin"]} - {short(c) for c in held})
    return out


def late_parts(s: State, m: dict) -> list[str]:
    parts = []
    if m["bears"]:
        when = f"{m['bears'][-1]:%m-%d %H:%M}"
        if s.flip:
            pass  # 지금 또 전환된 것이므로 아래의 전환 알림으로 충분
        elif s.bear:
            parts.append(f"🔴 늦은 알림: {when} 봉에 하락장으로 바뀌었습니다.\n"
                         "→ 그때 보유 코인을 전부 매도했어야 합니다. 아직 들고 있다면 확인하세요. 신규 진입 중지")
        else:
            parts.append(f"🔴 늦은 알림: {when} 봉에 하락장으로 바뀌었다가 다시 풀렸습니다.\n"
                         "→ 운용안은 그때 보유 코인을 전부 매도했습니다")
    if not m["buys"].empty:
        lines = []
        for (c, t), g in m["buys"].groupby(["coin", "entry_time"], sort=False):
            entry, last = float(g["entry"].iloc[0]), float(g["last"].iloc[0])
            lo, hi = float(g["stop"].min()), float(g["stop"].max())
            lines.append(f"• {short(c)}: {t + KST:%m-%d %H:%M}에 {fmt_price(entry)} 매수 신호, "
                         f"지금 {fmt_price(last)} ({last / entry - 1:+.1%}), 비중 {g['acct_weight'].sum():.1%}, 손절가 "
                         + (fmt_price(lo) if lo == hi else f"{fmt_price(lo)}~{fmt_price(hi)}"))
        parts.append("🛒 늦은 알림: 건너뛴 봉에서 나온 매수 (운용안은 지금 보유 중)\n" + "\n".join(lines)
                     + "\n늦게 사면 백테스트와 결과가 달라집니다")
    if m["gone"]:
        parts.append("ℹ️ 건너뛴 사이 샀다가 이미 판 코인: " + ", ".join(m["gone"]))
    return parts


def build_messages(s: State, prev: dict | None, cur: dict) -> list[str]:
    head = f"[크립토 신호] {cur['bar']} 마감 봉 기준"
    m = missed(s, prev)
    delay = s.now_kst - s.bar_close_kst
    late = delay >= LATE
    if m["n"]:
        head += f"\n⏰ 자동 실행이 늦어 앞의 봉 {m['n']}개를 건너뛰었습니다"
    parts = late_parts(s, m)
    if s.flip:
        parts.append("🔴 하락장 전환! BTC가 100일선 아래로 내려갔습니다.\n→ 다음 봉 시가에 보유 코인 전부 매도, 신규 진입 중지")
    elif prev is not None and prev.get("bear") and not s.bear:
        parts.append("🟢 하락장 해제! BTC가 100일선 위로 올라왔습니다.\n→ 이제 매수 신호가 나면 진입합니다")

    if cur["entries"]:
        ent = entry_summary(s.entries, False)
        lines = [f"• {short(c)}: 계좌의 약 {r['비중'] * 100:.1f}% 매수, 손절가 "
                 + (fmt_price(r["최저손절"]) if r["최저손절"] == r["최고손절"]
                    else f"{fmt_price(r['최저손절'])}~{fmt_price(r['최고손절'])}")
                 for c, r in ent.iterrows()]
        if prev is None or set(cur["entries"]) != set(prev.get("entries", [])) or cur["bar"] != prev.get("bar"):
            title = (f"🛒 늦은 알림: 매수 신호 (약 {delay / pd.Timedelta(hours=1):.0f}시간 전 봉 마감, 매수 시점이 이미 지남)"
                     if late else "🛒 다음 4시간봉 시가에 살 코인")
            parts.append(title + "\n" + "\n".join(lines))

    if prev is not None and not s.flip:
        old, new = set(prev.get("holds", {})), set(cur["holds"])
        told = {short(c) for c in m["buys"]["coin"]} if not m["buys"].empty else set()  # 위에서 이미 알림
        if new - old - told:
            parts.append("➕ 새로 보유: " + ", ".join(sorted(new - old - told)))
        if old - new:
            parts.append("➖ 보유 끝 (손절 또는 매도): " + ", ".join(sorted(old - new)))
        raised = []
        for c, st in cur["stops"].items():
            before = prev.get("stops", {}).get(c)
            if before and c in old and max(st) > max(before):
                raised.append(f"• {c}: 손절가 " + " / ".join(fmt_price(v) for v in st))
        if raised:
            parts.append("⬆️ 손절가 올림 (주문 수정 필요)\n" + "\n".join(raised))

    # 가장 최근에 지나간 아침 9시 봉의 현황을 아직 안 보냈으면 보냄 (9시 봉을 건너뛰었으면 다음 실행 때 늦게라도)
    nine = (s.bar_close_kst - pd.Timedelta(hours=9)).normalize() + pd.Timedelta(hours=9)
    if prev is None or (prev.get("daily") or "") < f"{nine:%Y-%m-%d}":
        lvl, gap = bear_exit_level(s)
        w = sum(cur["holds"].values())
        market = "하락장 (신규 진입 중지)" if s.bear else "정상"
        tag = f" (늦은 알림: {nine:%m-%d} 아침분)" if prev is not None and nine < s.bar_close_kst else ""
        lines = [f"📋 현황{tag}: 시장 {market}, 투입 비중 {w * 100:.1f}%, 보유 {len(cur['holds'])}개"]
        if s.bear:
            lines.append(f"하락장 해제 조건: BTC 일봉 종가 {lvl:,.0f} 이상 (지금보다 {gap * 100:+.1f}%)")
        ws = watch_summary(s.watch)
        near = ws[ws["후보"]].head(3) if not ws.empty else ws
        if not near.empty:
            lines.append("신호에 가까운 코인: " + ", ".join(f"{short(c)} {r['거리'] * 100:+.1f}%" for c, r in near.iterrows()))
        parts.append("\n".join(lines))
        cur["daily"] = f"{nine:%Y-%m-%d}"
    elif prev is not None:
        cur["daily"] = prev.get("daily")

    if not parts:
        return []
    return [head + "\n\n" + "\n\n".join(parts) + f"\n\n대시보드: {PAGE_URL}\n(알림용 — 주문은 직접 판단)"]


def notify(s: State) -> str:
    prev = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else None
    cur = snapshot(s)
    msgs = build_messages(s, prev, cur)
    token, chat = _creds()
    REPORT_DIR.mkdir(exist_ok=True)
    if not token or not chat:
        STATE_PATH.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
        return "설정 안 됨 (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음) — 건너뜀"
    try:
        for m in msgs:
            send(m, token, chat)
    except Exception as e:  # 알림 실패가 대시보드 갱신을 막지 않도록
        return f"오류: {e}"
    STATE_PATH.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    return f"{len(msgs)}건 보냄" if msgs else "바뀐 것 없음 — 안 보냄"


def bot_texts(s: State) -> dict:
    """채팅 명령(/status 등)에 돌려줄 답장을 미리 만들어 둔다 → 대시보드에 bot.json 으로 올림.
    답장 봇(cryptobt/bot.py)은 이 파일만 읽으므로 가볍고 빠르다."""
    from . import portfolio as pf
    from .signals import LIVE_START, status_text
    head = f"기준: {s.bar_close_kst:%m-%d %H:%M} 마감 4시간봉 (한국시간)"
    lvl, gap = bear_exit_level(s)
    btc, sma = float(s.btc_close.iloc[-1]), float(s.btc_sma100.iloc[-1])
    g = hold_summary(s.holds)
    holding = not g.empty and not s.flip
    ent = entry_summary(s.entries, False)
    level, msg = status_text(s)
    icon = {"critical": "🔴", "warning": "🟠", "good": "🟢"}[level]

    st = [f"{icon} {msg}", "",
          f"BTC 일봉 종가 {btc:,.0f} / 100일선 {sma:,.0f} ({btc / sma - 1:+.1%})",
          (f"하락장 해제 조건: BTC 일봉 종가 {lvl:,.0f} 이상 (지금보다 {gap:+.1%})" if s.bear
           else f"하락장 전환 조건: BTC 일봉 종가 {lvl:,.0f} 미만 (지금보다 {gap:+.1%})"),
          f"투입 비중 {g['비중'].sum() if holding else 0:.1%}, 보유 {len(g) if holding else 0}개",
          f"다음 봉 시가에 살 코인: {', '.join(short(c) for c in ent.index) if not ent.empty else '없음'}"]

    if not holding:
        hd = ["보유할 코인 없음" if g.empty else "전부 매도 예정 (하락장 전환)"]
    else:
        hd = [f"총 투입 비중 {g['비중'].sum():.1%} / 전부 손절되면 계좌의 {g['위험'].sum():.2%} 손실", ""]
        for c, r in g.iterrows():
            hd.append(f"• {short(c)}: 비중 {r['비중']:.1%}, 현재가 {fmt_price(r['현재가'])}, "
                      f"진입 {r['최초진입'] + KST:%m-%d %H:%M}")
        hd += ["", "손절가 (보유량을 이 비중대로 나눠서 걸기)"]
        hd += [f"• {short(t['coin'])} {fmt_price(t['stop'])} — 비중 {t['비중']:.1%}" for t in stop_tranches(s.holds)]
    if not ent.empty:
        hd += ["", "🛒 다음 봉 시가에 살 코인"]
        hd += [f"• {short(c)}: 비중 약 {r['비중']:.1%}, 손절가 "
               + (fmt_price(r["최저손절"]) if r["최저손절"] == r["최고손절"]
                  else f"{fmt_price(r['최저손절'])}~{fmt_price(r['최고손절'])}") for c, r in ent.iterrows()]

    co = [f"이번 달({s.now_kst:%Y-%m}) 대상 {len(s.universe_now or [])}개 — 직전 3개월 거래대금 상위", ""]
    ws = watch_summary(s.watch)
    for c, r in ws.iterrows():
        if pd.isna(r["거리"]):
            note = "이미 상승 추세"
        else:
            note = f"신호까지 {r['거리']:+.1%} ({'일봉 통과' if r['후보'] else '일봉 하락 중'})"
        co.append(f"• {short(c)}{' (보유)' if r['보유'] else ''} {fmt_price(r['현재가'])} — {note}")
    co += ["", "※ 신호 가격을 넘는 봉의 거래량이 직전 20봉 평균의 1.5배 이상이어야 삽니다"]
    if s.bear:
        co += ["", "※ 지금은 하락장이라 신호가 나도 사지 않습니다"]

    live = s.equity.loc[LIVE_START:]
    m_all = pf.metrics(s.equity, 2190)
    pp = [f"가상 계좌 (시작 {LIVE_START}, 실제 돈 없이 신호대로 매매했다고 가정)"]
    if len(live) >= 2:
        lb = s.btc_hold.reindex(live.index).ffill()
        pp += [f"운용안 {live.iloc[-1] / live.iloc[0] - 1:+.2%} / BTC 단순 보유 {lb.iloc[-1] / lb.iloc[0] - 1:+.2%}",
               f"최대 낙폭 {float((live / live.cummax() - 1).min()):.2%} / 기록 {len(live)}개 봉"]
    else:
        pp.append("아직 기록이 쌓이는 중입니다")
    pp.append(f"참고: 백테스트(2018~) 연 {m_all['CAGR']:.1%}, 최대 낙폭 {m_all['MDD']:.1%}")

    tail = f"\n\n{head}\n대시보드: {PAGE_URL}"
    return {"updated": f"{s.now_kst:%Y-%m-%d %H:%M}", "bar": f"{s.bar_close_kst:%Y-%m-%d %H:%M}",
            "version": os.environ.get("GITHUB_SHA", ""),  # due.py 가 '코드가 바뀌었는지' 확인할 때 씀
            "status": "📋 시장 상태\n\n" + "\n".join(st) + tail,
            "hold": "💼 보유 현황\n\n" + "\n".join(hd) + tail,
            "coins": "🪙 대상 코인과 신호까지 거리\n\n" + "\n".join(co) + tail,
            "paper": "📈 가상 계좌\n\n" + "\n".join(pp) + tail}


def setup_check() -> None:
    """봇 연결 확인: 대화방 번호 찾기 + 시험 메시지 보내기."""
    token, chat = _creds()
    if not token:
        print("TELEGRAM_BOT_TOKEN 환경 변수가 없습니다.")
        return
    me = requests.get(API.format(token=token, method="getMe"), timeout=20).json()
    if not me.get("ok"):
        print("봇 토큰이 올바르지 않습니다:", me.get("description"))
        return
    print(f"봇 확인: @{me['result']['username']}")
    if not chat:
        up = requests.get(API.format(token=token, method="getUpdates"), timeout=20).json()
        chats = {}
        for u in up.get("result", []):
            m = u.get("message") or u.get("channel_post") or {}
            c = m.get("chat")
            if c:
                chats[c["id"]] = c.get("title") or c.get("first_name") or c.get("username") or ""
        if not chats:
            print("대화방을 못 찾았습니다. 텔레그램에서 봇에게 아무 메시지(예: 안녕)를 보낸 뒤 다시 실행하세요.")
            return
        for cid, name in chats.items():
            print(f"대화방 번호(TELEGRAM_CHAT_ID): {cid}  ({name})")
        chat = str(next(iter(chats)))
    send("✅ 크립토 신호 봇 연결 완료. 신호가 바뀔 때마다 여기로 알려드립니다.", token, chat)
    print("시험 메시지를 보냈습니다. 텔레그램을 확인하세요.")
