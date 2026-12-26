"""텔레그램 채팅 명령에 답하는 봇. GitHub Actions 예약 실행으로 돈다 (상시 서버 없음).
5분마다로 예약했지만 GitHub 이 자주 건너뛰어 실제 간격은 보통 1시간 안팎, 길면 몇 시간이다.

동작
  1. 대시보드에 올라간 bot.json (4시간마다 신호 점검이 미리 만들어 둔 답장) 을 읽는다
  2. 텔레그램에서 아직 안 읽은 메시지를 가져온다 (getUpdates)
  3. 등록된 대화방(TELEGRAM_CHAT_ID)에서 온 명령에만 답한다 — 다른 사람이 봇을 찾아와도 무시
  4. 처리한 메시지를 '읽음' 처리한다 (offset) → 다음 실행 때 같은 메시지에 또 답하지 않음

pandas 등 무거운 패키지 없이 requests 만 쓴다 → 실행 한 번에 수 초.
실행: python -m cryptobt.bot
"""
from __future__ import annotations

import os
import time

import requests

PAGE_URL = "https://dydgns741-a11y.github.io/crypto-signals/"
API = "https://api.telegram.org/bot{token}/{method}"

COMMANDS = [("status", "시장 상태 (하락장 여부, 해제 조건)"),
            ("hold", "보유 코인, 비중, 손절가"),
            ("coins", "이번 달 대상 코인과 신호까지 거리"),
            ("paper", "가상 계좌 수익률"),
            ("help", "명령 목록")]
ALIASES = {"상태": "status", "시장": "status", "보유": "hold", "손절": "hold", "코인": "coins",
           "대상": "coins", "계좌": "paper", "수익": "paper", "도움": "help", "start": "help"}


def help_text() -> str:
    return ("🤖 크립토 신호 봇 명령\n\n" + "\n".join(f"/{c} — {d}" for c, d in COMMANDS)
            + "\n\n한글로 '상태', '보유', '코인', '계좌' 라고 보내도 됩니다."
              "\n답장은 보통 1시간 안팎, 길면 몇 시간 뒤에 옵니다 (GitHub 서버가 확인하는 간격이 들쭉날쭉함).")


def parse(text: str) -> str:
    w = (text or "").strip().split()
    if not w:
        return "help"
    cmd = w[0].lstrip("/").split("@")[0].lower()
    return ALIASES.get(cmd, cmd) if ALIASES.get(cmd, cmd) in dict(COMMANDS) else "help"


def answer(cmd: str, data: dict | None) -> str:
    if cmd == "help":
        return help_text()
    if data is None:
        return "대시보드 데이터를 못 읽었습니다. 잠시 뒤 다시 보내 주세요."
    return data.get(cmd) or help_text()


def call(token: str, method: str, **params) -> dict:
    """텔레그램 서버가 가끔 연결을 끊음 → 3번까지 다시 시도."""
    for i in range(3):
        try:
            r = requests.post(API.format(token=token, method=method), json=params, timeout=30)
            break
        except requests.RequestException:
            if i == 2:
                raise
            time.sleep(3 * (i + 1))
    j = r.json()
    if not j.get("ok"):
        raise RuntimeError(f"{method} 실패: {j.get('description')}")
    return j


def fetch_data() -> dict | None:
    try:
        r = requests.get(PAGE_URL + "bot.json", params={"t": int(time.time())}, timeout=20)
        return r.json() if r.ok else None
    except Exception:
        return None


def run() -> str:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return "설정 안 됨 (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 없음)"
    ups = call(token, "getUpdates", timeout=0, allowed_updates=["message"])["result"]
    if not ups:
        return "새 메시지 없음"
    data, n = None, 0
    for u in ups:
        m = u.get("message") or {}
        if str((m.get("chat") or {}).get("id")) != str(chat) or "text" not in m:
            continue  # 등록된 대화방이 아니거나 글이 아닌 메시지 (사진 등) → 무시
        cmd = parse(m["text"])
        if cmd != "help" and data is None:
            data = fetch_data()
        call(token, "sendMessage", chat_id=chat, text=answer(cmd, data), disable_web_page_preview=True,
             reply_to_message_id=m["message_id"])
        n += 1
    call(token, "getUpdates", offset=ups[-1]["update_id"] + 1, timeout=0)  # 읽음 처리
    if n:  # 채팅창 '/' 메뉴에 명령 목록 표시
        call(token, "setMyCommands", commands=[{"command": c, "description": d} for c, d in COMMANDS])
    return f"메시지 {len(ups)}개 중 {n}개에 답함"


if __name__ == "__main__":
    try:
        print("텔레그램 답장 봇:", run())
    except requests.RequestException as e:
        # 일시적인 통신 오류는 실패로 치지 않음 (실패 메일 방지). 못 읽은 메시지는 다음 실행 때 답함
        print("텔레그램 답장 봇: 통신 오류 — 다음 실행 때 다시 시도:", type(e).__name__)
