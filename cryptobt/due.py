"""신호 점검을 지금 돌려야 하는지 확인 (GitHub Actions 예약 실행 전용).

GitHub 예약 실행은 자주 늦거나 건너뛴다 → 30분마다 시도하고, 할 일이 없으면 몇 초 만에 끝낸다.
돌려야 하는 경우
  - 마지막으로 마감된 4시간봉이 대시보드(bot.json)의 기준 봉보다 새로움
  - 대시보드를 만든 코드 버전이 지금과 다름 (코드를 올렸는데 그 실행이 취소되거나 실패한 경우)
  - 대시보드를 못 읽음 (모르면 돌리는 쪽이 안전)

설치 없이 돌도록 파이썬 기본 기능만 쓴다. 실행: python -m cryptobt.due
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone

BOT_JSON = "https://dydgns741-a11y.github.io/crypto-signals/bot.json"
KST = timezone(timedelta(hours=9))


def last_close(now: datetime) -> str:
    """now 이전에 마지막으로 마감된 4시간봉의 마감 시각 (한국시간 글자, bot.json 의 bar 와 같은 형식)."""
    u = now.astimezone(timezone.utc)
    return u.replace(hour=u.hour // 4 * 4, minute=0, second=0, microsecond=0).astimezone(KST).strftime("%Y-%m-%d %H:%M")


def is_due(now: datetime, site: dict | None, sha: str) -> tuple[bool, str]:
    want = last_close(now)
    if not site or not site.get("bar"):
        return True, "대시보드를 못 읽음"
    if site["bar"] < want:
        return True, f"새 봉 {want} (대시보드 {site['bar']})"
    if sha and site.get("version") != sha:
        return True, "코드가 바뀜"
    return False, f"이미 처리한 봉 {want}"


def fetch() -> dict | None:
    try:
        with urllib.request.urlopen(f"{BOT_JSON}?t={int(time.time())}", timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


if __name__ == "__main__":
    # 예약 실행만 거른다. 코드 올림·수동 실행은 항상 돌림
    if os.environ.get("GITHUB_EVENT_NAME", "schedule") != "schedule":
        due, why = True, "예약 실행이 아님"
    else:
        due, why = is_due(datetime.now(timezone.utc), fetch(), os.environ.get("GITHUB_SHA", ""))
    print("신호 점검", "실행:" if due else "건너뜀:", why)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"due={'true' if due else 'false'}\n")
