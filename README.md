# cryptobt — 크립토 전략 백테스트

바이낸스 공개 API(키 불필요)에서 일봉 데이터를 받아 매매 전략을 백테스트합니다.

## 설치
```powershell
pip install -r requirements.txt
```

## 사용법
```powershell
python main.py list                                   # 전략 목록
python main.py run --symbol BTCUSDT --strategy sma_cross --params fast=20 slow=100
python main.py compare --symbol ETHUSDT --start 2020-01-01   # 전 전략 비교
python main.py optimize --symbol BTCUSDT --strategy donchian_breakout  # 학습/검증 분할 최적화
```
공통 옵션: `--start`, `--end`, `--fee`(기본 0.001), `--slippage`(기본 0.0005), `--refresh`

- 데이터는 `data/`에 CSV로 캐시되고, 이후 실행 시 새 일봉만 추가로 받습니다.
- 차트는 `reports/`에 PNG로 저장됩니다.

## 학습 자료 기반 전략 검증 (`study`)
```powershell
python main.py study                                   # 5개 코인 × 4시간봉·일봉, 전략 3개 × 필터 6가지
python main.py study --symbols BTCUSDT ETHUSDT --intervals 4h --strategies breakout
```
- 전략: ① 가짜 돌파 후 되돌림(sweep) ② 상승 추세 눌림목(ote) ③ 추세 꺾임 따라가기(breakout)
- 필터: 큰 시간봉 추세 / 싼 구간 / 와이코프 거래량 / 빈 가격 구간
- 손절가·목표가를 봉 안에서 체결, 거래당 자산 1% 위험으로 수량 계산, 레버리지 없음
- 결과: `reports/study_report_*.md` (설명 포함 리포트), `*.csv`, BTC 자산 곡선 PNG
- 용어 풀이와 학습 노트: `notes/study_notes.md`
- 엔진 검사: `python tests/test_engine.py`

## ③ 전략 심화 검증
```powershell
python main.py robust       # 설정 바꾸기·새 코인·연도별·비용 2배·위험 비율 (견고성)
python main.py portfolio    # 코인 13개를 하나의 계좌로 동시에 운용 (거래당 위험 × 총 위험 한도)
python main.py walkforward  # 6개월마다 과거 데이터로만 설정을 골라 다음 6개월 성과 확인 (워크포워드)
python main.py defense      # BTC 하락장(50/100/200일선, 일봉 추세) 판단 시 신규 진입 중지·위험 축소 비교
```

## 신호 점검 (알림용, 주문 기능 없음)
```powershell
python main.py signals
```
- 최종 운용안: 매달 1일 직전 3개월 거래대금 상위 13개 코인(달러 연동·금·주식 토큰 제외, 상장 폐지 코인 포함해 시험, `python main.py universe`) / 신호 봉 거래량이 직전 20봉 평균의 1.5배 이상일 때만 매수(`python main.py select`) / 12개 설정(스윙 봉 수 3·5·8·13 × 큰 시간봉 2·3·5)에 자금을 나눠 운용 / 거래당 위험 1% /
  BTC가 100일선 아래면 신규 진입 중지, 하락장으로 바뀌는 순간 보유분 전부 매도
- 최신 마감 4시간봉까지 데이터를 받아 **지금 보유해야 할 코인·비중·손절가(묶음별)** 와 **다음 봉 시가에 살 코인**을 보여줌
- 결과: `reports/signals_latest.md` (덮어씀), 실행 기록: `reports/signals_log.csv` (한 줄씩 추가)
- 4시간봉 마감 시각(UTC 0·4·8·12·16·20시 = 한국 9·13·17·21·1·5시) 직후에 돌리면 됨
- `python main.py signals --site site` → `site/index.html` 대시보드 웹페이지도 생성

## 자동 대시보드 (GitHub Actions + GitHub Pages)
- `.github/workflows/dashboard.yml`이 30분마다 새로 마감된 4시간봉이 있는지 확인(`cryptobt/due.py`)하고, 있으면 신호 점검을 돌려 대시보드를 GitHub Pages에 올림
- GitHub 예약 실행은 늦거나 건너뛸 수 있음 (2026년 12월 20~26일에는 봉 마감 뒤 갱신까지 중간값 3.4시간)
- 저장소 Settings → Pages → Source를 **GitHub Actions**로 설정해야 함
- Actions 탭 → dashboard → Run workflow 로 수동 실행 가능
- 저장소에 60일 동안 변경이 없으면 GitHub가 예약 실행을 자동으로 멈춤 → Actions 탭에서 다시 켜기
- 대시보드 구성: 신호 탭(시장 상태·보유·신규·코인별 대기 현황·가상 계좌·차트·기록) / 백테스트 상세 탭(비교·연도별·거래 통계·코인별·최근 거래)

## 텔레그램 알림
신호가 바뀔 때만(하락장 전환/해제, 새 매수, 보유 변화, 손절가 올림) + 하루 한 번(한국시간 9시 봉) 현황을 보냄.
자동 실행이 봉을 건너뛰면 그 사이의 매수·전부 매도·아침 현황을 다음 실행 때 '늦은 알림'으로 보냄.
1. 텔레그램에서 `@BotFather` → `/newbot` → 봇 이름 정하기 → **봇 토큰** 받기
2. 만든 봇에게 아무 메시지나 보내기
3. 대화방 번호 확인 + 시험 메시지: `$env:TELEGRAM_BOT_TOKEN = "토큰"; python main.py telegram`
4. 저장소 비밀값 등록 (값은 화면에 안 남게 직접 입력):
   `gh secret set TELEGRAM_BOT_TOKEN` / `gh secret set TELEGRAM_CHAT_ID`
   (또는 저장소 Settings → Secrets and variables → Actions → New repository secret)

### 채팅 명령 (답장 봇)
봇 채팅창에 `/status`(시장 상태) `/hold`(보유·손절가) `/coins`(대상 코인·신호까지 거리) `/paper`(가상 계좌) `/help`를
보내면 답장함. 한글 `상태`·`보유`·`코인`·`계좌`도 됨.
- `.github/workflows/bot.yml`이 새 메시지를 확인 → 5분마다로 예약했지만 GitHub이 자주 건너뛰어 답장은 보통 1시간 안팎, 길면 몇 시간 뒤에 옴 (상시 서버 없음)
- 답장 내용은 4시간마다 신호 점검이 미리 만들어 대시보드에 올리는 `bot.json`을 그대로 보냄
- 등록된 대화방(`TELEGRAM_CHAT_ID`)에서 온 메시지에만 답함

## 구조
| 파일 | 역할 |
|---|---|
| `cryptobt/data.py` | 바이낸스 일봉 다운로드 + 캐시 |
| `cryptobt/indicators.py` | SMA, EMA, RSI, MACD, 볼린저, ATR, 돈치안 |
| `cryptobt/strategies.py` | 전략 정의 (포지션 Series 반환) |
| `cryptobt/backtest.py` | 백테스트 엔진, 성과지표, 최적화 |
| `cryptobt/report.py` | 표 포맷, 차트 |

## 백테스트 가정
- t일 **종가**에 신호 결정 → t+1일 수익률부터 반영 (미래참조 방지)
- 포지션 변화량 × (수수료 + 슬리피지) 차감
- 연환산은 365일 기준, 무위험수익률 0

## 전략 추가
`strategies.py`에 `df -> 포지션 Series` 함수를 만들고 `STRATEGIES`에 등록하면
`run`/`compare`/`optimize` 모두에서 바로 사용할 수 있습니다.

> 백테스트 결과는 과거 데이터에 대한 시뮬레이션이며 미래 수익을 보장하지 않습니다.
