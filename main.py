"""크립토 전략 백테스트 CLI.

예시:
  python main.py list
  python main.py run --symbol BTCUSDT --strategy sma_cross --params fast=20 slow=100
  python main.py compare --symbol ETHUSDT --start 2020-01-01
  python main.py optimize --symbol BTCUSDT --strategy donchian_breakout
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from cryptobt import backtest, data, report, strategies

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def parse_params(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = float(v)
    return out


def cmd_list(_):
    for name, (_, defaults, grid) in strategies.STRATEGIES.items():
        print(f"- {name:20s} 기본값={defaults}")


def cmd_run(args):
    df = data.load(args.symbol, args.start, args.end, args.refresh)
    print(f"{args.symbol}: {df.index[0].date()} ~ {df.index[-1].date()} ({len(df)}일)\n")
    res = backtest.run_strategy(df, args.strategy, parse_params(args.params), args.fee, args.slippage)
    bench = backtest.run_strategy(df, "buy_and_hold", fee=args.fee, slippage=args.slippage)
    print(report.fmt_metrics([res, bench]).to_string())
    if len(res.trades):
        print(f"\n최근 거래 10건:")
        t = res.trades.tail(10).copy()
        t["return"] = (t["return"] * 100).round(2).astype(str) + "%"
        print(t.to_string(index=False))
    if not args.no_plot:
        path = report.plot(df, [res, bench], args.symbol, f"{args.symbol}_{args.strategy}.png")
        print(f"\n차트 저장: {path}")


def cmd_compare(args):
    df = data.load(args.symbol, args.start, args.end, args.refresh)
    print(f"{args.symbol}: {df.index[0].date()} ~ {df.index[-1].date()} ({len(df)}일)\n")
    results = [backtest.run_strategy(df, n, fee=args.fee, slippage=args.slippage)
               for n in strategies.STRATEGIES]
    results.sort(key=lambda r: -(r.metrics["Sharpe"] if pd.notna(r.metrics["Sharpe"]) else -99))
    print(report.fmt_metrics(results).T.to_string())
    if not args.no_plot:
        path = report.plot(df, results, args.symbol, f"{args.symbol}_compare.png")
        print(f"\n차트 저장: {path}")


def cmd_optimize(args):
    df = data.load(args.symbol, args.start, args.end, args.refresh)
    table = backtest.optimize(df, args.strategy, args.train_ratio, args.metric, args.top,
                              args.fee, args.slippage)
    split = table.attrs["split"]
    print(f"{args.symbol} / {args.strategy}")
    print(f"학습: {df.index[0].date()} ~ {split.date()}  |  검증: {split.date()} ~ {df.index[-1].date()}\n")
    print(table.round(3).to_string())
    print("\n※ 학습 구간 성과가 좋아도 검증 구간에서 크게 떨어지면 과최적화 신호입니다.")


def cmd_study(args):
    from cryptobt import study
    symbols = [s.upper() for s in args.symbols]
    print(f"검증 시작: {', '.join(symbols)} / {', '.join(args.intervals)}")
    detail, trades, extras = study.run_study(symbols, args.intervals, args.start, args.risk,
                                             args.fee, args.slippage, args.train_ratio, args.k,
                                             args.strategies)
    summary = study.summarize(detail, trades)
    path = study.write_report(summary, detail, extras, symbols, args.intervals,
                              args.risk, args.fee, args.slippage)
    show = summary.copy()
    show["판정"] = show.apply(study.verdict, axis=1)
    for c in ["승률", "수익코인비율", "중앙CAGR", "중앙MDD", "검증_수익코인비율"]:
        show[c] = (show[c] * 100).round(1)
    print(show.round(2).to_string(index=False))
    print(f"\n리포트: {path}")


def cmd_robust(args):
    from cryptobt import robust
    print("견고성 검증 시작 (③ 추세 꺾임 따라가기 + 큰 시간봉 추세)")
    out = robust.run_all(args.intervals)
    path = robust.write_report(out)
    print(out["filter_cmp"].round(3).to_string(index=False))
    print(f"\n리포트: {path}")


def cmd_portfolio(args):
    from cryptobt import portfolio_study
    print("포트폴리오 시뮬레이션 시작 (코인 13개, 하나의 계좌)")
    path = portfolio_study.run(args.interval)
    print(f"\n리포트: {path}")


def cmd_walkforward(args):
    from cryptobt import walkforward
    print("구간별 설정 고르기 검증 시작 (후보 12개 × 6개월 단위)")
    path = walkforward.run(args.interval)
    print(f"\n리포트: {path}")


def cmd_defense(args):
    from cryptobt import defense
    print("하락장 방어 시험 시작 (12개 설정 나눠 운용 × 방어 방식 7개)")
    path = defense.run(args.interval)
    print(f"\n리포트: {path}")


def cmd_signals(args):
    from cryptobt import signals
    print("신호 점검 시작 (최신 4시간봉까지 데이터 갱신 → 12개 설정 확인)")
    path = signals.run(site_dir=args.site)
    print(path.read_text(encoding="utf-8"))
    print(f"\n저장: {path}")


def cmd_shorts(args):
    from cryptobt import shorts
    print("하락장 숏 시험 (12개 설정 × 롱/숏 방식 비교)")
    path = shorts.run()
    print(f"\n리포트: {path}")


def cmd_pullback(args):
    from cryptobt import pullback
    print("지정가 분할 진입 시험 (12개 설정 × 진입 방식 7가지)")
    path = pullback.run()
    print(f"\n리포트: {path}")


def cmd_fib113(args):
    from cryptobt import fib113
    print("1.13 피보나치 반전 매수 시험")
    path = fib113.run()
    print(f"\n리포트: {path}")


def cmd_select(args):
    from cryptobt import select_study
    print("신호 고르기 시험 (강한 코인 우선 / 거래량 확인)")
    path = select_study.run_risk() if args.risk else select_study.run()
    print(f"\n리포트: {path}")


def cmd_reentry(args):
    from cryptobt import reentry
    print("하락장 중 조기 재진입 시험")
    path = reentry.run(ns=(10, 15, 20, 25, 30, 40), others=False, full=False) if args.robust else reentry.run()
    print(f"\n리포트: {path}")


def cmd_overheat(args):
    from cryptobt import overheat
    print("과열 경고 시험 (BTC가 평균보다 너무 높으면 덜 사기)")
    path = overheat.run()
    print(f"\n리포트: {path}")


def cmd_partial(args):
    from cryptobt import partial
    print("분할 청산 시험 (12개 설정 × 청산 방식 9가지)")
    path = partial.run()
    print(f"\n리포트: {path}")


def cmd_replay(args):
    from cryptobt import live
    print(f"과거 시점 재현 시험 (시점 {args.n}개 × 12개 설정 — 시점마다 1~2분)")
    path = live.replay(n=args.n)
    print(path.read_text(encoding="utf-8"))
    print(f"\n리포트: {path}")


def cmd_universe(args):
    from cryptobt import universe
    print("생존 편향 점검 (매달 거래대금 상위 코인, 상장 폐지 코인 포함)")
    path = universe.run()
    print(f"\n리포트: {path}")


def cmd_aoa(args):
    try:
        from cryptobt import aoa
    except ImportError:
        print("cryptobt/aoa.py 가 없습니다 (공개 저장소에는 포함하지 않음).")
        return
    aoa.run()


def cmd_telegram(args):
    from cryptobt.notify import setup_check
    setup_check()


def main(argv=None):
    p = argparse.ArgumentParser(description="바이낸스 일봉 크립토 전략 백테스트")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--symbol", default="BTCUSDT")
        sp.add_argument("--start", default="2018-01-01")
        sp.add_argument("--end", default=None)
        sp.add_argument("--fee", type=float, default=0.001, help="편도 수수료 (기본 0.1%%)")
        sp.add_argument("--slippage", type=float, default=0.0005, help="편도 슬리피지 (기본 0.05%%)")
        sp.add_argument("--refresh", action="store_true", help="캐시 무시하고 재다운로드")

    sub.add_parser("list", help="전략 목록").set_defaults(func=cmd_list)

    sp = sub.add_parser("run", help="단일 전략 백테스트")
    common(sp)
    sp.add_argument("--strategy", default="sma_cross")
    sp.add_argument("--params", nargs="*", help="예: fast=20 slow=60")
    sp.add_argument("--no-plot", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("compare", help="모든 전략 기본값 비교")
    common(sp)
    sp.add_argument("--no-plot", action="store_true")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("optimize", help="학습/검증 분할 그리드 서치")
    common(sp)
    sp.add_argument("--strategy", default="sma_cross")
    sp.add_argument("--train-ratio", type=float, default=0.7)
    sp.add_argument("--metric", default="Sharpe", choices=["Sharpe", "Sortino", "CAGR", "Calmar"])
    sp.add_argument("--top", type=int, default=10)
    sp.set_defaults(func=cmd_optimize)

    sp = sub.add_parser("study", help="학습 자료 기반 전략 다중 코인 검증 (손절·목표·1%% 위험)")
    sp.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"])
    sp.add_argument("--intervals", nargs="+", default=["4h", "1d"])
    sp.add_argument("--strategies", nargs="+", default=None, choices=["sweep", "ote", "breakout"])
    sp.add_argument("--start", default="2018-01-01")
    sp.add_argument("--risk", type=float, default=0.01, help="거래당 위험 비율 (기본 1%%)")
    sp.add_argument("--fee", type=float, default=0.001)
    sp.add_argument("--slippage", type=float, default=0.0005)
    sp.add_argument("--train-ratio", type=float, default=0.7)
    sp.add_argument("--k", type=int, default=5, help="스윙 판정에 쓰는 좌우 봉 수")
    sp.set_defaults(func=cmd_study)

    sp = sub.add_parser("robust", help="③ 전략 + 큰 시간봉 필터 견고성 검증")
    sp.add_argument("--intervals", nargs="+", default=["4h", "1d"])
    sp.set_defaults(func=cmd_robust)

    sp = sub.add_parser("portfolio", help="코인 13개를 하나의 계좌로 운용하는 포트폴리오 시뮬레이션")
    sp.add_argument("--interval", default="4h", choices=["4h", "1d"])
    sp.set_defaults(func=cmd_portfolio)

    sp = sub.add_parser("walkforward", help="과거 데이터로만 설정을 골라 다음 구간 성과를 보는 검증")
    sp.add_argument("--interval", default="4h", choices=["4h", "1d"])
    sp.set_defaults(func=cmd_walkforward)

    sp = sub.add_parser("defense", help="BTC 하락장 판단으로 신규 진입 중지·위험 축소 시험")
    sp.add_argument("--interval", default="4h", choices=["4h", "1d"])
    sp.set_defaults(func=cmd_defense)

    sp = sub.add_parser("signals", help="최종 운용안 기준 지금 보유할 코인·손절가·새 신호 (알림용)")
    sp.add_argument("--site", default=None, help="대시보드 웹페이지를 만들 폴더 (예: site)")
    sp.set_defaults(func=cmd_signals)

    sp = sub.add_parser("telegram", help="텔레그램 봇 연결 확인 (대화방 번호 찾기 + 시험 메시지)")
    sp.set_defaults(func=cmd_telegram)

    sp = sub.add_parser("shorts", help="BTC 하락장일 때 숏(하락 베팅) 추가 시험")
    sp.set_defaults(func=cmd_shorts)

    sp = sub.add_parser("pullback", help="돌파 후 되돌림 지정가·분할 진입 시험")
    sp.set_defaults(func=cmd_pullback)

    sp = sub.add_parser("partial", help="목표가 일부 매도·본전 손절 시험")
    sp.set_defaults(func=cmd_partial)

    sp = sub.add_parser("fib113", help="1.13 피보나치 반전 매수 시험 (시황 채널 개념)")
    sp.set_defaults(func=cmd_fib113)

    sp = sub.add_parser("select", help="신호 고르기 시험: 강한 코인 우선 / 거래량 확인")
    sp.add_argument("--risk", action="store_true", help="거래량 규칙에서 거래당 위험을 높여 비교")
    sp.set_defaults(func=cmd_select)

    sp = sub.add_parser("overheat", help="과열 경고 시험: BTC가 평균보다 너무 높으면 새로 사는 금액 줄이기")
    sp.set_defaults(func=cmd_overheat)

    sp = sub.add_parser("reentry", help="하락장 중 조기 재진입 시험 (100일선 전에 반등 확인 시 진입)")
    sp.add_argument("--robust", action="store_true", help="고점 돌파 일수만 10~40일로 바꿔 가며 확인")
    sp.set_defaults(func=cmd_reentry)

    sp = sub.add_parser("replay",help="과거 시점까지 데이터만 잘라 계산 → 전체 계산과 비교 (미래 정보 사용 확인)")
    sp.add_argument("--n", type=int, default=8)
    sp.set_defaults(func=cmd_replay)

    sp = sub.add_parser("universe", help="생존 편향 점검: 그때 기준 거래대금 상위 코인으로 운용 (폐지 코인 포함)")
    sp.set_defaults(func=cmd_universe)

    sp = sub.add_parser("aoa", help="워뇨띠(BitMEX aoa) 공개 거래내역 분석 (data/aoa 필요)")
    sp.set_defaults(func=cmd_aoa)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
