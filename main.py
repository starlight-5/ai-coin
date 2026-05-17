# -*- coding: utf-8 -*-
"""
업비트 SMC 자동매매 시스템 메인 엔트리 포인트 (main.py)

이 파일은 시스템의 심장이자 지휘소입니다.
환경 변수(.env)로부터 키를 읽어와 비동기 API 핸들러를 열고, 
업비트 원화 마켓에서 가장 거래대금이 활발한 상위 5개 코인을 동적으로 스캔하여 매매 봇을 배치합니다.

[핵심 시스템 구조]
1. [동적 코인 스캐너]
   - 30분마다 업비트 원화 마켓의 모든 코인의 24시간 누적 거래대금을 실시간 쿼리하여, 
     유동성이 가장 높고 거래가 활발한 상위 5종 코인을 선발합니다.
2. [다중 봇 라이프사이클 매니저 (UpbitSymbolManager)]
   - 새로이 선발된 상위 5종 중 기존에 이미 매수 포지션을 쥐고 있는 봇(IN_POSITION)이 있다면 
     강제 탈락을 유보하고 안전하게 포지션을 보존(스위칭 방어)합니다.
   - 포지션이 없는 대기 상태(MONITORING 등)의 봇 중 거래대금 순위에서 밀려난 코인은 안전하게 종료하고, 
     새로운 상위권 코인을 대상으로 봇 인스턴스를 동적 생성합니다.
3. [통합 실시간 웹소켓 배분]
   - 5종 코인의 실시간 시세를 일괄 수신하는 통합 웹소켓 채널을 가동하고, 
     데이터가 도달할 때마다 해당 코인 봇의 process_ws_ticker를 비차단(Non-blocking)으로 트리거합니다.
"""

import os
import sys
import asyncio
import logging
from typing import Dict, List, Optional
from dotenv import load_dotenv

# 로깅 설정 (초보자분들도 보기 편하게 콘솔 포맷 지정)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("AI-COIN-MAIN")

# 의존성 모듈 로드
from core.api_handler import UpbitApiHandler
from strategy.v1_smc.logic import V1SmcBot

# 프로젝트 루트의 .env 환경설정 파일 동기화
load_dotenv()

class UpbitSymbolManager:
    """
    거래대금 상위 코인을 동적으로 스캔하고 다중 봇의 수명 주기를 제어하며
    통합 웹소켓 이벤트를 분배하는 시스템 지휘 클래스입니다.
    """

    def __init__(self, access_key: str, secret_key: str, webhook_url: Optional[str] = None):
        """
        SymbolManager 인스턴스를 초기화합니다.
        """
        self.access_key = access_key
        self.secret_key = secret_key
        self.webhook_url = webhook_url

        # API 파사드 핸들러 초기화
        self.api_handler = UpbitApiHandler(access_key, secret_key)
        
        # 활성화되어 돌아가고 있는 코인별 봇 딕셔너리 (Key: "KRW-BTC", Value: V1SmcBot 인스턴스)
        self.bots: Dict[str, V1SmcBot] = {}
        
        # AI 모델 로드
        self.ai_model = None
        try:
            import xgboost as xgb
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, "ai", "smc_ai_filter.json")
            if os.path.exists(model_path):
                self.ai_model = xgb.Booster()
                self.ai_model.load_model(model_path)
                logger.info(f"🤖 [Manager] 가상자산 전용 XGBoost AI 필터 가중치 로드 완료: {model_path}")
            else:
                logger.warning(f"⚠️ [Manager] AI 가중치 파일이 존재하지 않아 필터 없이 기본 SMC 타점으로 진입합니다: {model_path}")
        except ImportError:
            logger.warning("⚠️ [Manager] xgboost 라이브러리가 미설치되어 AI 필터 없이 기본 SMC 타점으로 가동합니다.")
        except Exception as e:
            logger.error(f"❌ [Manager] AI 모델 로드 중 예외 발생: {e}")
        
        # 비동기 제어 태스크 레퍼런스
        self._scanner_task: Optional[asyncio.Task] = None
        self._ws_task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self):
        """시스템을 구동합니다. 최초 코인 스캔을 시작하고 실시간 모니터링을 개시합니다."""
        self._running = True
        logger.info("=== 업비트 SMC 자동매매 매니저 기동 시작 ===")

        # 1. 초기 1회 코인 즉시 스캔 및 봇 가동
        await self._scan_and_update_symbols()

        # 2. 실시간 통합 웹소켓 연결 리스너 백그라운드 구동
        current_markets = list(self.bots.keys())
        self._ws_task = asyncio.create_task(
            self.api_handler.connect_and_listen_ws(
                markets=current_markets,
                callback=self._websocket_callback
            )
        )

        # 3. 30분 주기 동적 코인 스캔 및 매매 코인 스위칭 루프 가동
        self._scanner_task = asyncio.create_task(self._scan_loop())
        logger.info("=== 시스템 모든 모듈 백그라운드 동기화 가동 성공 ===")

    async def _scan_loop(self):
        """30분마다 동적으로 거래대금 상위 5종 코인을 검색하여 교체 제어합니다."""
        while self._running:
            try:
                await asyncio.sleep(1800)  # 30분 (1800초) 대기
                if self._running:
                    logger.info("🕒 30분 주기 도달 ➔ 원화 마켓 거래대금 상위 코인 갱신 스캔 시작")
                    await self._scan_and_update_symbols()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[Manager] 코인 스캔 루프 중 예외 발생: {e}")
                await asyncio.sleep(60)

    async def _scan_and_update_symbols(self):
        """업비트 원화 마켓의 모든 종목 중 24시간 거래대금 상위 5종을 스캔하여 봇들을 동적 교체합니다."""
        try:
            # 1단계: 전체 마켓 정보 가져오기
            all_markets = await self.api_handler.api.get_market_all()
            if "error" in all_markets:
                logger.error(f"[Scanner] 전체 마켓 목록 조회 실패: {all_markets}")
                return

            # 원화(KRW) 마켓 종목 코드만 발라내기
            krw_symbols = [m["market"] for m in all_markets if m["market"].startswith("KRW-")]
            if not krw_symbols:
                return

            # 2단계: 전체 원화 코인의 실시간 Ticker 조회 (24시간 누적 거래대금 기준 정렬용)
            tickers = await self.api_handler.api.get_ticker(krw_symbols)
            if "error" in tickers:
                logger.error(f"[Scanner] Ticker 조회 실패: {tickers}")
                return

            # 24시간 거래대금(acc_trade_price_24h) 기준 내림차순 정렬
            sorted_tickers = sorted(
                tickers,
                key=lambda x: float(x.get("acc_trade_price_24h", 0.0)),
                reverse=True
            )

            # 상위 5개 코인 선정
            top_5_symbols = [t["market"] for t in sorted_tickers[:5]]
            logger.info(f"🔥 [Scanner] 실시간 거래대금 상위 5개 종목 선정: {top_5_symbols}")

            # 3단계: 안전한 봇 인스턴스 전환(스위칭) 제어
            new_bots = {}

            # 기존 가동 중인 봇과 신규 스캔된 5종 대조
            for symbol in top_5_symbols:
                if symbol in self.bots:
                    # 기존에 돌던 코인은 인스턴스를 유지
                    new_bots[symbol] = self.bots.pop(symbol)
                else:
                    # 새로 진입한 코인은 봇 인스턴스 신규 생성 및 즉시 기동
                    bot = V1SmcBot(symbol=symbol, api_handler=self.api_handler, webhook_url=self.webhook_url, ai_model=self.ai_model)
                    logger.info(f"🆕 [Manager] {symbol} 종목이 상위권에 진입 ➔ 신규 SMC 봇 생성 및 초기 셋업 시작")
                    success = await bot.setup()
                    if success:
                        await bot.start()
                        new_bots[symbol] = bot
                    else:
                        logger.error(f"❌ [Manager] {symbol} 봇 셋업 실패로 제외 처리합니다.")

            # 순위에서 밀려 탈락한 기존 봇들의 안전 조치
            for symbol, old_bot in self.bots.items():
                if old_bot.state == "IN_POSITION":
                    # 매우 중요: 순위에서 밀렸더라도 현재 포지션을 쥐고 롱 매매 중이라면 강제 청산 방지를 위해 유지!
                    logger.warning(f"🛡️ [Manager] {symbol} 코인은 거래대금 5위권에서 제외되었으나 포지션 보유 중(IN_POSITION)이므로 안전을 위해 강제 종료를 유보하고 관망을 지속합니다.")
                    new_bots[symbol] = old_bot
                else:
                    # 대기 상태 등 포지션이 없다면 안전하게 백그라운드 감시 루프를 끄고 봇 인스턴스 정거(Shutdown)
                    logger.info(f"🍂 [Manager] {symbol} 코인은 거래대금 저하로 탈락 ➔ 봇 백그라운드 태스크 안전 종료 처리")
                    await old_bot.shutdown(reason="거래대금 순위 하락에 의한 정거")

            self.bots = new_bots
            logger.info(f"📊 [Manager] 현재 가동 중인 다중 SMC 봇 리스트: {list(self.bots.keys())}")

            # 4단계: 실시간 웹소켓 구독 목록 변경 적용 (동적으로 업비트에 새 구독 패킷 전송 유도)
            if self._running and self.api_handler._ws_running:
                await self.api_handler.update_ws_markets(list(self.bots.keys()))

        except Exception as e:
            logger.error(f"[Scanner] 코인 스캔 및 스위칭 업데이트 중 예외 발생: {e}", exc_info=True)

    async def _websocket_callback(self, data: dict):
        """
        통합 웹소켓 리스너로부터 수신된 실시간 가격 이벤트를 일치하는 종목의 매매 봇 비동기 큐로 배분합니다.
        """
        try:
            market = data.get("code")  # 업비트 웹소켓 응답의 마켓 필드명은 'code'임
            if market and market in self.bots:
                bot = self.bots[market]
                # 각 종목별 봇의 비동기 체결가 처리 트리거 (비차단)
                asyncio.create_task(bot.process_ws_ticker(data))
        except Exception as e:
            logger.error(f"[Manager] 웹소켓 이벤트 배분 처리 오류: {e}")

    async def shutdown(self):
        """시스템을 중지하고 모든 구동 중인 봇의 매수 포지션을 전량 청산한 뒤 종료합니다."""
        self._running = False
        logger.warning("🚨 [Manager] 시스템 전체 중단 요청 접수! 보유 포지션 안전 청산 및 커넥션 해제 개시...")

        # 1. 30분 스캔 루프 태스크 취소
        if self._scanner_task and not self._scanner_task.done():
            self._scanner_task.cancel()

        # 2. 모든 봇 개별 강제 정지 및 보유 물량 전량 시장가 즉시 청산 매도
        for symbol, bot in list(self.bots.items()):
            await bot.shutdown(reason="시스템 전체 강제 정지")

        # 3. 실시간 웹소켓 수신기 정거 및 커넥션 안전 닫기
        await self.api_handler.shutdown()
        logger.warning("🚨 [Manager] 전체 시스템 모든 자원 해제 및 청산 완료. 안전 종료되었습니다.")


async def main():
    """메인 시스템 진입 비동기 실행 함수입니다."""
    # .env 보안 설정값 검출
    access_key = os.getenv("UPBIT_ACCESS_KEY", "").strip()
    secret_key = os.getenv("UPBIT_SECRET_KEY", "").strip()
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()

    if not access_key or not secret_key:
        logger.critical(
            "🚨 [환경변수 누락] .env 파일에 UPBIT_ACCESS_KEY 및 UPBIT_SECRET_KEY 설정이 되어있지 않습니다!\n"
            "   정상 구동을 위해 반드시 키 설정을 마친 뒤 다시 실행해 주세요."
        )
        return

    # 다중 봇 지휘 매니저 기동
    manager = UpbitSymbolManager(access_key, secret_key, webhook_url if webhook_url else None)
    
    try:
        await manager.start()
        
        # 24시간 연중무휴 봇의 상태를 영구 대기 루프로 유지 (비동기 무한 루프)
        while True:
            await asyncio.sleep(3600)  # 1시간 단위 이벤트 유지
            
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.warning("⌨️ 키보드 중단(Ctrl+C) 또는 시그널을 감지했습니다. 종료를 진행합니다.")
    except Exception as e:
        logger.error(f"💥 메인 비동기 루프 예외 발생으로 시스템 중단: {e}", exc_info=True)
    finally:
        # 종료 전 모든 보유 코인을 전량 시장가 매도하여 안전 원금 확보
        await manager.shutdown()

if __name__ == "__main__":
    # 비동기 asyncio 이벤트 루프 가동
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("프로그램이 완전히 종료되었습니다.")