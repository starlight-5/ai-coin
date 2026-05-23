# -*- coding: utf-8 -*-
"""
업비트 SMC 자동매매 시스템 메인 엔트리 포인트 (main.py)

이 파일은 시스템의 심장이자 지휘소입니다.
환경 변수(.env)로부터 키를 읽어와 비동기 API 핸들러를 열고,
유동성과 안전성이 극대화된 대장주 비트코인(KRW-BTC) 단일 종목만을 타겟팅하여 매매 봇을 집중 배치합니다.

[핵심 시스템 구조]
1. [멀티 코인 집중 매매 모드]
   - 시장 유동성이 극대화된 5대장 코인(BTC, ETH, SOL, XRP, DOGE)을 동시 타겟팅하여 매매 기회(Scalability)를 폭발적으로 늘립니다.
2. [다중 봇 라이프사이클 매니저 (UpbitSymbolManager)]
   - 다수의 봇 생명 주기를 엄격히 관리하며 기동 시 AI 모델 가중치 파일(smc_ai_filter.json)을 로드하여 주입합니다.
   - 혹시 모드 전환 전 타 종목 포지션 보유 상태(IN_POSITION)였다면 강제 청산 방지 쉴드막으로 잔여 거래를 보호합니다.
3. [통합 실시간 웹소켓 배분]
   - 5개 코인의 실시간 체결 시세를 일괄 수신하는 통합 웹소켓 채널을 가동하고,
     데이터가 도달할 때마다 해당 봇의 process_ws_ticker를 비차단(Non-blocking)으로 트리거합니다.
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
        """30분마다 비트코인 봇의 작동 및 건강 상태를 체크하고 동기화 상태를 유지합니다."""
        while self._running:
            try:
                await asyncio.sleep(1800)  # 30분 (1800초) 대기
                if self._running:
                    logger.info("🕒 30분 주기 도달 ➔ 비트코인 단일 봇 상태 및 동기화 감시 개시")
                    await self._scan_and_update_symbols()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[Manager] 비트코인 모니터링 루프 중 예외 발생: {e}")
                await asyncio.sleep(60)

    async def _scan_and_update_symbols(self):
        """다중 우량 코인(5대장)을 타겟으로 고정하여 봇 인스턴스들을 유지 및 관리합니다."""
        try:
            # 타겟 코인 5대장 셋팅 (매매 횟수 극대화용)
            target_symbols = ["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-DOGE"]
            logger.info(f"🔥 [Manager] 매매 빈도 극대화를 위한 다중 코인 타겟팅 활성화 ➔ 대상: {target_symbols}")

            new_bots = {}

            # 타겟 리스트를 순회하며 봇 기동 여부 확인
            for target_symbol in target_symbols:
                if target_symbol in self.bots:
                    # 기존 가동되던 봇은 인스턴스 그대로 유지
                    new_bots[target_symbol] = self.bots.pop(target_symbol)
                else:
                    # 새로 봇 인스턴스를 생성하고 즉시 비동기 백그라운드 태스크 기동
                    bot = V1SmcBot(
                        symbol=target_symbol,
                        api_handler=self.api_handler,
                        webhook_url=self.webhook_url,
                        ai_model=self.ai_model
                    )
                    logger.info(f"🆕 [Manager] {target_symbol} 전용 SMC 봇 생성 및 초기 셋업 개시")
                    success = await bot.setup()
                    if success:
                        await bot.start()
                        new_bots[target_symbol] = bot
                    else:
                        logger.error(f"❌ [Manager] {target_symbol} 봇 초기 셋업 실패!")

            # 타겟 리스트에 없는 과거 코인 봇이 가동 중인 경우 강제종료 및 청산 유예 처리 (방어 쉴드)
            for symbol, old_bot in self.bots.items():
                if old_bot.state == "IN_POSITION":
                    logger.warning(f"🛡️ [Manager] {symbol} 종목은 현재 타겟에서 제외되었으나 포지션 보유 중이므로 안전을 위해 강제 종료를 유보하고 관망합니다.")
                    new_bots[symbol] = old_bot
                else:
                    logger.info(f"🍂 [Manager] {symbol} 타겟 제외 코인 정거 ➔ 봇 백그라운드 태스크 안전 종료 처리")
                    await old_bot.shutdown(reason="타겟 제외 집중 전환에 의한 정거")

            self.bots = new_bots
            logger.info(f"📊 [Manager] 현재 가동 중인 다중 SMC 봇 리스트: {list(self.bots.keys())}")

            # 실시간 웹소켓 구독 목록 변경 적용
            if self._running and self.api_handler._ws_running:
                await self.api_handler.update_ws_markets(list(self.bots.keys()))

        except Exception as e:
            logger.error(f"[Scanner] 다중 코인 봇 동기화 업데이트 중 예외 발생: {e}", exc_info=True)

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