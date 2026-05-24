# -*- coding: utf-8 -*-
"""
SMC(Smart Money Concept) 전략 기반 가상자산(코인) 비동기 자동매매 엔진

이 엔진은 업비트 24시간 연중무휴 가상자산 마켓에 최적화된 상태 머신 기반 매매 파이프라인입니다.
초보자분들을 위해 각 연산 흐름과 상태 머신 변환 과정에 아주 친절한 한국어 주석을 작성했습니다.

[상태 전이 흐름 및 타점 분석 프로세스]
1. [MONITORING] 
   - 5분 주기 루프를 통해 5분봉 120개 데이터를 조회하여 상승 POI(FVG 및 OB 지지 구역)를 감지합니다.
   - 실시간 가격이 이 상승 POI 구역의 상단 이하로 터치하면 활성화 후 [STANDBY] 단계로 전이합니다.
2. [STANDBY]
   - 정밀 진입 타점을 잡기 위해 1분봉 데이터 20개를 수집합니다.
   - 1분봉 기준 신규 상승 FVG 갭 구역이 감지되고, 현재가가 이 갭 구역 내에 지지받는 형세일 때 즉시 롱 진입(매수)합니다.
   - 2% 리스크 기준을 만족하고 업비트 최소 주문 금액(5,000원) 이상일 때 **시장가 매수** 주문을 실행합니다.
   - 체결 완료 시 평단가와 수량을 확인하여 TP1(RR 2.0), TP2(이전 고점/FVG 저항/RR 4.0), SL(구조적 스윙 로우)을 설정하고 [IN_POSITION] 전이합니다.
3. [IN_POSITION]
   - 손절(SL) 터치 시 ➔ **즉시 전량 시장가 매도(손절)** ➔ [COOLDOWN] 전이
   - 1차 목표(TP1) 도달 시 ➔ **보유량 50% 분할 익절** 및 **손절가를 진입가(Breakeven)로 강제 트레일링**
   - 2차 목표(TP2) 도달 시 ➔ **잔여 수량 전량 시장가 매도(익절)** ➔ [COOLDOWN] 전이
4. [COOLDOWN]
   - 노이즈 회피를 위해 청산 후 120초 동안 거래 유예 대기를 가진 뒤 [MONITORING] 단계로 복귀합니다.
5. [SHUTDOWN (킬 스위치)]
   - 자산 실시간 스냅샷 기준 누적 손실율이 -5%를 초과할 경우, 보유 포지션 즉시 전량 매도 후 모든 신규 매매를 영구 정지합니다.
"""

import asyncio
import logging
import time
import math
from typing import Dict, Any, List, Optional
import pandas as pd

from core.api_handler import UpbitApiHandler
from strategy.v1_smc.state import BotState, DailyStats, PositionInfo
from strategy.v1_smc.params import (
    DAILY_DRAWDOWN_LIMIT, TRADE_RISK_RATIO, ATR_PERIOD,
    KILL_SWITCH_CHECK_INTERVAL_SEC,
    POI_CANDLE_COUNT, ENTRY_CANDLE_COUNT,
    TP1_CLOSE_RATIO, BUY_SIDE, SELL_SIDE,
    AI_PROB_THRESHOLD, COLLECT_DATA_MODE,
)
from strategy.v1_smc.poi_detector import (
    detect_fvg, detect_ob, is_price_in_poi, calculate_atr
)
from strategy.v1_smc.sl_tp_calculator import calc_qty, calc_tp1, calc_tp2, calc_sl_price
from utils.discord import send_discord_message

logger = logging.getLogger(__name__)

class V1SmcBot:
    """
    SMC 가상자산 24시간 비동기 자동매매 봇 클래스입니다.
    """

    def __init__(self, symbol: str, api_handler: UpbitApiHandler, webhook_url: Optional[str] = None, ai_model: Optional[Any] = None):
        """
        봇 인스턴스를 초기화합니다.
        
        Args:
            symbol (str): 거래 대상 코인 마켓 코드 (예: "KRW-BTC")
            api_handler (UpbitApiHandler): 통합 비동기 API 핸들러 인스턴스
            webhook_url (str): 디스코드 실시간 알림용 웹훅 URL
            ai_model (Any): xgboost 기반 로드 완료된 AI 학습 모델
        """
        self.symbol = symbol
        self._api = api_handler
        self.webhook_url = webhook_url
        self._ai_model = ai_model

        # 봇 현재 상태 및 일일 실적
        self._state = BotState.IDLE
        self._daily = DailyStats()
        self._pos = PositionInfo(symbol=symbol)

        # POI 차트 캐시
        self._poi_zones: List[Dict[str, Any]] = []
        self._active_poi: Optional[Dict[str, Any]] = None
        self._candles_poi: List[Dict[str, Any]] = []

        # 진입용 1분봉 차트 캐시
        self._candles_entry: List[Dict[str, Any]] = []

        # 비동기 구동 제어 플래그
        self._running = False
        self._is_ordering = False
        self._cooldown_end_time = 0.0

        # 백그라운드 태스크 레퍼런스
        self._tasks: List[asyncio.Task] = []

    @property
    def state(self) -> str:
        return self._state.value

    # ==========================================
    # [라이프사이클 매니지먼트]
    # ==========================================
    async def setup(self) -> bool:
        """봇 가동 전 초기 예수금 스냅샷 및 5분봉 POI를 설정합니다."""
        logger.info(f"[{self.symbol}] 봇 초기화 셋업을 가동합니다.")
        try:
            # 1단계: 계좌의 현재 원화 및 코인 총 평가자산 스냅샷 확보 (킬 스위치 모니터링 기준값)
            total_capital = await self._api.get_total_capital()
            self._daily.starting_balance = total_capital
            self._daily.current_balance = total_capital
            
            logger.info(f"[{self.symbol}] 초기 계좌 평가자산 스냅샷: {total_capital:,.0f} KRW")
            await send_discord_message(
                self.webhook_url,
                f"🟢 **[{self.symbol}] SMC 자동매매 봇 기동 완료**\n"
                f"- 초기 평가 자금: `{total_capital:,.0f} KRW`\n"
                f"- 리스크 룰: 거래당 `2%` 리스크 한도 설정"
            )

            # 2단계: 초기 5분봉 POI 관심구역 즉시 계산하여 세팅
            await self._stage1_setup_poi()
            
            self._state = BotState.MONITORING
            self._running = True
            return True
        except Exception as e:
            logger.error(f"[{self.symbol}] 봇 셋업 실패: {e}", exc_info=True)
            return False

    async def start(self):
        """봇의 백그라운드 스케줄러 태스크들을 시작합니다."""
        if not self._running:
            success = await self.setup()
            if not success:
                return

        # 1. 킬 스위치 감시 루프
        self._tasks.append(asyncio.create_task(self._kill_switch_loop()))
        # 2. 5분 주기 5분봉 POI 구역 자동 갱신 루프
        self._tasks.append(asyncio.create_task(self._poi_update_loop()))
        
        logger.info(f"[{self.symbol}] 24시간 백그라운드 감시 루프 기동 완료.")

    async def shutdown(self, reason: str = "사용자 지시"):
        """봇을 정지하고 포지션이 있을 경우 즉시 전량 청산(매도)합니다."""
        logger.warning(f"⚠️ [{self.symbol}] 봇 종료 프로세스 진입 ➔ 사유: {reason}")
        self._running = False
        
        # 보유 포지션이 있는 상태에서 긴급 정지 시 즉시 전량 시장가 매도 청산
        if self._state == BotState.IN_POSITION:
            logger.warning(f"[{self.symbol}] 포지션 보유 중 정지 감지 ➔ 긴급 시장가 전량 청산 매도 실행")
            await self._market_sell_all(reason=f"긴급 정지 ({reason})")

        self._state = BotState.SHUTDOWN

        # 백그라운드 태스크 안전 취소
        for task in self._tasks:
            if not task.done():
                task.cancel()
        
        logger.warning(f"🔴 [{self.symbol}] 봇 정지 완료.")
        await send_discord_message(
            self.webhook_url,
            f"🔴 **[{self.symbol}] SMC 봇 가동 중단 완료**\n- 사유: `{reason}`"
        )

    # ==========================================
    # [백그라운드 스케줄러 루프]
    # ==========================================
    async def _poi_update_loop(self):
        """[5분봉 POI 자동 갱신 루프] MONITORING 상태일 때만 5분마다 POI 관심 구간을 갱신합니다."""
        while self._running:
            try:
                await asyncio.sleep(300) # 5분 대기
                if self._state == BotState.MONITORING:
                    logger.info(f"[{self.symbol}] 5분 주기 도달 ➔ 5분봉 POI 관심구역 최신화 진행")
                    await self._stage1_setup_poi()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[{self.symbol}] POI 갱신 루프 에러: {e}")
                await asyncio.sleep(30)

    async def _kill_switch_loop(self):
        """[킬 스위치 감시 루프] 계좌의 실시간 누적 평가 자산을 감시하여 손실 한도 초과 시 즉시 셧다운합니다."""
        while self._running:
            try:
                await asyncio.sleep(KILL_SWITCH_CHECK_INTERVAL_SEC)
                if self._state == BotState.SHUTDOWN:
                    break

                # 실시간 계좌 전체 평가금 갱신
                current_total = await self._api.get_total_capital()
                self._daily.current_balance = current_total

                drawdown = self._daily.drawdown_ratio
                logger.info(f"[{self.symbol}] [자산 평가 감시] 누적 손익율: {drawdown:.2%} (현재 평가자산: {current_total:,.0f} KRW)")

                # 누적 손실율이 일일 임계치(-5%)를 뚫고 내려가면 킬 스위치 가동
                if drawdown <= DAILY_DRAWDOWN_LIMIT:
                    logger.critical(f"🚨🚨 [{self.symbol}] 일일 최대 허용 손실율 도달!! 킬 스위치 발동 ➔ 누적 손익율: {drawdown:.2%}")
                    await send_discord_message(
                        self.webhook_url,
                        f"🚨 **[{self.symbol}] 긴급 킬 스위치(Kill-Switch) 발동!**\n"
                        f"- 누적 자산 변동율: `{drawdown:.2%}`\n"
                        f"- 조치: 보유 코인 즉시 전량 시장가 매도 청산 및 시스템 영구 셧다운"
                    )
                    await self.shutdown(reason="킬 스위치 강제 셧다운")
                    break

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[{self.symbol}] 킬스위치 감시 중 예외 발생: {e}")

    # ==========================================
    # [실시간 틱 처리 및 상태 머신 파이프라인]
    # ==========================================
    async def process_ws_ticker(self, ticker: dict):
        """
        실시간 웹소켓 체결가 수신 시 트리거되는 봇의 실시간 매매 심장부입니다.
        
        Args:
            ticker (dict): 실시간 호가/체결 데이터
        """
        if not self._running or self._state in [BotState.IDLE, BotState.SHUTDOWN]:
            return

        try:
            # 업비트 실시간 체결가 추출 (trade_price)
            current_price = float(ticker.get("trade_price", 0.0))
            if current_price <= 0:
                return

            # 실시간 가격 기준 SMC 연산 가동
            await self.run_pipeline(current_price)

        except Exception as e:
            logger.error(f"[{self.symbol}] 실시간 틱 처리 중 예외 발생: {e}", exc_info=True)

    async def run_pipeline(self, current_price: float):
        """
        현재 봇 상태에 부합하는 기술적 분석 및 타점 판단 파이프라인 연산을 수행합니다.
        """
        # 1. [MONITORING] 5분봉 POI 지지구역 진입 감시
        if self._state == BotState.MONITORING:
            await self._state_monitoring(current_price)

        # 2. [STANDBY] 1분봉 정밀 진입 신호 감시 및 시장가 매수 실행
        elif self._state == BotState.STANDBY:
            await self._state_standby(current_price)

        # 3. [IN_POSITION] 포지션 보유 중 실시간 익절/손절 감시
        elif self._state == BotState.IN_POSITION:
            await self._state_in_position(current_price)

        # 4. [COOLDOWN] 청산 완료 후 휩소 예방 쿨다운 대기 처리
        elif self._state == BotState.COOLDOWN:
            await self._state_cooldown()

    # ==========================================
    # [상태별 정밀 연산 상세 프로세스]
    # ==========================================
    async def _stage1_setup_poi(self):
        """[MONITORING용] 5분봉 120개 조회 후 SMC Bullish POI 관심구역을 탐지하여 목록을 세팅합니다."""
        # 5분봉 캔들 조회
        self._candles_poi = await self._api.get_candles(self.symbol, timeframe_min=5, count=POI_CANDLE_COUNT)
        if not self._candles_poi:
            return

        atr = calculate_atr(self._candles_poi, period=ATR_PERIOD)
        fvg_zones = detect_fvg(self._candles_poi, atr=atr)
        ob_zones = detect_ob(self._candles_poi, fvg_zones=fvg_zones)

        # 롱(매수) 진입만을 추종하기 위해 Bullish FVG와 Bullish OB만 POI(관심구역)로 추출
        self._poi_zones = [z for z in (fvg_zones + ob_zones) if z["type"] == "bullish"]
        
        # 인지 강화를 위해 가격이 높은 순으로 지지 레벨 정렬
        self._poi_zones = sorted(self._poi_zones, key=lambda z: z["top"], reverse=True)
        
        logger.info(
            f"[{self.symbol}] 5분봉 POI 관심구역 분석 완료 ➔ "
            f"감지된 Bullish POI 수: {len(self._poi_zones)}개"
        )

    async def _state_monitoring(self, current_price: float):
        """[MONITORING 상태] 실시간 가격이 5분봉 Bullish POI 구간 상단선 안으로 들어오는지 감시합니다."""
        if not self._poi_zones:
            return

        # 현재가 기준으로 터치한 POI가 있는지 체크
        touched_zone = is_price_in_poi(current_price, self._poi_zones)
        if touched_zone:
            self._active_poi = touched_zone
            self._state = BotState.STANDBY
            
            logger.info(
                f"🎯 [{self.symbol}] 5분봉 POI 지지 영역 진입 성공! STANDBY 상태 전이 ➔ "
                f"터치 가격: {current_price:,.0f}원 | POI 종류: {touched_zone['type_label']} (상단: {touched_zone['top']:,.0f}원)"
            )
            await send_discord_message(
                self.webhook_url,
                f"🎯 **[{self.symbol}] 5분봉 지지 POI 구역 터치 감지!**\n"
                f"- 현재가: `{current_price:,.0f}원`\n"
                f"- 활성화된 POI: `{touched_zone['type_label']}` (구간: {touched_zone['bottom']:,.0f}원 ~ {touched_zone['top']:,.0f}원)\n"
                f"- 조치: `STANDBY`로 전환하고 1분봉 정밀 매수 타점 탐색 개시"
            )

    async def _state_standby(self, current_price: float):
        """[STANDBY 상태] 1분봉 CHoCH(구조 전환) 감지 시 즉시 시장가 매수를 가동합니다.

        [변경 — 1분봉 FVG → CHoCH]
        기존: 1분봉 FVG가 형성된 후 가격이 그 FVG 안에 들어와야 진입 (2단계)
        변경: 최근 10개 1분봉의 최고점을 가격이 상향 돌파하면 즉시 진입 (1단계)
        → 진입 빈도 대폭 상승, SMC 반등 확인 원칙은 유지
        """
        if self._is_ordering:
            return

        # 가격이 5분봉 POI 구간을 벗어났다면 MONITORING 복귀 (백테스트와 동일 기준)
        if self._active_poi:
            # ① 위로 1% 이상 돌파 → 눌림목 아님, 이미 반등 완료
            if current_price > self._active_poi["top"] * 1.01:
                logger.warning(f"[{self.symbol}] 가격이 POI 상단선 위로 1% 이상 돌파 ➔ 눌림목 소멸, MONITORING 복귀")
                self._state = BotState.MONITORING
                self._active_poi = None
                return
            # ② 아래로 1.5% 이상 이탈 → 지지 실패
            if current_price < self._active_poi["bottom"] * 0.985:
                logger.warning(f"[{self.symbol}] 가격이 POI 하단선 이하로 과도 이탈 ➔ 지지 실패로 보아 MONITORING 복귀")
                self._state = BotState.MONITORING
                self._active_poi = None
                return

        # ─── HTF(15분봉) 추세 필터: 역추세 롱 칼날잡기 원천 차단 ───
        # 15분봉 EMA50 위에 현재가가 있을 때만 진입 허용 (대세 상승 확인)
        if not self._is_uptrend():
            logger.info(
                f"[{self.symbol}] HTF 추세 필터 차단 ➔ 현재가가 15분봉 EMA50 아래. 역추세 롱 진입 거부하고 MONITORING 복귀."
            )
            self._state = BotState.MONITORING
            self._active_poi = None
            return

        # 1분봉 캔들 조회
        self._candles_entry = await self._api.get_candles(self.symbol, timeframe_min=1, count=ENTRY_CANDLE_COUNT)
        if not self._candles_entry:
            return

        # [진입 조건]: 1분봉 CHoCH(구조 전환) — 최근 10봉 고점을 현재가가 상향 돌파
        if not self._detect_choch_1m(self._candles_entry, current_price):
            return

        logger.info(f"⚡ [{self.symbol}] 1분봉 CHoCH(구조 전환) 감지! 직전 고점 돌파 확인 → 즉시 시장가 매수 주문 집행 시작.")
        self._is_ordering = True

        # 1단계: 구조적 스윙 로우 기반 손절가(SL) 산출
        sl_price = calc_sl_price(self._candles_entry, direction="long")
        if not sl_price or sl_price >= current_price:
            # 안전 장치: 손절가가 현재가와 같거나 큰 오류 방지를 위해 강제로 현재가 대비 1.5% 하단으로 fallback 설정
            sl_price = current_price * 0.985

        # 최소 변동폭(Risk 거리가 0.8% 이상이어야 거래 손익비 성립) — 백테스트와 동일: 미달 시 진입 거부
        risk_percent = (current_price - sl_price) / current_price
        if risk_percent < 0.008:
            logger.warning(f"[{self.symbol}] 리스크 거리({risk_percent:.2%}) 0.8% 미달 ➔ 손익비 불성립, 진입 거부")
            self._is_ordering = False
            return

        # [AI 하이브리드 필터 연산 및 판정]
        features = self._calculate_ai_features(current_price, sl_price)

        # AI 승률 예측 모델이 로드되어 있는 경우 예측 판정
        if self._ai_model is not None:
            import pandas as pd
            feature_cols = ["entry_hour", "atr_5m", "rsi_5m", "bb_percent_b_5m", "fvg_size_ratio", "mfi_5m"]
            input_df = pd.DataFrame([[features[c] for c in feature_cols]], columns=feature_cols)

            try:
                if hasattr(self._ai_model, "predict_proba"):
                    prob = float(self._ai_model.predict_proba(input_df)[0][1])
                else:
                    import xgboost as xgb
                    dtrain = xgb.DMatrix(input_df)
                    prob = float(self._ai_model.predict(dtrain)[0])

                logger.info(f"🤖 [{self.symbol}] AI 필터 성공 예측 확률: {prob:.2%}")

                # 성공 확률이 설정된 임계치(기본값 55%)보다 작다면 차단 판정
                if prob < AI_PROB_THRESHOLD:
                    # 만약 데이터 수집 모드(COLLECT_DATA_MODE)가 활성화되어 있지 않다면 진입을 무산시킵니다.
                    if not COLLECT_DATA_MODE:
                        logger.warning(f"⛔ [{self.symbol}] AI 필터 차단: 예측 성공률({prob:.2%})이 진입 한도({AI_PROB_THRESHOLD:.2%})에 못 미칩니다. 진입 스킵.")
                        await send_discord_message(
                            self.webhook_url,
                            f"⛔ **[{self.symbol}] SMC 진입 차단 (AI 필터 스킵)**\n"
                            f"- 현재가: `{current_price:,.0f}원` | 예측 성공률: `{prob:.2%}` (기준: `{AI_PROB_THRESHOLD:.2%}`)\n"
                            f"- 판단: 휩소 가능성 우려 ➔ 거래 차단 완료"
                        )
                        self._is_ordering = False
                        self._state = BotState.MONITORING
                        self._active_poi = None
                        return
                    else:
                        logger.info(f"📝 [{self.symbol}] [AI 데이터 수집 모드 우회] 성공률이 낮지만 데이터 수집을 위해 진입을 단행합니다. (확률: {prob:.2%})")
            except Exception as e:
                logger.error(f"[{self.symbol}] AI 필터 예측 연산 중 예외 발생 (건너뜀): {e}")

        # 2단계: 실시간 계좌 총자산에 의거한 2% 리스크 수량 산출
        total_capital = await self._api.get_total_capital()
        buy_qty = calc_qty(total_capital, TRADE_RISK_RATIO, current_price, sl_price)

        if buy_qty <= 0.0:
            logger.warning(f"[{self.symbol}] 리스크 계산에 기반한 매수 수량이 0이므로 매매를 건너뜁니다.")
            self._is_ordering = False
            self._state = BotState.MONITORING
            self._active_poi = None
            return

        # 3단계: 업비트 시장가 매수 주문 전송 (ord_type='price' ➔ 매수 총 원화 금액 전달)
        buy_budget = buy_qty * current_price
        order_res = await self._api.place_order(
            market=self.symbol,
            side=BUY_SIDE,
            qty=0.0,  # 시장가 매수는 금액만 기입
            price=buy_budget,
            ord_type="price"
        )

        if "error" in order_res:
            logger.error(f"[{self.symbol}] 시장가 매수 주문 접수 실패: {order_res}")
            self._is_ordering = False
            self._state = BotState.MONITORING
            self._active_poi = None
            return

        uuid_str = order_res.get("uuid", "")
        logger.info(f"[{self.symbol}] 시장가 매수 접수 성공 ➔ UUID: {uuid_str}. 주문 체결 동기화 대기...")

        # 시장가 주문 체결 스냅샷 대기 (체결 잔고 동기화를 위해 2.5초 대기)
        await asyncio.sleep(2.5)

        # 4단계: 체결 완료된 계좌 평단가 및 취득 수량 동기화
        actual_qty = await self._api.get_balance(self.symbol.split("-")[1])
        if actual_qty <= 0.0:
            # 재조회 시도
            await asyncio.sleep(1.5)
            actual_qty = await self._api.get_balance(self.symbol.split("-")[1])

        if actual_qty <= 0.0:
            logger.error(f"[{self.symbol}] 주문 체결 후 실제 자산 수량이 확인되지 않습니다. 파이프라인 정지 후 복귀.")
            self._is_ordering = False
            self._state = BotState.MONITORING
            self._active_poi = None
            return

        # 실제 계좌 평단 조회
        accounts = await self._api.api.get_accounts()
        avg_entry_price = current_price
        for acc in accounts:
            if acc.get("currency") == self.symbol.split("-")[1]:
                avg_entry_price = float(acc.get("avg_buy_price", current_price))
                break

        # 5단계: 1차(TP1) 및 2차 익절가(TP2) 최종 세팅
        tp1_price = calc_tp1(avg_entry_price, sl_price)
        tp2_price = calc_tp2(avg_entry_price, sl_price, self._candles_poi)

        # 포지션 정보 객체 저장
        self._pos.entry_price = avg_entry_price
        self._pos.total_qty = actual_qty
        self._pos.remaining_qty = actual_qty
        self._pos.sl_price = sl_price
        self._pos.initial_sl_price = sl_price
        self._pos.tp1_price = tp1_price
        self._pos.tp2_price = tp2_price
        self._pos.tp1_hit = False
        self._pos.order_uuid = uuid_str
        self._pos.features = features

        self._state = BotState.IN_POSITION
        self._is_ordering = False

        logger.info(
            f"🚀 [{self.symbol}] 포지션 매수 체결 완료 ➔ IN_POSITION 진입!\n"
            f"- 평단가: {avg_entry_price:,.0f}원 | 수량: {actual_qty}개 (총액: {avg_entry_price * actual_qty:,.0f}원)\n"
            f"- 손절가(SL): {sl_price:,.0f}원 | 1차익절(TP1): {tp1_price:,.0f}원 | 2차익절(TP2): {tp2_price:,.0f}원"
        )
        await send_discord_message(
            self.webhook_url,
            f"🚀 **[{self.symbol}] SMC 롱 진입 완료 (시장가 매수)**\n"
            f"- 평단가: `{avg_entry_price:,.0f}원` | 매수 수량: `{actual_qty}개` (진입총액: `{avg_entry_price * actual_qty:,.0f} KRW`)\n"
            f"- 손절가(SL): `{sl_price:,.0f}원` (허용 리스크율: `-{risk_percent:.2%}`)\n"
            f"- 1차 목표(TP1): `{tp1_price:,.0f}원` | 2차 최종(TP2): `{tp2_price:,.0f}원`"
        )

    async def _state_in_position(self, current_price: float):
        """[IN_POSITION 상태] 실시간 현재가를 감시하여 손절가 터치, 1차 익절(분할), 2차 익절 도달을 판정합니다."""
        if self._is_ordering:
            return

        # ─── 1. 손절가(SL) 이하 하향 이탈 시: 즉시 전량 시장가 매도 청산 ───
        if current_price <= self._pos.sl_price:
            logger.warning(
                f"🚨 [{self.symbol}] 실시간 가격({current_price:,.0f}원)이 손절가({self._pos.sl_price:,.0f}원)를 터치했습니다. "
                f"즉각 시장가 전량 손절 청산을 단행합니다."
            )
            self._is_ordering = True
            await self._market_sell_all(reason="손절가(SL) 터치 강제 청산")
            return

        # ─── 2. 1차 익절가(TP1) 이상 도달 시: 50% 분할 청산 및 손절가를 본절가로 상향 이동 ───
        if current_price >= self._pos.tp1_price and not self._pos.tp1_hit:
            logger.info(
                f"📈 [{self.symbol}] 실시간 가격({current_price:,.0f}원)이 1차 목표가({self._pos.tp1_price:,.0f}원)를 돌파했습니다. "
                f"보유 수량의 {TP1_CLOSE_RATIO*100}% 분할 익절 및 손절가 본절(Breakeven)로 상향 조정합니다."
            )
            self._is_ordering = True
            
            # 보유량의 50% 분할 매도
            close_qty = self._pos.total_qty * TP1_CLOSE_RATIO
            # 안전 절사
            close_qty = math.floor(close_qty * 10000) / 10000.0

            if close_qty > 0:
                order_res = await self._api.place_order(
                    market=self.symbol,
                    side=SELL_SIDE,
                    qty=close_qty,
                    ord_type="market"  # 시장가 매도 (수량 기준)
                )
                
                if "error" in order_res:
                    logger.error(f"[{self.symbol}] 1차 부분 익절 주문 실패: {order_res}")
                    self._is_ordering = False
                    return

                pnl = (current_price - self._pos.entry_price) * close_qty
                self._daily.realized_pnl += pnl
                self._daily.trade_count += 1

                # 1차 익절 마킹 및 손절가를 진입가(Breakeven)로 조정하여 리스크 완전 소멸화
                self._pos.tp1_hit = True
                self._pos.sl_price = self._pos.entry_price
                
                # 남은 잔여 수량 갱신
                await asyncio.sleep(2.0)
                remaining = await self._api.get_balance(self.symbol.split("-")[1])
                self._pos.remaining_qty = remaining
                
                self._is_ordering = False
                
                logger.info(
                    f"🟢 [{self.symbol}] 1차 부분 익절 완료 ➔ "
                    f"익절수량: {close_qty}개 (수익금: {pnl:,.0f}원) | 잔여수량: {remaining}개 | 손절가 본절조정: {self._pos.sl_price:,.0f}원"
                )
                await send_discord_message(
                    self.webhook_url,
                    f"📈 **[{self.symbol}] 1차 익절(TP1) 목표 달성 완료!**\n"
                    f"- 익절 가격: `{current_price:,.0f}원` | 청산 수량: `{close_qty}개` (부분 실현 손익: `+{pnl:,.0f} KRW`)\n"
                    f"- 잔여 수량: `{remaining}개` 보유 중\n"
                    f"- 후속 조치: 손절가를 **본절 평단가({self._pos.sl_price:,.0f}원)**로 긴급 상향하여 원금 확보 보장"
                )

        # ─── 3. 2차 최종 익절가(TP2) 이상 도달 시: 남은 수량 전량 시장가 매도 청산 ───
        if current_price >= self._pos.tp2_price:
            logger.info(
                f"🎉 [{self.symbol}] 실시간 가격({current_price:,.0f}원)이 최종 2차 목표가({self._pos.tp2_price:,.0f}원)에 도달했습니다. "
                f"포지션의 잔여 물량을 시장가 전량 익절 청산합니다."
            )
            self._is_ordering = True
            await self._market_sell_all(reason="2차 최종 익절가(TP2) 도달 완승")

    async def _state_cooldown(self):
        """[COOLDOWN 상태] 청산 후 120초의 휴식 시간이 경과했는지 검증하여 다시 감시 상태로 전환합니다."""
        now = time.time()
        if now >= self._cooldown_end_time:
            self._state = BotState.MONITORING
            self._active_poi = None
            
            logger.info(f"[{self.symbol}] 쿨다운 휴식 시간 종료 ➔ MONITORING 상태 복귀 (다음 SMC 타점 대기)")
            await send_discord_message(
                self.webhook_url,
                f"🔄 **[{self.symbol}] 쿨다운 종료 및 MONITORING 상태 전환**\n- 다음 5분봉 지지 POI 구역 진입 대기 중..."
            )
            # 신규 POI 즉시 재계산
            await self._stage1_setup_poi()

    # ==========================================
    # [청산 처리 대행 로직]
    # ==========================================
    async def _market_sell_all(self, reason: str):
        """보유 코인을 100% 긁어와 업비트에 즉시 전량 시장가 매도로 매치하여 완전 청산시킵니다."""
        try:
            coin_symbol = self.symbol.split("-")[1]
            # 거래소에서 소수점 오차 없이 정확한 실시간 보유량 조회
            actual_qty = await self._api.get_balance(coin_symbol)
            
            if actual_qty <= 0.0:
                logger.info(f"[{self.symbol}] 청산 요청을 받았으나 보유 잔고 수량이 0입니다. (이미 청산 완료됨)")
                self._state = BotState.COOLDOWN
                self._cooldown_end_time = time.time() + 120.0
                self._is_ordering = False
                return

            logger.info(f"[{self.symbol}] 시장가 전량 매도 청산 주문 전송 ➔ 수량: {actual_qty}개 | 사유: {reason}")
            order_res = await self._api.place_order(
                market=self.symbol,
                side=SELL_SIDE,
                qty=actual_qty,
                ord_type="market"
            )

            if "error" in order_res:
                logger.error(f"[{self.symbol}] 전량 시장가 매도 청산 실패: {order_res}")
                # 재시도 메커니즘 (0.5초 후 1회 재접속)
                await asyncio.sleep(0.5)
                order_res = await self._api.place_order(
                    market=self.symbol,
                    side=SELL_SIDE,
                    qty=actual_qty,
                    ord_type="market"
                )

            # 최종 실현 손익 정산 계산을 위한 실시간 시세 조회
            avg_exit_price = self._pos.sl_price
            tickers = await self._api.api.get_ticker([self.symbol])
            if "error" not in tickers and tickers:
                avg_exit_price = float(tickers[0].get("trade_price", avg_exit_price))

            pnl = (avg_exit_price - self._pos.entry_price) * actual_qty
            self._daily.realized_pnl += pnl
            self._daily.trade_count += 1

            logger.info(
                f"🎉 [{self.symbol}] 전량 매도 청산 완료! ➔ 쿨다운 진입\n"
                f"- 평단가: {self._pos.entry_price:,.0f}원 | 청산가: {avg_exit_price:,.0f}원 | 청산량: {actual_qty}개\n"
                f"- 이번 매매 최종 손익: {pnl:,.0f}원 (사유: {reason})"
            )

            pnl_emoji = "🟢 +" if pnl >= 0 else "🔴 "
            await send_discord_message(
                self.webhook_url,
                f"🏁 **[{self.symbol}] 포지션 전량 청산 완료**\n"
                f"- 청산 사유: `{reason}`\n"
                f"- 진입 평단가: `{self._pos.entry_price:,.0f}원` ➔ 최종 청산가: `{avg_exit_price:,.0f}원`\n"
                f"- 최종 실현 손익: **{pnl_emoji}{pnl:,.0f} KRW**\n"
                f"- 후속 조치: 향후 `120초` 동안 휩소 방지 `COOLDOWN` 대기 모드 진입"
            )

            # AI 학습용 데이터 기록 (1차 익절을 터치했거나 최종 PnL이 양수이면 성공 1, 아니면 실패 0)
            label = 1 if (self._pos.tp1_hit or pnl > 0) else 0
            self._record_ai_data(label)

            # 포지션 초기화 및 상태 변경
            self._pos = PositionInfo(symbol=self.symbol)
            self._state = BotState.COOLDOWN
            self._cooldown_end_time = time.time() + 120.0  # 120초 쿨다운

        except Exception as e:
            logger.error(f"[{self.symbol}] 전량 매도 청산 처리 중 심각한 예외 발생: {e}", exc_info=True)
        finally:
            self._is_ordering = False

    # ==========================================
    # [SMC AI 하이브리드 필터 헬퍼 메서드]
    # ==========================================
    def _detect_choch_1m(self, candles_1m: List[Dict[str, Any]], current_price: float) -> bool:
        """
        1분봉 CHoCH(Change of Character, 구조 전환) 감지.

        [판정 기준]
        5분봉 POI 안에서 눌리는 동안, 최근 10개 1분봉의 최고점(Lower High)을
        현재 가격이 상향 돌파하면 반등 구조 전환(CHoCH)으로 판정하여 즉시 진입합니다.

        [기존 방식 대비 장점]
        - 기존: 1분봉 FVG 형성 후 가격이 그 FVG 안에 들어와야 진입 (2단계 조건)
        - 변경: 직전 고점 돌파 하나만 확인 (1단계 조건) → 같은 POI 터치에서 훨씬 자주 발생
        """
        if len(candles_1m) < 5:
            return False

        # 현재 봉 이전 최대 10개 봉에서 최고점(Lower High 대역) 추출
        lookback = candles_1m[-11:-1]
        if not lookback:
            return False

        prev_swing_high = max(float(c.get("high", 0)) for c in lookback)
        triggered = current_price > prev_swing_high

        if triggered:
            logger.debug(
                f"[{self.symbol}] CHoCH 감지! 현재가 {current_price:,.0f} > 직전고점 {prev_swing_high:,.0f} → 진입 개시"
            )
        return triggered

    def _is_uptrend(self) -> bool:
        """
        15분봉 기준 HTF(Higher Time Frame) 추세 필터.
        현재가가 EMA50 위에 있을 때만 상승 추세로 판정합니다.

        [변경 이유 — HH/HL 구조 조건 제거]
        FVG/OB 진입은 눌림목(Pullback) 구간에서 발생하는데,
        눌림목이면 최근 저가가 이전보다 낮아지므로 HH/HL 조건이 False가 됩니다.
        즉, HH/HL 조건이 SMC의 핵심 타점 자체를 차단하는 역효과를 냈습니다.
        EMA50(12.5시간 추세) 단독으로 대세 방향 필터로 충분합니다.
        백테스터(backtest_btc.py)와 동일한 로직을 유지합니다.
        """
        try:
            candles = self._candles_poi  # 5분봉 캐시 활용
            if not candles or len(candles) < 60:
                return False  # 데이터 부족 시 진입 차단 (백테스트와 동일)

            df_tmp = pd.DataFrame(candles)
            # 업비트 캔들 키 매핑
            if "candle_date_time_kst" in df_tmp.columns:
                df_tmp["time"] = pd.to_datetime(df_tmp["candle_date_time_kst"])
            elif "time" in df_tmp.columns:
                df_tmp["time"] = pd.to_datetime(df_tmp["time"])
            else:
                return True

            df_tmp = df_tmp.set_index("time")

            # 5분봉 → 15분봉 리샘플링
            df_15m = df_tmp.resample("15min").agg({
                "close": "last",
            }).dropna()

            if len(df_15m) < 60:
                return True  # 데이터 부족 시 필터 통과

            closes_15m = df_15m["close"].values

            # EMA50 대비 현재가 위치 확인 (유일한 HTF 필터)
            ema50 = pd.Series(closes_15m).ewm(span=50, adjust=False).mean().iloc[-1]
            result = float(closes_15m[-1]) > float(ema50)

            logger.debug(
                f"[{self.symbol}] HTF 추세 필터 → 현재가: {closes_15m[-1]:,.0f} | EMA50: {ema50:,.0f} → {'상승 ✅' if result else '하락/횡보 ❌'}"
            )
            return result

        except Exception as e:
            logger.warning(f"[{self.symbol}] HTF 추세 필터 연산 실패 ({e}), 필터 통과 처리")
            return True  # 예외 발생 시 보수적으로 통과

    def _calculate_rsi_5m(self) -> float:
        """최근 5분봉 15개를 토대로 Wilder RSI 14를 순수 산술 연산합니다."""
        if len(self._candles_poi) < 15:
            return 50.0  # 데이터 부족 시 중립 50
        
        closes = [float(c["close"]) for c in self._candles_poi[-15:]]
        deltas = [closes[i] - closes[i-1] for i in range(1, len(closes))]
        gains = [d if d > 0 else 0.0 for d in deltas]
        losses = [-d if d < 0 else 0.0 for d in deltas]
        
        avg_gain = sum(gains) / 14
        avg_loss = sum(losses) / 14
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def _calculate_mfi_5m(self) -> float:
        """최근 5분봉 15개를 토대로 MFI(Money Flow Index) 14를 순수 산술 연산합니다."""
        if len(self._candles_poi) < 15:
            return 50.0  # 데이터 부족 시 중립 50
            
        target_candles = self._candles_poi[-15:]
        typical_prices = []
        raw_money_flows = []
        
        for c in target_candles:
            high = float(c.get("high", c["close"]))
            low = float(c.get("low", c["close"]))
            close = float(c["close"])
            vol = float(c.get("volume", 0.0))
            
            tp = (high + low + close) / 3.0
            typical_prices.append(tp)
            raw_money_flows.append(tp * vol)
            
        pos_flow = 0.0
        neg_flow = 0.0
        
        for i in range(1, len(typical_prices)):
            if typical_prices[i] > typical_prices[i-1]:
                pos_flow += raw_money_flows[i]
            elif typical_prices[i] < typical_prices[i-1]:
                neg_flow += raw_money_flows[i]
                
        if neg_flow == 0:
            return 100.0 if pos_flow > 0 else 50.0
            
        mfr = pos_flow / neg_flow
        return 100.0 - (100.0 / (1.0 + mfr))

    def _calculate_ai_features(self, current_price: float, sl_price: float, entry_time: Optional[str] = None) -> dict:
        """실시간 진입 타점 시점의 6대 핵심 변동성 피처 데이터를 동적으로 추출합니다."""
        import datetime
        
        # 1. 진입 시간대 (Hour)
        if entry_time:
            try:
                dt = datetime.datetime.strptime(entry_time, '%Y-%m-%d %H:%M:%S')
                entry_hour = dt.hour
            except Exception:
                entry_hour = datetime.datetime.now().hour
        else:
            entry_hour = datetime.datetime.now().hour
            entry_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 2. 5분봉 기준 ATR (다중 코인 통합 학습을 위해 현재가 대비 비율(%)로 정규화)
        raw_atr_5m = calculate_atr(self._candles_poi, period=ATR_PERIOD)
        atr_5m = (raw_atr_5m / current_price) * 100 if current_price > 0 else 0.0
        
        # 3. 5분봉 기준 Wilder RSI 14
        rsi_5m = self._calculate_rsi_5m()
        
        # 4. 5분봉 볼린저 밴드 %B (변동성 반영 이격도)
        closes_all = [float(c["close"]) for c in self._candles_poi]
        ma_20_len = min(20, len(closes_all))
        bb_percent_b_5m = 0.5  # 디폴트값 (중간)
        
        if ma_20_len > 1:  # 표준편차 계산을 위해 최소 2개 캔들 필요
            closes_20 = closes_all[-ma_20_len:]
            ma20_5m = sum(closes_20) / ma_20_len
            
            import math
            variance = sum((x - ma20_5m) ** 2 for x in closes_20) / (ma_20_len - 1)
            std_dev = math.sqrt(variance)
            
            upper_band = ma20_5m + (std_dev * 2)
            lower_band = ma20_5m - (std_dev * 2)
            
            if (upper_band - lower_band) > 0:
                bb_percent_b_5m = (current_price - lower_band) / (upper_band - lower_band)
                
        # 5. FVG 갭 크기 대비 현재가 비율 (지정 손절 리스크 거리 비율)
        fvg_size_ratio = abs(current_price - sl_price) / current_price if current_price > 0 else 0.0
        
        # 6. 5분봉 기준 실시간 자금 흐름 지수 (MFI 14)
        mfi_5m = self._calculate_mfi_5m()
        
        return {
            "entry_time": entry_time,
            "entry_hour": float(entry_hour),
            "atr_5m": float(atr_5m),
            "rsi_5m": float(rsi_5m),
            "bb_percent_b_5m": float(bb_percent_b_5m),
            "fvg_size_ratio": float(fvg_size_ratio),
            "mfi_5m": float(mfi_5m)
        }

    def _record_ai_data(self, label: int):
        """매매 종료(익절/손절) 시점에 진입 피처와 라벨(성공 1 / 실패 0)을 결합하여 CSV 파일에 추가 기록합니다."""
        if not self._pos or not self._pos.features:
            return
            
        try:
            import os
            import pandas as pd
            
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            ai_dir = os.path.join(base_dir, "ai")
            os.makedirs(ai_dir, exist_ok=True)
            csv_path = os.path.join(ai_dir, "trading_data_for_ai.csv")
            
            row = self._pos.features.copy()
            row["label"] = label
            row["symbol"] = self.symbol
            
            # 중복 적재 방어 장치 (Redundancy Shield) 및 자동 마이그레이션 쉴드
            if os.path.isfile(csv_path):
                try:
                    df_existing = pd.read_csv(csv_path)
                    if "entry_time" in df_existing.columns and row["entry_time"] in df_existing["entry_time"].values:
                        logger.info(f"🛡️ [SMC AI 중복 방어] 이미 기록된 매매 데이터입니다 (진입시각: {row['entry_time']}). 스킵합니다.")
                        return
                except Exception as read_err:
                    logger.warning(f"⚠️ [SMC AI 데이터 유실/구조 크래시 감지] 기존 CSV 토큰화 토큰 불일치 오류 ({read_err}). 손상된 CSV를 안전하게 자동 마이그레이션 백업하고 새롭게 데이터베이스를 정비합니다.")
                    try:
                        import shutil
                        import datetime
                        backup_path = csv_path + f".backup_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        shutil.copy(csv_path, backup_path)
                        logger.info(f"💾 [CSV 백업 성공] 손상된 데이터 원본을 백업했습니다: {backup_path}")
                    except Exception as backup_err:
                        logger.error(f"❌ [CSV 백업 실패] 백업 복사 실패: {backup_err}")
                    
                    try:
                        os.remove(csv_path)
                    except Exception:
                        pass
            
            df_row = pd.DataFrame([row])
            file_exists = os.path.isfile(csv_path)
            df_row.to_csv(csv_path, mode='a', header=not file_exists, index=False)
            
            logger.info(f"💾 [SMC AI 데이터 수집] 매매 결과({label}) 및 피처가 CSV 파일에 정상 기록되었습니다: {csv_path}")
        except Exception as e:
            logger.error(f"[SMC AI 데이터 수집 오류] CSV 추가 실패: {e}")