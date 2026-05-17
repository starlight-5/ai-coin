# -*- coding: utf-8 -*-
"""
업비트(Upbit) 통합 API 핸들러 및 실시간 웹소켓 배분기 모듈

이 모듈은 최하위 API 클라이언트인 UpbitAPI를 래핑하여 봇에 필요한 고수준 인터페이스를 제공하고,
실시간 웹소켓 통신을 총괄하여 실시간 가격/체결 데이터를 전략 봇으로 배분합니다.

[핵심 설계 원칙]
1. [단일 책임 원칙 (SRP)] 
   - 이 클래스는 업비트와의 고수준 비동기 데이터 중계 및 실시간 웹소켓 수신/배분만을 담당합니다.
2. [결합도 최소화] 
   - 캔들 데이터 구조 등을 표준화하여 전략 로직(logic.py)이 업비트 종속적이지 않고 
     표준 필드명(open, high, low, close 등)에만 집중할 수 있게 다리를 놓아줍니다.
3. [예외 회복력] 
   - 웹소켓 연결이 예기치 않게 유실될 경우 자동 재연결(Auto-Reconnect) 로직을 통해 
     24시간 연속 운용 가능한 환경을 유지합니다.
"""

import json
import asyncio
import logging
import websockets
from typing import Dict, Any, List, Optional, Callable, Awaitable

from core.api.upbit_api import UpbitAPI

logger = logging.getLogger(__name__)

class UpbitApiHandler:
    """
    업비트 거래소와의 고수준 API 통신 및 웹소켓 연결을 담당하는 통합 핸들러 클래스입니다.
    """

    WS_URL = "wss://api.upbit.com/websocket/v1"

    def __init__(self, access_key: str, secret_key: str):
        """
        UpbitApiHandler 인스턴스를 초기화합니다.
        
        Args:
            access_key (str): 업비트 Access Key
            secret_key (str): 업비트 Secret Key
        """
        self.api = UpbitAPI(access_key, secret_key)
        
        # 실시간 웹소켓 관리를 위한 변수들
        self._ws_client = None
        self._ws_running = False
        self._current_subscribed_markets: List[str] = []
        self._ws_task: Optional[asyncio.Task] = None

    # ==========================================
    # [계좌 및 자산 조회 고수준 API]
    # ==========================================
    async def get_balance(self, currency: str = "KRW") -> float:
        """
        특정 통화(또는 코인)의 보유 수량을 조회합니다.
        
        Args:
            currency (str): 조회 자산 명칭 (예: "KRW", "BTC", "ETH")
            
        Returns:
            float: 보유 잔고/수량
        """
        accounts = await self.api.get_accounts()
        if "error" in accounts:
            logger.error(f"[Handler] 자산 조회 실패: {accounts}")
            return 0.0

        for acc in accounts:
            if acc.get("currency") == currency.upper():
                try:
                    # 원화(KRW) 마켓의 경우 예수금 금액 반환, 코인의 경우 보유 수량 반환
                    balance = float(acc.get("balance", 0.0))
                    # 주문 대기 중 묶인 잠김 자산(locked)이 있다면 매매 가능 자금으로 보수적 운용을 위해 locked는 제외하고 balance만 리턴
                    return balance
                except (ValueError, TypeError):
                    return 0.0
        return 0.0

    async def get_total_capital(self) -> float:
        """
        원화 예수금 및 보유 중인 가상자산의 총 평가자산을 합산하여 조회합니다. (킬 스위치 및 자산 리스크 계산에 사용)
        
        Returns:
            float: 원화(KRW)로 환산된 총 계좌 평가액
        """
        accounts = await self.api.get_accounts()
        if "error" in accounts:
            logger.error(f"[Handler] 총자산 조회 실패: {accounts}")
            return 0.0

        total_capital = 0.0
        markets_to_query = []
        coin_balances = {}

        # 1단계: 보유한 모든 자산을 순회하며 원화 및 코인 정보 정리
        for acc in accounts:
            currency = acc.get("currency", "")
            if currency == "KRW":
                total_capital += float(acc.get("balance", 0.0)) + float(acc.get("locked", 0.0))
            else:
                # KRW 마켓에서 거래되는 코인들만 평가 대상에 포함
                market_code = f"KRW-{currency}"
                coin_balances[market_code] = float(acc.get("balance", 0.0)) + float(acc.get("locked", 0.0))
                markets_to_query.append(market_code)

        # 2단계: 보유 코인들의 현재가를 일괄 조회하여 원화로 환산 평가액 가산
        if markets_to_query:
            tickers = await self.api.get_ticker(markets_to_query)
            if "error" not in tickers:
                for tick in tickers:
                    market = tick.get("market")
                    trade_price = float(tick.get("trade_price", 0.0))
                    if market in coin_balances:
                        total_capital += coin_balances[market] * trade_price

        return total_capital

    # ==========================================
    # [시세 조회 표준화 API]
    # ==========================================
    async def get_candles(self, market: str, timeframe_min: int, count: int = 100) -> List[Dict[str, Any]]:
        """
        업비트 분봉 캔들을 가져와 전략 봇이 호환하여 쓸 수 있는 공통 캔들 규격으로 변환 및 정렬하여 리턴합니다.
        
        Args:
            market (str): 거래 대상 종목 코드 (예: "KRW-BTC")
            timeframe_min (int): 분 기준봉 크기 (1, 5, 15 등)
            count (int): 가져올 캔들 개수 (최대 200개)
            
        Returns:
            List[dict]: 시간 순서대로 정렬된 표준 캔들 데이터 리스트
        """
        raw_candles = await self.api.get_candles(market, minutes=timeframe_min, count=count)
        if "error" in raw_candles:
            logger.error(f"[Handler] 캔들 조회 실패 ({market}, {timeframe_min}m): {raw_candles}")
            return []

        normalized = []
        for c in raw_candles:
            try:
                # 업비트 응답 데이터를 표준 필드명으로 매핑
                candle = {
                    "open": float(c.get("opening_price", 0.0)),
                    "high": float(c.get("high_price", 0.0)),
                    "low": float(c.get("low_price", 0.0)),
                    "close": float(c.get("trade_price", 0.0)),
                    "volume": float(c.get("candle_acc_trade_volume", 0.0)),
                    # ISO 8601의 로컬 타임(KST) 시간을 추출
                    "time": c.get("candle_date_time_kst", "")
                }
                normalized.append(candle)
            except (ValueError, TypeError) as e:
                logger.warning(f"[Handler] 캔들 데이터 매핑 실패: {e}")
                continue

        # 업비트 API는 최신 데이터부터 주므로, 전략 봇이 다루기 쉽게 시간순(오래된 -> 최신)으로 정렬하여 리턴
        return sorted(normalized, key=lambda x: x["time"])

    # ==========================================
    # [주문 대행 고수준 API]
    # ==========================================
    async def place_order(self, market: str, side: str, qty: float, price: Optional[float] = None, 
                          ord_type: str = "limit") -> Dict[str, Any]:
        """
        실제 주문을 실행합니다. float 단위의 가격과 수량을 업비트 API 규격 문자열로 자동 포맷팅합니다.
        
        Args:
            market (str): 마켓 코드 (예: "KRW-BTC")
            side (str): 매매 종류 ('bid': 매수, 'ask': 매도)
            qty (float): 주문 수량 (시장가 매수의 경우 생략 가능)
            price (float): 주문 가격 (시장가 매도의 경우 생략 가능)
            ord_type (str): 주문 형식 ('limit': 지정가, 'price': 시장가 매수, 'market': 시장가 매도)
            
        Returns:
            dict: 주문 처리 결과
        """
        # 수량 및 가격 소수점 변환
        volume_str = f"{qty:.8f}" if qty > 0 else None
        
        price_str = None
        if price is not None and price > 0:
            # 원화 마켓은 보통 1원 미만의 저가 코인 외에는 소수점이 없으나 호가 규칙을 존중하기 위해 포맷팅
            price_str = f"{price:.4f}" if price < 100 else f"{int(price)}"

        # 시장가 매수의 경우 금액을 price 파라미터에 실어보내야 함 (업비트 규격)
        if ord_type == "price" and price is not None:
            price_str = f"{int(price)}"
            volume_str = None

        logger.info(f"[Handler] 주문 요청 전송 -> {side} | {market} | 수량: {volume_str} | 가격: {price_str} | 타입: {ord_type}")
        return await self.api.place_order(market, side, volume=volume_str, price=price_str, ord_type=ord_type)

    # ==========================================
    # [실시간 웹소켓 및 재연결 모듈]
    # ==========================================
    async def connect_and_listen_ws(self, markets: List[str], 
                                   callback: Callable[[Dict[str, Any]], Awaitable[None]]):
        """
        업비트 웹소켓 서버에 연결하여 실시간 체결 데이터를 리슨하고 콜백으로 보냅니다.
        
        Args:
            markets (List[str]): 실시간 구독할 코인 마켓 리스트 (예: ["KRW-BTC", "KRW-ETH"])
            callback (Callable): async def callback(data: dict) 형식의 비동기 콜백 함수
        """
        self._current_subscribed_markets = markets
        self._ws_running = True
        
        # 24시간 실시간 무한 루프 (네트워크 단절 시 자동 복구 및 재연결)
        while self._ws_running:
            try:
                logger.info(f"[WebSocket] 업비트 웹소켓 연결 시작... (구독 대상: {self._current_subscribed_markets})")
                async with websockets.connect(self.WS_URL) as ws:
                    self._ws_client = ws
                    
                    # 1단계: 구독 정보 페이로드 구성 및 전송 (ticket + ticker 타입)
                    subscribe_payload = [
                        {"ticket": "AI-COIN-SMC-BOT"},
                        {
                            "type": "ticker", 
                            "codes": self._current_subscribed_markets, 
                            "isOnlyRealtime": True
                        }
                    ]
                    await ws.send(json.dumps(subscribe_payload))
                    logger.info("[WebSocket] 업비트 실시간 시세(ticker) 구독 완료")
                    
                    # 2단계: 수신 대기 루프
                    while self._ws_running:
                        try:
                            raw_data = await ws.recv()
                            # 업비트 웹소켓 바이너리 데이터를 JSON 형태로 변환
                            data_dict = json.loads(raw_data.decode("utf-8"))
                            
                            # 수신된 데이터를 메인 매니저의 비동기 콜백으로 연동 배분
                            await callback(data_dict)
                        except websockets.exceptions.ConnectionClosed:
                            logger.warning("[WebSocket] 웹소켓 연결이 닫혔습니다. 즉시 재연결을 시도합니다.")
                            break
                        except Exception as e:
                            logger.error(f"[WebSocket] 데이터 처리 중 에러: {e}")
                            await asyncio.sleep(1)
                            
            except asyncio.CancelledError:
                logger.info("[WebSocket] 웹소켓 서비스가 종료(Cancelled)되었습니다.")
                self._ws_running = False
                break
            except Exception as e:
                logger.error(f"[WebSocket] 서버 연결 실패 또는 네트워크 오류: {e}. 5초 후 재시도합니다.")
                await asyncio.sleep(5)

    async def update_ws_markets(self, new_markets: List[str]):
        """
        감시 대상 코인이 갱신될 때 실시간 웹소켓 구독 목록을 변경합니다.
        (현재 기동 중인 웹소켓 연결을 끊고 변경된 시장 목록으로 재설정하여 루프가 자동 갱신되도록 합니다)
        
        Args:
            new_markets (List[str]): 새로 구독할 마켓 리스트
        """
        self._current_subscribed_markets = new_markets
        if self._ws_client and not self._ws_client.closed:
            logger.info(f"[WebSocket] 구독 종목 변경 감지 ➔ 웹소켓 세션 재연결 진행 (대상: {new_markets})")
            # 현재 연결을 강제로 닫으면 상위 connect_and_listen_ws 루프가 감지하여 새로운 markets 목록으로 재접속합니다.
            await self._ws_client.close()

    async def shutdown(self):
        """핸들러를 종료하고 열려있는 커넥션을 모두 정리합니다."""
        self._ws_running = False
        if self._ws_client and not self._ws_client.closed:
            await self._ws_client.close()
        await self.api.close()
        logger.info("[Handler] API 핸들러 서비스가 성공적으로 종료되었습니다.")