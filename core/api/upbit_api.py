# -*- coding: utf-8 -*-
"""
업비트(Upbit) 비동기 REST API 클라이언트 모듈

이 모듈은 업비트 거래소와의 HTTP 비동기 통신을 전담합니다.
초보자분들을 위해 각 함수와 흐름에 상세한 한국어 주석을 달았습니다.

[동작 원리]
1. [보안 인증 (JWT)] 
   - 업비트 API는 호출할 때마다 요청 파라미터를 SHA512로 해싱하고, 
     이를 Secret Key로 HS256 서명하여 JWT 토큰을 만들어 HTTP 헤더에 담아 보내야 합니다.
2. [비동기 처리] 
   - 봇의 연산 속도를 보장하고 이벤트 루프를 막지 않기 위해 aiohttp 라이브러리를 사용하여 비동기로 통신합니다.
3. [단일 책임 원칙 (SRP)]
   - 이 클래스는 업비트 API의 원시 데이터(Raw Data) 송수신만을 책임지며, 전략이나 다른 가공 데이터는 다루지 않습니다.
"""

import os
import jwt
import uuid
import hashlib
import logging
import aiohttp
from urllib.parse import urlencode, unquote
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

class UpbitAPI:
    """
    업비트 REST API와 통신을 담당하는 최하위 API 클라이언트 클래스입니다.
    """
    
    BASE_URL = "https://api.upbit.com"

    def __init__(self, access_key: str, secret_key: str):
        """
        UpbitAPI 인스턴스를 초기화합니다.
        
        Args:
            access_key (str): 업비트에서 발급받은 Access Key
            secret_key (str): 업비트에서 발급받은 Secret Key
        """
        self.access_key = access_key
        self.secret_key = secret_key
        self._session: Optional[aiohttp.ClientSession] = None

    async def get_session(self) -> aiohttp.ClientSession:
        """비동기 HTTP 세션을 반환하며, 없는 경우 생성합니다."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self):
        """HTTP 세션을 안전하게 닫아 메모리 누수를 방지합니다."""
        if self._session and not self._session.closed:
            await self._session.close()

    def _create_jwt_token(self, query_params: Optional[dict] = None, post_body: Optional[dict] = None) -> str:
        """
        요청 파라미터를 기반으로 업비트 보안 규격에 부합하는 JWT 토큰을 생성합니다.
        
        Args:
            query_params (dict): GET 요청에 포함되는 쿼리 스트링 파라미터
            post_body (dict): POST 요청에 포함되는 바디 파라미터
            
        Returns:
            str: JWT 토큰 스트링
        """
        payload = {
            "access_key": self.access_key,
            "nonce": str(uuid.uuid4()),
        }

        # GET/POST 파라미터가 있는 경우 해싱하여 보안 증명(Query Hash) 추가
        params = query_params or post_body
        if params:
            # 쿼리 인코딩 시 특수문자 처리를 보장하기 위해 unquote 적용
            query_string = unquote(urlencode(params))
            
            m = hashlib.sha512()
            m.update(query_string.encode("utf-8"))
            query_hash = m.hexdigest()
            
            payload["query_hash"] = query_hash
            payload["query_hash_alg"] = "SHA512"

        # Secret Key를 사용하여 HS256 알고리즘으로 서명한 JWT 토큰 리턴
        jwt_token = jwt.encode(payload, self.secret_key, algorithm="HS256")
        return f"Bearer {jwt_token}"

    async def request(self, method: str, path: str, params: Optional[dict] = None, data: Optional[dict] = None) -> Any:
        """
        비동기 HTTP 공통 요청 처리기입니다.
        
        Args:
            method (str): GET, POST, DELETE 등
            path (str): API 엔드포인트 경로 (예: "/v1/accounts")
            params (dict): URL 파라미터 (GET용)
            data (dict): 바디 파라미터 (POST용)
            
        Returns:
            Any: JSON 응답 결과
        """
        url = f"{self.BASE_URL}{path}"
        session = await self.get_session()
        
        headers = {
            "Accept": "application/json"
        }
        if self.access_key != "temp":
            if method.upper() == "GET":
                headers["Authorization"] = self._create_jwt_token(query_params=params)
            else:
                headers["Authorization"] = self._create_jwt_token(post_body=data)

        try:
            async with session.request(method, url, params=params, json=data, headers=headers) as response:
                if response.status not in [200, 201]:
                    error_text = await response.text()
                    logger.error(f"[Upbit API Error] {method} {path} Fail (Status: {response.status}) -> {error_text}")
                    return {"error": {"message": error_text, "status": response.status}}
                
                return await response.json()
        except Exception as e:
            logger.error(f"[Upbit API Exception] 통신 중 예외 발생: {e}", exc_info=True)
            return {"error": {"message": str(e), "status": 500}}

    # ==========================================
    # [계좌 및 자산 조회 API]
    # ==========================================
    async def get_accounts(self) -> List[Dict[str, Any]]:
        """
        계좌 잔고 리스트를 조회합니다. (보유 중인 자산 및 원화 예수금 확인)
        
        Returns:
            List[dict]: 자산 목록 리스트
        """
        res = await self.request("GET", "/v1/accounts")
        return res if isinstance(res, list) else []

    # ==========================================
    # [시세 조회 API]
    # ==========================================
    async def get_market_all(self) -> List[Dict[str, Any]]:
        """
        업비트의 전체 마켓 종목 목록을 조회합니다. (원화 마켓 필터링 시 활용)
        
        Returns:
            List[dict]: 마켓 정보 리스트
        """
        params = {"isDetails": "false"}
        res = await self.request("GET", "/v1/market/all", params=params)
        return res if isinstance(res, list) else []

    async def get_candles(self, market: str, minutes: int, count: int = 100, to: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        분봉 캔들 데이터를 비동기 조회합니다. (SMC 전략 분석의 핵심 데이터)
        
        Args:
            market (str): 조회 코인 심볼 (예: "KRW-BTC")
            minutes (int): 분 기준 (1, 3, 5, 15, 30, 60, 240 등)
            count (int): 가져올 캔들 개수 (최대 200개)
            to (str): 마지막 캔들 시간 (ISO 8601 형식 yyyy-MM-dd HH:mm:ss, 기본값 None)
            
        Returns:
            List[dict]: 캔들 목록 데이터 (오래된 순으로 정렬하기 위해 호출자 단에서 정렬 권장)
        """
        path = f"/v1/candles/minutes/{minutes}"
        params = {"market": market, "count": str(count)}
        if to:
            params["to"] = to
            
        res = await self.request("GET", path, params=params)
        return res if isinstance(res, list) else []

    async def get_ticker(self, markets: List[str]) -> List[Dict[str, Any]]:
        """
        현재가(Ticker)의 스냅샷 정보를 조회합니다.
        
        Args:
            markets (List[str]): 조회할 마켓 코드 리스트 (예: ["KRW-BTC", "KRW-ETH"])
            
        Returns:
            List[dict]: Ticker 정보 리스트
        """
        params = {"markets": ",".join(markets)}
        res = await self.request("GET", "/v1/ticker", params=params)
        return res if isinstance(res, list) else []

    # ==========================================
    # [주문 API]
    # ==========================================
    async def place_order(self, market: str, side: str, volume: Optional[str] = None, 
                          price: Optional[str] = None, ord_type: str = "limit") -> Dict[str, Any]:
        """
        매수 및 매도 주문을 비동기식으로 실행합니다.
        
        Args:
            market (str): 마켓 코드 (예: "KRW-BTC")
            side (str): 주문 종류 ('bid': 매수, 'ask': 매도)
            volume (str): 주문 수량 (시장가 매수 시에는 생략 가능)
            price (str): 주문 가격 (시장가 매도 시에는 생략 가능)
            ord_type (str): 주문 타입 
                            - 'limit': 지정가 주문
                            - 'price': 시장가 매수 (금액 지정)
                            - 'market': 시장가 매도 (수량 지정)
                            
        Returns:
            dict: 주문 접수 결과 데이터
        """
        data = {
            "market": market,
            "side": side,
            "ord_type": ord_type,
        }
        
        if volume is not None:
            data["volume"] = volume
        if price is not None:
            data["price"] = price

        return await self.request("POST", "/v1/orders", data=data)

    async def cancel_order(self, uuid_str: str) -> Dict[str, Any]:
        """
        미체결 주문을 취소합니다.
        
        Args:
            uuid_str (str): 취소할 주문의 UUID
            
        Returns:
            dict: 취소 접수 결과 데이터
        """
        params = {"uuid": uuid_str}
        return await self.request("DELETE", "/v1/order", params=params)

    async def get_order_status(self, uuid_str: str) -> Dict[str, Any]:
        """
        주문 상세 상태 및 체결 상태를 조회합니다.
        
        Args:
            uuid_str (str): 조회할 주문의 UUID
            
        Returns:
            dict: 주문 상태 정보 데이터
        """
        params = {"uuid": uuid_str}
        return await self.request("GET", "/v1/order", params=params)
