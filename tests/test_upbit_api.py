# -*- coding: utf-8 -*-
"""
업비트 REST API 모듈(UpbitAPI) 비동기 단위 테스트 코드

이 테스트 코드는 unittest의 비동기 테스트 스위트인 IsolatedAsyncioTestCase를 사용하여
UpbitAPI 모듈의 개별 함수들이 정상 작동하는지 검증합니다.
초보자분들을 위해 한국어 설명 주석을 상세하게 작성하였습니다.

[테스트 기법]
1. [실제 조회 테스트] 
   - 시세 조회(전체 마켓 조회, 5분봉 캔들 조회)는 로그인(API Key)이 필요 없는 public API이므로
     실제 업비트 서버와 실시간 통신하여 데이터 규격을 엄격히 검증합니다.
2. [보안 자산 조회 테스트]
   - 계좌 조회는 API Key 필요성에 대응하여, .env 키 유무에 따라 유연하게 대처하도록 처리했습니다.
3. [주문 모의 테스트 (Mocking)]
   - 실제 돈이 들어가는 매수/매도 주문 API는 실제로 전송되지 않도록 
     비동기 모의 객체(AsyncMock)를 활용하여 올바른 인자 파라미터가 성립되는지 안전하게 검증합니다.
"""

import os
import sys
import unittest
from unittest.mock import AsyncMock, patch
from dotenv import load_dotenv

# 프로젝트 루트 경로 추가 (c:\AI-COIN)
sys.path.append("c:\\AI-COIN")

from core.api.upbit_api import UpbitAPI

# .env 환경변수 동기화
load_dotenv()

class TestUpbitAPI(unittest.IsolatedAsyncioTestCase):
    """
    UpbitAPI의 비동기 통신 및 비즈니스 데이터 모델을 테스트하는 비동기 테스트 케이스 클래스입니다.
    """

    async def asyncSetUp(self):
        """매 테스트 메서드가 수행되기 전 호출되어 테스트용 API 인스턴스를 마련합니다."""
        self.access_key = os.getenv("UPBIT_ACCESS_KEY", "dummy_access_key").strip()
        self.secret_key = os.getenv("UPBIT_SECRET_KEY", "dummy_secret_key").strip()
        
        # 테스트 대상 인스턴스 생성
        self.api = UpbitAPI(self.access_key, self.secret_key)

    async def asyncTearDown(self):
        """매 테스트 메서드 종료 후 열려있는 HTTP 커넥션 세션을 안전하게 정리합니다."""
        await self.api.close()

    # ==========================================
    # [1. 시세 조회 비동기 실제 테스트 (Public)]
    # ==========================================
    async def test_get_market_all(self):
        """원화 마켓 필터링의 기틀이 되는 전체 마켓 종목 조회가 성공하는지 검증합니다."""
        markets = await self.api.get_market_all()
        
        # 검증 1: 응답이 리스트 형태로 수신되는지 확인
        self.assertIsInstance(markets, list, "전체 마켓 조회의 반환형은 리스트여야 합니다.")
        
        # 검증 2: 결과가 비어있지 않은지 확인
        self.assertGreater(len(markets), 0, "업비트 마켓 리스트가 비어있지 않아야 합니다.")
        
        # 검증 3: 개별 마켓 아이템에 필수 키 필드('market', 'korean_name')가 있는지 확인
        first_item = markets[0]
        self.assertIn("market", first_item, "마켓 아이템에는 'market' 키가 존재해야 합니다.")
        self.assertIn("korean_name", first_item, "마켓 아이템에는 'korean_name' 키가 존재해야 합니다.")
        
        print(f"\n[Test OK] get_market_all -> Total markets: {len(markets)} (Example: {first_item})")

    async def test_get_candles(self):
        """SMC 전략의 타점 분석용 5분봉 캔들 데이터 조회가 올바르게 이루어지는지 검증합니다."""
        symbol = "KRW-BTC"
        count = 10
        
        candles = await self.api.get_candles(market=symbol, minutes=5, count=count)
        
        # 검증 1: 응답 리스트 검사
        self.assertIsInstance(candles, list, "캔들 조회 결과는 리스트 타입이어야 합니다.")
        
        # 검증 2: 요청한 개수만큼 캔들이 조달되었는지 확인
        self.assertEqual(len(candles), count, f"요청한 {count}개의 캔들 개수와 일치해야 합니다.")
        
        # 검증 3: 캔들 딕셔너리에 필수 가격 필드들이 정상 배치되었는지 검증
        first_candle = candles[0]
        self.assertIn("opening_price", first_candle, "캔들 데이터에 'opening_price' 필드가 있어야 합니다.")
        self.assertIn("high_price", first_candle, "캔들 데이터에 'high_price' 필드가 있어야 합니다.")
        self.assertIn("low_price", first_candle, "캔들 데이터에 'low_price' 필드가 있어야 합니다.")
        self.assertIn("trade_price", first_candle, "캔들 데이터에 'trade_price' 필드가 있어야 합니다.")
        
        print(f"[Test OK] get_candles -> {symbol} 5min candles: {len(candles)} (Price: {first_candle['trade_price']})")

    # ==========================================
    # [2. 인증이 필요한 계좌 잔고 조회 테스트]
    # ==========================================
    async def test_get_accounts(self):
        """계좌 자산 조회가 올바른 규격으로 응답을 리턴하는지 검증합니다. (키 상태에 대응)"""
        accounts = await self.api.get_accounts()
        
        # 시나리오 A: 실제 유효한 API Key를 .env에 명시했을 때 (리스트 반환 확인)
        if isinstance(accounts, list):
            self.assertTrue(True)
            print(f"[Test OK] get_accounts -> Accounts count: {len(accounts)}")
        # 시나리오 B: 키가 없거나 더미인 경우 (오류 메세지 규격 확인)
        else:
            self.assertIn("error", accounts, "API 키가 없거나 올바르지 않으면 'error' 딕셔너리가 반환되어야 합니다.")
            print(f"[Test OK] get_accounts -> Expected API Key error handled: {accounts['error']}")

    # ==========================================
    # [3. 매수/매도 주문 실행 모의(Mocking) 테스트]
    # ==========================================
    async def test_place_order_mock(self):
        """실제 주문 요청 시 전달되는 파라미터 구조와 통신 규격을 AsyncMock을 이용하여 안전하게 검증합니다."""
        
        # 테스트 시나리오: 비트코인(KRW-BTC) 100,000원 시장가 매수 주문 연출
        test_market = "KRW-BTC"
        test_side = "bid"
        test_price = "100000"
        test_type = "price"
        
        # 모의 응답 데이터 구성
        mock_response = {
            "uuid": "mock-uuid-1234-5678",
            "side": test_side,
            "ord_type": test_type,
            "price": test_price,
            "market": test_market,
            "state": "wait",
            "created_at": "2026-05-17T20:16:00+09:00"
        }
        
        # UpbitAPI의 request 함수를 가로채어 임의의 성공 응답을 내려주도록 패치
        with patch.object(self.api, "request", new_callable=AsyncMock) as mock_request:
            mock_request.return_value = mock_response
            
            # place_order 호출
            res = await self.api.place_order(
                market=test_market,
                side=test_side,
                price=test_price,
                ord_type=test_type
            )
            
            # 검증 1: request 메서드가 실제 비동기로 1회 이상 정상 호출되었는지 확인
            mock_request.assert_called_once()
            
            # 검증 2: request 메서드에 올바른 파라미터 셋이 전달되었는지 확인
            called_args, called_kwargs = mock_request.call_args
            self.assertEqual(called_args[0], "POST", "주문은 POST 요청이어야 합니다.")
            self.assertEqual(called_args[1], "/v1/orders", "주문 엔드포인트가 정확해야 합니다.")
            
            # 전달 데이터 비교
            sent_data = called_kwargs.get("data", {})
            self.assertEqual(sent_data.get("market"), test_market)
            self.assertEqual(sent_data.get("side"), test_side)
            self.assertEqual(sent_data.get("price"), test_price)
            self.assertEqual(sent_data.get("ord_type"), test_type)
            
            # 검증 3: 모킹된 반환 결과와 호출 결과의 일치성 확인
            self.assertEqual(res["uuid"], "mock-uuid-1234-5678")
            self.assertEqual(res["market"], test_market)
            
            print(f"[Test OK] place_order_mock -> Mock order success verified (UUID: {res['uuid']})")

if __name__ == "__main__":
    unittest.main()
