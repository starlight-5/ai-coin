# -*- coding: utf-8 -*-
"""
SMC 전략 봇의 현재 상태(BotState) 및 포지션, 통계 데이터 모델 정의 모듈

상태 머신(State Machine) 패턴을 사용하여 봇의 라이프사이클을 체계적으로 감시하고 상태 전이를 보장합니다.

[상태 전이 흐름]
1. IDLE (대기) ➔ 봇 시작 시 초기 상태
2. MONITORING (감시) ➔ 5분봉 기준 지지 POI 구역 설정 및 터치 감시
3. STANDBY (진입 신호 대기) ➔ 5분봉 POI 터치 후 1분봉 정밀 진입 신호 대기 (조건 만족 시 즉시 진입)
4. IN_POSITION (포지션 보유) ➔ 매수 주문 체결 완료, 실시간 익절(TP) 및 손절(SL) 감시
5. COOLDOWN (일시 대기) ➔ 포지션 청산 후 일일 손실율 검증 및 계좌 잔고 갱신 대기
6. SHUTDOWN (영구 중단) ➔ 일일 최대 손실율 초과(킬 스위치 발동) 시 진입 차단 및 즉시 가동 중단
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional

class BotState(Enum):
    """봇의 운영 단계를 관리하는 열거형(Enum) 클래스입니다."""
    
    # 초기화 및 준비 단계
    IDLE = "IDLE"
    
    # 1단계: 5분봉 POI를 감지하며 실시간 가격이 들어오기를 기다리는 감시 단계
    MONITORING = "MONITORING"
    
    # 2단계: 5분봉 POI 터치 후, 1분봉 POI를 추적하며 실시간 진입 신호를 대기하는 단계
    STANDBY = "STANDBY"
    
    # 3단계: 매수 주문이 확정 체결되어 가상자산을 보유 중인 포지션 보유 단계
    IN_POSITION = "IN_POSITION"
    
    # 4단계: 포지션 청산 완료 직후 계좌 자산을 재계산하고 잠시 휴식하는 단계
    COOLDOWN = "COOLDOWN"
    
    # 킬 스위치 긴급 셧다운 단계 (이후에는 모든 거래가 정지됨)
    SHUTDOWN = "SHUTDOWN"

@dataclass
class PositionInfo:
    """
    현재 봇이 보유하고 있는 코인 포지션의 디테일 정보를 담는 데이터 모델 클래스입니다.
    """
    # 거래 마켓 코드 (예: "KRW-BTC")
    symbol: str = ""
    
    # 진입 당시 평균 매수 단가 (원화 기준)
    entry_price: float = 0.0
    
    # 매수 주문을 통해 취득한 총 수량 (코인은 소수점 가능 ➔ float 처리)
    total_qty: float = 0.0
    
    # 청산 후 남은 수량 (1차 TP 도달 시 절반을 덜고 남은 수량 ➔ float 처리)
    remaining_qty: float = 0.0
    
    # 현재 손절 적용 가격 (Breakeven에 의해 트레일링 됨)
    sl_price: float = 0.0

    # 진입 직후의 최초 손절 가격 (트레일링 스탑 계산용)
    initial_sl_price: float = 0.0
    
    # 1차 익절(수익 실현) 목표 단가
    tp1_price: float = 0.0
    
    # 2차 익절(최종 청산) 목표 단가
    tp2_price: float = 0.0
    
    # 1차 익절 도달 및 트레일링 스탑 작동 여부
    tp1_hit: bool = False
    
    # 업비트 주문 UUID (주문 조회 및 취소 시 사용)
    order_uuid: str = ""
    
    # 진입 시 계산된 AI 피처 데이터 셋 (학습 데이터 수집용)
    features: Optional[dict] = None

@dataclass
class DailyStats:
    """
    하루 동안의 매매 실적 및 킬 스위치 판단을 위한 누적 통계 데이터 모델입니다.
    """
    # 봇 기동 시점의 원화 계좌 총자산 스냅샷 (원화 + 보유 자산 합산)
    starting_balance: float = 0.0
    
    # 실시간 업데이트되는 현재 계좌 총자산
    current_balance: float = 0.0
    
    # 누적 거래 횟수
    trade_count: int = 0
    
    # 누적 실현 손익금 (KRW)
    realized_pnl: float = 0.0
    
    @property
    def drawdown_ratio(self) -> float:
        """
        초기 시작 자금 대비 현재 누적 손익 비율(Drawdown)을 리턴합니다.
        손실 중일 경우 음수(-) 값을 나타냅니다.
        """
        if self.starting_balance == 0.0:
            return 0.0
        return (self.current_balance - self.starting_balance) / self.starting_balance
