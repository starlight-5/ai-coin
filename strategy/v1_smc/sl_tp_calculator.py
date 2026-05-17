# -*- coding: utf-8 -*-
"""
가상자산 SMC 전략용 동적 손절가(SL), 익절가(TP) 및 매수 수량 계산 모듈

[주요 수학 공식]
1. 진입 수량 (코인 소수점 지원):
   - 1회 거래 손실 한도 = 총 자본금(원화) × 2% (리스크 비율)
   - 매수 수량 = 1회 거래 손실 한도 / |진입가 - 손절가|
   - 예외 필터: 진입금액(수량 × 진입가)이 업비트 최소 한도인 **5,000원** 미만인 경우 진입을 제한합니다.
2. 1차 TP (목표가):
   - TP1 = 진입가 + |진입가 - 손절가| × 2.0 (목표 RR 배율) + 거래 수수료 보정
3. 2차 TP (최종 청산가):
   - 1순위: 현재가 위에 위치한 가장 가까운 전고점 (유동성 저항선)
   - 2순위: 현재가 위에 위치한 하락(Bearish) FVG의 최하단 매도 압력선
   - 3순위: 고정 RR 배율 4.0배
"""

import logging
import math
import numpy as np
from typing import Optional, List, Dict, Any

from strategy.v1_smc.params import (
    TP1_RR_RATIO,
    TP2_RR_RATIO_FALLBACK,
    COMMISSION_RATE,
    MIN_ORDER_KRW,
)
from strategy.v1_smc.poi_detector import find_nearest_liquidity

logger = logging.getLogger(__name__)

def calc_sl_price(candles_entry: List[Dict[str, Any]], direction: str = "long") -> Optional[float]:
    """
    차트 지지 구조(스윙 로우)를 탐색하고 노이즈용 ATR 버퍼를 반영한 구조적 손절가(SL)를 도출합니다.
    """
    if not candles_entry:
        logger.warning("[Calculator] 스윙 SL 계산 실패: 캔들 데이터가 부재합니다.")
        return None

    # 1단계: 최근 14봉 기준 ATR(평균 변동폭) 계산
    try:
        highs  = np.array([float(c.get("high", 0.0)) for c in candles_entry[-14:]])
        lows   = np.array([float(c.get("low", 0.0)) for c in candles_entry[-14:]])
        closes = np.array([float(c.get("close", 0.0)) for c in candles_entry[-14:]])

        tr1 = highs - lows
        tr2 = np.abs(highs - np.roll(closes, 1))
        tr3 = np.abs(lows  - np.roll(closes, 1))
        tr  = np.maximum(np.maximum(tr1, tr2), tr3)[1:]
        atr = float(np.mean(tr)) if len(tr) > 0 else 0.0
    except Exception:
        atr = 0.0

    # 2단계: 최근 10봉 구간 내 스윙 구조 탐색하여 구조적 지지선 획득
    try:
        lookback = min(10, len(candles_entry))
        recent_candles = candles_entry[-lookback:]

        if direction == "long":
            # 롱 진입 시: 최근 스윙 로우(눌림 저가) 아래에 호가 노이즈 버퍼(ATR의 30%)를 차감하여 손절가 설정
            swing_low = min(float(c.get("low", 0.0)) for c in recent_candles)
            atr_buffer = atr * 0.3 if atr > 0 else swing_low * 0.012
            sl = swing_low - atr_buffer
        else:
            # 숏 진입 시 (필요 시 활용): 최근 스윙 하이 위에 ATR 버퍼를 가산하여 설정
            swing_high = max(float(c.get("high", 0.0)) for c in recent_candles)
            atr_buffer = atr * 0.3 if atr > 0 else swing_high * 0.012
            sl = swing_high + atr_buffer

        logger.info(f"[Calculator] 손절가(SL) 산출 ➔ {sl:.2f}원 (ATR 버퍼: {atr_buffer:.2f}원 적용)")
        return sl

    except (ValueError, TypeError) as e:
        logger.error(f"[Calculator] SL 산출 중 예외 발생: {e}")
        return None

def calc_qty(total_capital: float, risk_ratio: float, entry_price: float, sl_price: float) -> float:
    """
    2% 리스크 제한 기준에 맞추어 매수할 코인 수량을 동적으로 계산합니다. (업비트 5000원 규정 적용)
    
    Args:
        total_capital (float): 현재 총 보유 자산 (KRW)
        risk_ratio (float): 1회당 허용 손실 비율 (예: 0.02)
        entry_price (float): 진입 가격
        sl_price (float): 산출된 손절 가격
        
    Returns:
        float: 소수점 4자리로 절사된 최종 매수 수량 (진입금 미달 시 0.0)
    """
    risk_per_trade = total_capital * risk_ratio  # 1회 거래당 최대 감당할 손실 예산
    price_diff = abs(entry_price - sl_price)

    if price_diff == 0:
        logger.error("[Calculator] 손절가와 진입가가 동일하여 수량을 산출할 수 없습니다.")
        return 0.0

    # 수량 계산 (소수점 자리가 가능하므로 실수 연산 수행 후 소수점 4자리 이하 버림)
    qty = risk_per_trade / price_diff
    qty_truncated = math.floor(qty * 10000) / 10000.0

    # 마진 버퍼 적용: 급변하는 실시간 시장가 매수를 위해 예수금 총액의 95% 한도 내로만 진입 가능
    max_affordable_qty = (total_capital * 0.95) / entry_price
    max_affordable_qty_truncated = math.floor(max_affordable_qty * 10000) / 10000.0

    final_qty = min(qty_truncated, max_affordable_qty_truncated)

    # 안전 필터: 진입하려는 최종 원화 총액이 업비트 주문 최소 한도(5,000 KRW) 미만인 경우 진입 불허
    order_amount = final_qty * entry_price
    if order_amount < MIN_ORDER_KRW:
        logger.warning(
            f"[Calculator] 자금 한도 부족으로 진입 취소 ➔ "
            f"주문 예정액: {order_amount:,.1f}원 < 업비트 최소 주문 기준: {MIN_ORDER_KRW:,.1f}원"
        )
        return 0.0

    logger.info(
        f"[Calculator] 최종 수량 산출 ➔ {final_qty}개 "
        f"(예정금액: {order_amount:,.1f}원, 감당 리스크 예산: {risk_per_trade:,.1f}원)"
    )
    return final_qty

def calc_tp1(entry_price: float, sl_price: float, rr: float = TP1_RR_RATIO, commission: float = COMMISSION_RATE) -> float:
    """
    1차 익절 가격(TP1)을 산출합니다. 거래소 왕복 수수료를 차감하고도 순수한 RR 배율을 유지할 수 있도록 보정합니다.
    """
    risk_size = abs(entry_price - sl_price)
    reward    = risk_size * rr
    
    # 왕복 수수료 보정
    commission_cost = entry_price * commission
    
    tp1 = entry_price + reward + commission_cost
    logger.info(f"[Calculator] TP1 산출 ➔ {tp1:.2f}원 (목표 RR: {rr}배, 보정수수료: {commission_cost:.2f}원)")
    return tp1

def calc_tp2(
    entry_price: float,
    sl_price: float,
    candles_poi: List[Dict[str, Any]],
    bearish_fvg_zones: Optional[List[Dict[str, Any]]] = None,
    fallback_rr: float = TP2_RR_RATIO_FALLBACK,
) -> float:
    """
    2차 익절 가격(TP2)을 동적으로 산출합니다. (이전 고점 저항 ➔ 매도 FVG 저항 ➔ 고정 4배 순 적용)
    """
    risk_size = abs(entry_price - sl_price)

    # 1순위: 차트 내 가장 인접한 이전 고점 저항선 (유동성 풀)
    nearest_high, _ = find_nearest_liquidity(entry_price, candles_poi)
    if nearest_high and nearest_high > entry_price:
        if nearest_high >= entry_price + risk_size * 1.2:
            logger.info(f"[Calculator] TP2 확정 (1순위 스윙 고점 저항선): {nearest_high:.2f}원")
            return nearest_high

    # 2순위: 위에 놓인 하락(저항) FVG의 하단선
    if bearish_fvg_zones:
        candidates = [
            z for z in bearish_fvg_zones
            if z["type"] == "bearish" and z["bottom"] > entry_price
        ]
        if candidates:
            nearest_fvg = min(candidates, key=lambda z: z["bottom"])
            logger.info(f"[Calculator] TP2 확정 (2순위 저항 FVG 하단선): {nearest_fvg['bottom']:.2f}원")
            return nearest_fvg["bottom"]

    # 3순위: 고정 RR 배율 4.0배 적용 (Fallback)
    tp2_fallback = entry_price + risk_size * fallback_rr
    logger.info(f"[Calculator] TP2 확정 (3순위 고정 {fallback_rr}배): {tp2_fallback:.2f}원")
    return tp2_fallback
