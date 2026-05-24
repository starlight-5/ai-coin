# -*- coding: utf-8 -*-
"""
업비트 캔들 분석을 통한 FVG(Fair Value Gap) 및 OB(Order Block) 탐지 모듈

SMC(Smart Money Concepts) 전략에서 세력의 거래 흔적이 남는 지지 및 저항 구간을
수학적 차트 공식을 기반으로 실시간 감지합니다.

[핵심 분석 이론]
1. [FVG (Fair Value Gap)]
   - 연속된 3개의 캔들을 분석하여, 1번째 캔들의 고가와 3번째 캔들의 저가 사이에
     가격이 완전히 채워지지 않고 뻥 뚫려있는 '빈 공간(비효율적인 가격 갭)'을 감지합니다.
   - 상승 FVG (Bullish FVG): 세력의 강한 매수세로 가격이 급등할 때 발생하는 갭 ➔ 매수 POI(지지선)로 적용.
     ➔ 공식: 3번째 캔들의 저가 > 1번째 캔들의 고가
   - [품질 필터] 2번째 중심 캔들(임펄스봉)의 몸통이 앞뒤 캔들 평균 몸통의 2배 이상이어야 합니다.
     세력의 강한 개입이 없는 노이즈성 소형 갭은 유효한 FVG로 인정하지 않습니다.
2. [OB (Order Block)]
   - 유효한 FVG가 나타나기 바로 직전 단계에서 개입된 반대 방향의 캔들 구역을 뜻합니다.
     세력이 매수 포지션을 강하게 잡기 전 마지막으로 개인의 투매를 유도한 지지 구역(세력 매집선)입니다.
   - 상승 OB (Bullish OB): 상승 FVG 직전에 위치한 하락 캔들.
     ➔ 진입 구역: 캔들 몸통(open ~ close) 범위만 POI로 사용합니다. (꼬리 제외)
     ➔ 손절 기준: 캔들 꼬리 끝(low)을 벗어나면 손절합니다. (sl_level 필드 참조)
"""

import logging
from typing import List, Dict, Any, Optional, Tuple

from strategy.v1_smc.params import (
    FVG_MIN_SIZE_RATIO, FVG_ATR_MULTIPLIER, ATR_PERIOD,
    OB_DOJI_BODY_RATIO, OB_DOJI_WICK_RATIO,
)

logger = logging.getLogger(__name__)

def _parse_candle(raw: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """
    원시 캔들 데이터에서 고가, 저가, 시가, 종가를 안전하게 추출하여 표준 딕셔너리로 리턴합니다.
    """
    try:
        return {
            "open":  float(raw.get("open", 0.0)),
            "high":  float(raw.get("high", 0.0)),
            "low":   float(raw.get("low", 0.0)),
            "close": float(raw.get("close", 0.0)),
        }
    except (ValueError, TypeError) as e:
        logger.warning(f"[POI] 캔들 파싱 실패: {e} | 원본: {raw}")
        return None

def calculate_atr(candles: List[Dict[str, float]], period: int = ATR_PERIOD) -> Optional[float]:
    """
    TR(True Range)의 단순 이동평균을 사용하여 시장의 실시간 평균 변동폭(ATR)을 계산합니다.
    """
    if len(candles) < period + 1:
        logger.debug(f"[POI] ATR 계산 불가: 캔들 수({len(candles)})가 최소 요건({period + 1})보다 적음")
        return None

    tr_list: List[float] = []
    for i in range(1, len(candles)):
        high       = candles[i]["high"]
        low        = candles[i]["low"]
        prev_close = candles[i - 1]["close"]
        tr = max(
            high - low,
            abs(high - prev_close),
            abs(low  - prev_close),
        )
        tr_list.append(tr)

    return sum(tr_list[-period:]) / period

def detect_fvg(
    candles_raw: List[Dict[str, Any]],
    atr: Optional[float] = None,
    atr_multiplier: float = FVG_ATR_MULTIPLIER,
    min_size_ratio: float = FVG_MIN_SIZE_RATIO,
) -> List[Dict[str, Any]]:
    """
    캔들 데이터 리스트를 순회하며 조건에 충족하는 모든 FVG 관심구역을 탐지하여 리턴합니다.
    """
    candles = [_parse_candle(c) for c in candles_raw]
    candles = [c for c in candles if c is not None]

    use_atr  = atr is not None and atr > 0
    min_gap  = atr * atr_multiplier if use_atr else None
    
    fvg_zones: List[Dict[str, Any]] = []

    # 3개 봉 패턴 탐지를 위해 인덱스 1부터 len-2까지 순회 (i가 중심이 되는 2번째 캔들)
    for i in range(1, len(candles) - 1):
        prev = candles[i - 1]   # 1번째 캔들
        curr = candles[i]       # 2번째 캔들 (임펄스봉 — 세력의 강한 돌파 캔들)
        nxt  = candles[i + 1]   # 3번째 캔들

        # ─── [품질 필터] 임펄스봉(2번째 캔들) 몸통 크기 검증 ───────────────────────────────
        # SMC 이론: FVG를 만드는 2번째 캔들(임펄스봉)은 앞뒤 캔들보다 최소 2배 이상 커야 합니다.
        # 작은 갭이라도 세력의 강한 돌파가 없다면 노이즈성 FVG로 판정하여 무효화합니다.
        curr_body    = abs(curr["close"] - curr["open"])
        prev_body    = abs(prev["close"] - prev["open"])
        nxt_body     = abs(nxt["close"]  - nxt["open"])
        avg_surr_body = (prev_body + nxt_body) / 2

        # avg_surr_body == 0 이면 앞뒤가 십자형 도지 → 임펄스봉이 어떤 크기든 상대적으로 크므로 통과 허용
        impulse_strong = (avg_surr_body == 0) or (curr_body >= avg_surr_body * 2.0)

        # ─── 롱(Long) 진입용 상승 FVG 판단: 3번째 캔들의 저가가 1번째 캔들의 고가보다 위에 있을 때 ───
        if nxt["low"] > prev["high"]:
            gap_bottom = prev["high"]
            gap_top    = nxt["low"]
            gap_size   = gap_top - gap_bottom

            valid = (gap_size >= min_gap) if use_atr else (gap_size / prev["close"] >= min_size_ratio)

            # 갭 크기 조건 + 임펄스봉 강도 조건 모두 충족 시에만 유효 FVG로 등록
            if valid and impulse_strong:
                fvg_zones.append({
                    "type":           "bullish",
                    "type_label":     "Bullish FVG",
                    "top":            gap_top,
                    "bottom":         gap_bottom,
                    "low":            gap_bottom,
                    "high":           gap_top,
                    "mid":            (gap_top + gap_bottom) / 2,
                    "index":          i,
                    "origin":         "fvg",
                    "gap_size":       gap_size,
                    "atr":            atr,
                    "impulse_ratio":  round(curr_body / avg_surr_body, 2) if avg_surr_body > 0 else None,
                })
            elif valid and not impulse_strong:
                logger.debug(
                    f"[POI] Bullish FVG 기각 (임펄스봉 약세): "
                    f"중심봉 몸통 {curr_body:.2f} < 주변 평균 {avg_surr_body:.2f} × 2.0 "
                    f"(비율: {curr_body / avg_surr_body:.2f}배)"
                    if avg_surr_body > 0 else
                    f"[POI] Bullish FVG 기각 (임펄스봉 약세): avg_surr_body=0"
                )

        # ─── 숏(Short)용 하락 FVG 판단: 3번째 고가가 1번째 저가보다 아래에 있을 때 ───
        elif nxt["high"] < prev["low"]:
            gap_top    = prev["low"]
            gap_bottom = nxt["high"]
            gap_size   = gap_top - gap_bottom

            valid = (gap_size >= min_gap) if use_atr else (gap_size / prev["close"] >= min_size_ratio)

            if valid and impulse_strong:
                fvg_zones.append({
                    "type":           "bearish",
                    "type_label":     "Bearish FVG",
                    "top":            gap_top,
                    "bottom":         gap_bottom,
                    "low":            gap_bottom,
                    "high":           gap_top,
                    "mid":            (gap_top + gap_bottom) / 2,
                    "index":          i,
                    "origin":         "fvg",
                    "gap_size":       gap_size,
                    "atr":            atr,
                    "impulse_ratio":  round(curr_body / avg_surr_body, 2) if avg_surr_body > 0 else None,
                })
            elif valid and not impulse_strong:
                logger.debug(
                    f"[POI] Bearish FVG 기각 (임펄스봉 약세): "
                    f"중심봉 몸통 {curr_body:.2f} < 주변 평균 {avg_surr_body:.2f} × 2.0"
                    if avg_surr_body > 0 else
                    f"[POI] Bearish FVG 기각 (임펄스봉 약세): avg_surr_body=0"
                )

    return fvg_zones

def _is_long_wick_doji(candle: Dict[str, float],
                        body_ratio: float = OB_DOJI_BODY_RATIO,
                        wick_ratio: float = OB_DOJI_WICK_RATIO) -> bool:
    """
    캔들이 매매 공방 끝에 아래 또는 위 꼬리가 길게 뻗은 '장꼬리 도지(시세 반전 신호)'인지 판정합니다.
    """
    total_range = candle["high"] - candle["low"]
    if total_range == 0:
        return False

    body = abs(candle["close"] - candle["open"])

    # 조건 1: 몸통이 전체 크기의 40% 이하여야 함 (도지 패턴)
    if body / total_range > body_ratio:
        return False

    upper_wick = candle["high"] - max(candle["open"], candle["close"])
    lower_wick = min(candle["open"], candle["close"]) - candle["low"]
    min_wick_len = body * wick_ratio if body > 0 else total_range * 0.3

    return upper_wick >= min_wick_len or lower_wick >= min_wick_len

def detect_ob(candles_raw: List[Dict[str, Any]], fvg_zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    발견된 FVG 갭을 유도한 배후 캔들(Order Block)을 식별하여 OB 관심구역으로 리턴합니다.

    [OB 구역 정의 — SMC 문서 기준]
    - top / bottom / mid : 캔들 몸통(open ~ close) 범위. POI 터치 판정에 사용합니다.
    - high / low         : 캔들 전체 범위(꼬리 포함). 구조 참조 목적으로 보존합니다.
    - sl_level           : 손절 기준가. Bullish OB = 꼬리 저점(low), Bearish OB = 꼬리 고점(high)
    """
    candles = [_parse_candle(c) for c in candles_raw]
    candles = [c for c in candles if c is not None]

    ob_zones: List[Dict[str, Any]] = []

    for fvg in fvg_zones:
        # FVG 2번째 봉(index)의 1단계 전인 index - 1 이 FVG를 발생시킨 돌파 봉이고,
        # 그 직전의 봉(index - 2)을 주 세력의 호가 개입(OB)으로 정의함.
        ob_index = fvg["index"] - 1
        if ob_index < 0:
            continue

        ob_candle = candles[ob_index]
        is_doji = _is_long_wick_doji(ob_candle)

        if fvg["type"] == "bullish":
            # 1. 음봉 캔들 (세력이 매수 전 최종 투매를 이끌어 낸 봉)
            is_bearish = ob_candle["close"] < ob_candle["open"]
            # 2. 혹은 아래 꼬리가 길게 남은 도지 캔들 (하락 거부)
            lower_wick = min(ob_candle["open"], ob_candle["close"]) - ob_candle["low"]
            upper_wick = ob_candle["high"] - max(ob_candle["open"], ob_candle["close"])
            lower_wick_dominant = is_doji and (lower_wick >= upper_wick)

            if is_bearish or lower_wick_dominant:
                # ── 진입 구역: 몸통(open ~ close)만 POI로 인정 ──────────────────
                # 음봉 기준: open > close → open이 몸통 상단, close가 몸통 하단
                # 도지 fallback: max/min(open, close)로 처리
                body_top    = max(ob_candle["open"], ob_candle["close"])
                body_bottom = min(ob_candle["open"], ob_candle["close"])

                ob_zones.append({
                    "type":       "bullish",
                    "type_label": "Bullish OB",
                    # POI 터치 판정 범위 = 몸통 구간
                    "top":        body_top,
                    "bottom":     body_bottom,
                    "mid":        (body_top + body_bottom) / 2,
                    # 전체 캔들 범위 (꼬리 포함) — 구조 참조용
                    "high":       ob_candle["high"],
                    "low":        ob_candle["low"],
                    # 손절 기준: Bullish OB는 꼬리 저점(low) 이탈 시 손절
                    "sl_level":   ob_candle["low"],
                    "index":      ob_index,
                    "origin":     "ob",
                    "is_doji":    is_doji,
                })
                logger.debug(
                    f"[POI] Bullish OB 등록 ➔ 몸통({body_bottom:.2f} ~ {body_top:.2f}), "
                    f"SL={ob_candle['low']:.2f} (꼬리 저점)"
                )

        elif fvg["type"] == "bearish":
            # 1. 양봉 캔들 (세력이 매도 전 최종 가격을 띄운 봉)
            is_bullish = ob_candle["close"] > ob_candle["open"]
            # 2. 혹은 위 꼬리가 길게 남은 도지 캔들 (상승 거부)
            lower_wick = min(ob_candle["open"], ob_candle["close"]) - ob_candle["low"]
            upper_wick = ob_candle["high"] - max(ob_candle["open"], ob_candle["close"])
            upper_wick_dominant = is_doji and (upper_wick >= lower_wick)

            if is_bullish or upper_wick_dominant:
                # ── 진입 구역: 몸통(open ~ close)만 POI로 인정 ──────────────────
                # 양봉 기준: close > open → close가 몸통 상단, open이 몸통 하단
                body_top    = max(ob_candle["open"], ob_candle["close"])
                body_bottom = min(ob_candle["open"], ob_candle["close"])

                ob_zones.append({
                    "type":       "bearish",
                    "type_label": "Bearish OB",
                    # POI 터치 판정 범위 = 몸통 구간
                    "top":        body_top,
                    "bottom":     body_bottom,
                    "mid":        (body_top + body_bottom) / 2,
                    # 전체 캔들 범위 (꼬리 포함) — 구조 참조용
                    "high":       ob_candle["high"],
                    "low":        ob_candle["low"],
                    # 손절 기준: Bearish OB는 꼬리 고점(high) 이탈 시 손절
                    "sl_level":   ob_candle["high"],
                    "index":      ob_index,
                    "origin":     "ob",
                    "is_doji":    is_doji,
                })
                logger.debug(
                    f"[POI] Bearish OB 등록 ➔ 몸통({body_bottom:.2f} ~ {body_top:.2f}), "
                    f"SL={ob_candle['high']:.2f} (꼬리 고점)"
                )

    return ob_zones

def is_price_in_poi(current_price: float, poi_zones: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    현재의 실시간 가상자산 시세가 지지 관심구역(Bullish POI) 내로 들어왔는지 터치 여부를 가려냅니다.
    """
    for zone in poi_zones:
        if zone["type"] == "bullish":
            # 가격이 POI 구간의 하단(bottom) ~ 상단(top) 범위 내에 있을 때만 터치로 인정
            # ※ 버그 수정: 이전 코드는 bottom 체크가 없어서 POI 구간 아래로 완전히 이탈해도
            #   상단보다 낮기만 하면 무조건 터치로 판정하는 오류가 있었음
            if zone["bottom"] <= current_price <= zone["top"]:
                logger.debug(f"[POI] Bullish POI 터치 감지! 현재가: {current_price:.2f} (구간: {zone['bottom']:.2f} ~ {zone['top']:.2f})")
                return zone
        elif zone["type"] == "bearish":
            # 가격이 POI 구간의 하단(bottom) ~ 상단(top) 범위 내에 있을 때만 터치로 인정 (숏 타점용)
            if zone["bottom"] <= current_price <= zone["top"]:
                logger.debug(f"[POI] Bearish POI 터치 감지! 현재가: {current_price:.2f} (구간: {zone['bottom']:.2f} ~ {zone['top']:.2f})")
                return zone
    return None

def find_nearest_liquidity(current_price: float, candles_raw: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """
    현재가 기준 차트 히스토리 상 가장 근접한 전고점과 전저점(유동성 풀)을 추적합니다. (2차 익절 타겟 활용)
    """
    candles = [_parse_candle(c) for c in candles_raw]
    candles = [c for c in candles if c is not None]

    if not candles:
        return None, None

    # 현재가 위에 배치된 스윙 고가 중 최소치 (가장 가까운 전고점 저항선)
    highs_above = [c["high"] for c in candles if c["high"] > current_price]
    nearest_high = min(highs_above) if highs_above else None

    # 현재가 아래에 배치된 스윙 저가 중 최대치 (가장 가까운 전저점 지지선)
    lows_below = [c["low"] for c in candles if c["low"] < current_price]
    nearest_low = max(lows_below) if lows_below else None

    return nearest_high, nearest_low
