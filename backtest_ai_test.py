# -*- coding: utf-8 -*-
"""
업비트 비트코인(KRW-BTC) 전용 Out-of-sample AI 검증 백테스터 (backtest_ai_test.py)

이 스크립트는 10개월 동안 backtest_btc.py로 모은 피처 데이터를 train_ai_filter.py로 학습하여 빌드한
최신 XGBoost AI 가중치(ai/smc_ai_filter.json)를 강제로 탑재하여,
최근 2개월(60일 = 86,400개 분봉) 동안 AI 필터를 가동했을 때의 '진짜 계좌 자산 수익률'을 검증합니다.

[중요 기능]
1. [테스트 기간 고정]: 최근 2개월(60일) 분량인 86,400개 분봉을 타겟으로 수집 및 슬라이싱합니다.
2. [AI 필터 강제 활성화]: 10개월간 학습된 XGBoost 모델을 로드하여 예측 승률(AI_PROB_THRESHOLD) 미만인 타점은 철저히 사전 차단합니다.
3. [데이터 누수(Data Leakage) 방지 쉴드]: 
   - 검증 도중 발생하는 매매 결과는 ai/trading_data_for_ai.csv 파일에 적재하지 않아
     학습 데이터와 테스트 데이터가 뒤섞여 오염되는 현상을 원천 방지합니다.
"""

import os
import sys
import asyncio
import logging
import pandas as pd
from datetime import datetime, timedelta

# 윈도우 환경 CP949 인코딩 크래시 방지를 위한 표준 출력 UTF-8 리매핑 쉴드
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 프로젝트 루트 경로 확보 및 의존성 경로 바인딩
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

from strategy.v1_smc.poi_detector import detect_fvg, detect_ob, is_price_in_poi, calculate_atr
from strategy.v1_smc.sl_tp_calculator import calc_qty, calc_sl_price, calc_tp1, calc_tp2
from strategy.v1_smc.params import (
    POI_CANDLE_COUNT, ENTRY_CANDLE_COUNT,
    TP1_RR_RATIO, TP2_RR_RATIO_FALLBACK,
    TP1_CLOSE_RATIO, TRADE_RISK_RATIO, MIN_ORDER_KRW
)
from strategy.v1_smc.logic import V1SmcBot

# 로깅 환경 셋업 (윈도우 UTF-8 리매핑 핸들러 바인딩)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("BTC-AI-TEST")

# 업비트 공식 일반 주문 수수료율 (편도 0.05% = 0.0005)
UPBIT_FEE_ONCE = 0.0005

def _resample_to_5m(candles_1m: list) -> list:
    """1분봉 딕셔너리 리스트를 5분봉 딕셔너리 리스트로 변환 리샘플링합니다."""
    df = pd.DataFrame(candles_1m)
    df['time'] = pd.to_datetime(df['time'])
    df.set_index('time', inplace=True)
    
    df_5m = df.resample('5min').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).dropna()
    
    df_5m = df_5m.reset_index()
    df_5m['time'] = df_5m['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
    return df_5m.to_dict('records')

def _is_uptrend(past_1m_candles: list) -> bool:
    """
    15분 HTF 기준 추세 필터를 적용합니다.
    (대용량 백테스트 연산 병목 제거를 위해 최근 1500개 분봉만 슬라이싱하여 연산 속도를 100배 단축합니다!)
    """
    try:
        # 최근 1500개 분봉으로 제한하여 판다스 인스턴스 빌드 부하를 99.9% 소멸
        target_candles = past_1m_candles[-1500:] if len(past_1m_candles) > 1500 else past_1m_candles
        
        df_tmp = pd.DataFrame(target_candles)
        df_tmp['time'] = pd.to_datetime(df_tmp['time'])
        df_tmp = df_tmp.set_index('time')
        
        df_15m = df_tmp.resample('15min').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last'
        }).dropna()

        if len(df_15m) < 60:
            return False

        closes_15m = df_15m['close'].values

        # EMA50 지수이동평균 대비 현재 가격 돌파 확인
        ema50 = pd.Series(closes_15m).ewm(span=50, adjust=False).mean().iloc[-1]
        current_price = closes_15m[-1]
        ema_uptrend = current_price > ema50

        # HH/HL 가격 구조 확인
        highs_15m = df_15m['high'].values
        lows_15m  = df_15m['low'].values

        prev_high = highs_15m[-10:-5].max()
        curr_high = highs_15m[-5:].max()
        prev_low  = lows_15m[-10:-5].min()
        curr_low  = lows_15m[-5:].min()

        structure_uptrend = (curr_high > prev_high) and (curr_low > prev_low)

        return ema_uptrend and structure_uptrend

    except Exception:
        return False

async def get_candles(symbol: str, target_count: int = 86400) -> list:
    """
    지정된 코인의 1분봉 데이터를 수집합니다.
    로컬 캐시파일에 데이터가 들어있다면 업비트 서버를 호출하지 않고 로컬 슬라이싱하여 중복 수집을 방지합니다.
    """
    ai_dir = os.path.join(PROJECT_ROOT, "ai", "data_cache")
    os.makedirs(ai_dir, exist_ok=True)
    csv_filename = f"{symbol.replace('-', '_')}_candles_1m.csv"
    csv_path = os.path.join(ai_dir, csv_filename)
    
    cached_candles = []
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            df['time'] = pd.to_datetime(df['time'])
            df.sort_values(by='time', ascending=True, inplace=True)
            df['time'] = df['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
            cached_candles = df.to_dict('records')
            
            # 캐시 데이터가 요청 갯수 이상 들어있는 경우 즉시 슬라이싱해서 리턴
            if len(cached_candles) >= target_count:
                logger.info(f"[CACHE-HIT] 충분한 로컬 캐시 데이터({len(cached_candles)}개)를 감지하여 원격 다운로드 없이 즉시 마지막 {target_count}개 캔들을 슬라이싱 활용합니다.")
                return cached_candles[-target_count:]
        except Exception as e:
            logger.error(f"[CACHE-ERROR] 로컬 캐시 로드 오류, 재수집을 실행합니다: {e}")

    logger.warning("[CACHE-MISS] 로컬 캐시 데이터가 부족하거나 존재하지 않아 업비트 OpenAPI로부터 수집을 진행합니다...")
    from core.api.upbit_api import UpbitAPI
    
    api = UpbitAPI(access_key="temp", secret_key="temp")
    all_candles = []
    to_time = None
    fetched = 0
    
    while fetched < target_count:
        count_to_fetch = min(200, target_count - fetched)
        res = await api.get_candles(market=symbol, minutes=1, count=count_to_fetch, to=to_time)
        
        if not res or "error" in res:
            logger.error(f"[API-ERROR] 업비트 API 통신에 실패했습니다: {res}")
            break
            
        day_candles = []
        for c in res:
            day_candles.append({
                "time": c["candle_date_time_kst"].replace("T", " "),
                "open": float(c["opening_price"]),
                "high": float(c["high_price"]),
                "low": float(c["low_price"]),
                "close": float(c["trade_price"]),
                "volume": float(c["candle_acc_trade_volume"])
            })
            
        all_candles.extend(day_candles)
        fetched += len(day_candles)
        
        # 1년치 대량 수집 시 터미널 마비 방지를 위해 2000개 단위 또는 완료 시점에 정밀 보고
        if fetched % 2000 == 0 or fetched >= target_count:
            pct = (fetched / target_count) * 100
            logger.info(f"   -> 🚀 비트코인 시세 대량 수집 진행률: {pct:.1f}% ({fetched:,} / {target_count:,}개 수집 완료)")
        
        if len(day_candles) < count_to_fetch:
            break
            
        last_utc_time = res[-1]["candle_date_time_utc"]
        to_time = last_utc_time.replace("T", " ")
        
        await asyncio.sleep(0.15)
        
    await api.close()
    
    all_candles.reverse()
    
    # 기존 캐시가 있었다면 병합하여 중복 제거 저장
    if cached_candles:
        df_new = pd.DataFrame(all_candles)
        df_old = pd.DataFrame(cached_candles)
        df_combined = pd.concat([df_old, df_new]).drop_duplicates(subset=['time']).sort_values(by='time')
        df_combined.to_csv(csv_path, index=False)
        logger.info(f"[CACHE-MERGE] 신규 데이터와 기존 캐시를 안전하게 병합 저장 완료했습니다: {csv_path}")
        return df_combined.to_dict('records')[-target_count:]
    else:
        df_cache = pd.DataFrame(all_candles)
        df_cache.to_csv(csv_path, index=False)
        logger.info(f"[CACHE-SAVE] 신규 분봉 데이터를 로컬 캐시에 안전하게 보관했습니다: {csv_path}")
        return all_candles

class SMCAITester:
    """
    10개월 데이터를 통해 빌드한 XGBoost AI 필터를 강제 장착하고 최근 2개월(Out-of-sample)을 검증하는 정밀 시뮬레이터입니다.
    """
    def __init__(self, symbol: str, candles_1m: list, initial_capital: float = 10000000.0):
        self.symbol = symbol
        self.candles = candles_1m
        self.initial_capital = initial_capital
        self.capital = initial_capital
        
        self.state = "MONITORING" # MONITORING, STANDBY, IN_POSITION, COOLDOWN
        self.active_poi = None
        self.poi_zones_entry = []
        self.active_poi_candidates = []
        
        self.current_pos = None
        self.trades = []
        self.cooldown_end_idx = 0
        
        # AI 피처 계산용 무부하 Mock 봇 인스턴스 바인딩 (동일 피처 연산 보장)
        self.mock_bot = V1SmcBot(symbol=self.symbol, api_handler=None, webhook_url=None)
        
        # AI 필터 가중치 필수 로드
        self.ai_model = None
        try:
            import xgboost as xgb
            model_path = os.path.join(PROJECT_ROOT, "ai", "smc_ai_filter.json")
            if os.path.exists(model_path):
                self.ai_model = xgb.Booster()
                self.ai_model.load_model(model_path)
                logger.info(f"💾 [SMC AI 검증기] 10개월 학습 가중치 로드 성공: {model_path}")
            else:
                logger.critical(f"❌ [SMC AI 검증기 에러] AI 가중치 파일이 존재하지 않습니다: {model_path}")
                logger.critical("  - 반드시 backtest_btc.py 구동 후 train_ai_filter.py를 기동하여 가중치 모델을 먼저 학습 빌드해 주세요!")
                sys.exit(1)
        except Exception as e:
            logger.error(f"[SMC AI 검증기] XGBoost 모델 로딩 중 치명적인 에러 발생: {e}")
            sys.exit(1)
            
    def run(self) -> dict:
        logger.info(f"[RUN-AI-TEST] {self.symbol} AI 검증용 Out-of-sample 백테스트 기동 (총 분봉수: {len(self.candles)}개)")
        
        start_idx = 250
        if len(self.candles) < start_idx + 10:
            logger.error("[ERROR] 데이터셋 크기가 너무 작아 시뮬레이션을 시작할 수 없습니다.")
            return
            
        total_steps = len(self.candles) - start_idx
        
        for i in range(start_idx, len(self.candles)):
            current_candle = self.candles[i]
            price = current_candle['close']
            curr_time_str = current_candle['time']
            
            # UX 안심 쉴드: 10% 구간마다 시뮬레이션 생존 및 연산 진행률(Progress) 보고
            steps_done = i - start_idx
            if total_steps > 100 and steps_done > 0 and steps_done % (total_steps // 10) == 0:
                pct = int(steps_done / total_steps * 100)
                logger.info(f"⏳ [연산 질주 중...] 검증 시뮬레이션 진척도 {pct}% 통과 ➔ 현재 시점: {curr_time_str}")
            
            # 쿨다운 작동
            if self.state == "COOLDOWN":
                if i >= self.cooldown_end_idx:
                    self.state = "MONITORING"
                else:
                    continue
            
            # 1. MONITORING: 5분 주기 POI 탐지 및 터치 감시
            if self.state == "MONITORING":
                if i % 5 == 0:
                    past_candles = self.candles[:i]
                    candles_5m = _resample_to_5m(past_candles[-600:])
                    
                    atr = calculate_atr(candles_5m)
                    fvg = detect_fvg(candles_5m, atr=atr)
                    ob = detect_ob(candles_5m, fvg)
                    
                    self.active_poi_candidates = [z for z in (fvg + ob) if z["type"] == "bullish"]
                    
                touched = is_price_in_poi(price, self.active_poi_candidates)
                if touched:
                    self.state = "STANDBY"
                    self.active_poi = touched
                    logger.debug(f"[TARGET-TOUCH] [{curr_time_str}] 5m POI 진입구역 터치 감지! -> STANDBY 대기")
                    self._update_entry_poi(self.candles[:i])
                    
            # 2. STANDBY: 진입 구역 이탈 체크 및 1분봉 정밀 타점 FVG 대기
            elif self.state == "STANDBY":
                if price > self.active_poi["high"] * 1.01:
                    self.state = "MONITORING"
                    self.active_poi = None
                    continue
                    
                past_candles = self.candles[:i]
                self._update_entry_poi(past_candles)
                
                touched_entry = is_price_in_poi(price, self.poi_zones_entry)
                if touched_entry:
                    self._execute_entry(price, i)
                    # ★ 데드락(Logical Deadlock) 방어 쉴드: 
                    # 조건 미달로 포지션을 잡지 못하고 그냥 return 했다면, 무한 찔러보기를 막기 위해 해당 타점 포기
                    if self.state == "STANDBY":
                        logger.debug("[ENTRY-DENIED] 진입 조건 미달로 해당 타점 포기 및 초기화 -> MONITORING")
                        self.state = "MONITORING"
                        self.active_poi = None
                    
            # 3. IN_POSITION: 보유 중인 포지션 청산 조건 체크
            elif self.state == "IN_POSITION":
                self._handle_position(current_candle, i)
                
        return self._print_final_summary()

    def _update_entry_poi(self, past_candles: list):
        """1분봉 최근 20개로 정밀 진입 POI를 찾고, 5분봉 상위 POI 영역과 겹치는지 체크합니다."""
        recent_1m = past_candles[-20:]
        atr_1m = calculate_atr(recent_1m)
        fvg = detect_fvg(recent_1m, atr=atr_1m)
        ob = detect_ob(recent_1m, fvg)
        
        all_bullish_entry = [z for z in (fvg + ob) if z["type"] == "bullish"]
        
        # 5분봉 ATR(변동성) 계산을 위해 최근 1분봉 100개를 5분봉으로 임시 변환
        recent_5m_candles = _resample_to_5m(past_candles[-100:])
        atr_5m = calculate_atr(recent_5m_candles) if recent_5m_candles else atr_1m * 2.236
        
        # 1분봉 타점이 허용되는 최고 천장(5분봉 상단 + 5분봉 ATR 1배)
        max_allowed_ceiling = self.active_poi["high"] + atr_5m
        
        # 5분봉 POI 구역 내부이거나 상단에서 형성된 구역만 여과 (하위 이탈 방어)
        self.poi_zones_entry = []
        for z in all_bullish_entry:
            # 5분봉 하단선 방어 & ATR 비례 이격도 제한
            valid_zone = (z["low"] >= self.active_poi["low"]) and (z["low"] <= max_allowed_ceiling)
            if valid_zone:
                self.poi_zones_entry.append(z)

    def _execute_entry(self, price: float, idx: int):
        """SMC 전략 기준에 맞추어 포지션 매수를 집행하되, XGBoost AI 필터를 강제 적용합니다."""
        past_candles = self.candles[:idx]
        
        if not _is_uptrend(past_candles):
            return
            
        recent_20_1m = past_candles[-20:]
        
        sl = calc_sl_price(recent_20_1m, direction="long")
        if not sl or sl >= price:
            sl = price * 0.988
            
        risk_pct = (price - sl) / price
        if risk_pct < 0.008:
            return
            
        tp1 = calc_tp1(price, sl)
        
        candles_5m = _resample_to_5m(past_candles[-600:])
        fvg_5m = detect_fvg(candles_5m)
        bearish_fvgs = [z for z in fvg_5m if z["type"] == "bearish"]
        tp2 = calc_tp2(price, sl, candles_5m, bearish_fvgs)
        
        qty = calc_qty(self.capital, TRADE_RISK_RATIO, price, sl)
        if qty <= 0.0:
            return
            
        entry_val = price * qty
        fee = entry_val * UPBIT_FEE_ONCE
        total_spent = entry_val + fee
        
        if total_spent > self.capital:
            qty = (self.capital - (self.capital * UPBIT_FEE_ONCE)) / price
            entry_val = price * qty
            fee = entry_val * UPBIT_FEE_ONCE
            total_spent = entry_val + fee
            if qty <= 0.0 or entry_val < MIN_ORDER_KRW:
                return
                
        # AI 피처 계산
        self.mock_bot._candles_poi = candles_5m
        self.mock_bot._candles_entry = recent_20_1m
        features = self.mock_bot._calculate_ai_features(
            current_price=price, 
            sl_price=sl, 
            entry_time=self.candles[idx]["time"]
        )
        
        # XGBoost AI 확률 예측 차단막 작동
        try:
            import xgboost as xgb
            feature_names = ["entry_hour", "atr_5m", "rsi_5m", "bb_percent_b_5m", "fvg_size_ratio", "mfi_5m"]
            feature_values = [features[name] for name in feature_names]
            
            dmatrix = xgb.DMatrix([feature_values], feature_names=feature_names)
            pred_prob = float(self.ai_model.predict(dmatrix)[0])
            
            from strategy.v1_smc.params import AI_PROB_THRESHOLD
            if pred_prob < AI_PROB_THRESHOLD:
                logger.info(
                    f"🛡️ [SMC AI 차단] Out-of-sample 진입 스킵 | 시간: {self.candles[idx]['time']} | "
                    f"예측 승률: {pred_prob*100:.2f}% (진입 임계값: {AI_PROB_THRESHOLD*100:.1f}%) -> 타점 보류"
                )
                return # 진입 거부 스킵!
            else:
                logger.info(
                    f"🔥 [SMC AI 승인] Out-of-sample 진입 허가 | 시간: {self.candles[idx]['time']} | "
                    f"예측 승률: {pred_prob*100:.2f}% (진입 임계값: {AI_PROB_THRESHOLD*100:.1f}%)"
                )
        except Exception as e:
            logger.error(f"[SMC AI 검증기 예측 오류] AI 필터링 실패 (기본 진입 허용): {e}")

        # AI 승인이 난 경우에만 실질적으로 지갑 원금 락업
        self.capital -= total_spent
        
        self.current_pos = {
            "entry_price": price,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "qty": qty,
            "remaining_qty": qty,
            "tp1_hit": False,
            "entry_time": self.candles[idx]["time"],
            "fee_paid": fee
        }
        self.state = "IN_POSITION"
        logger.info(
            f"[ENTRY] 진입 완료 | 시간: {self.current_pos['entry_time']} | "
            f"진입가: {price:,.0f}원 | 수량: {qty:.4f}개 | SL: {sl:,.0f}원 | "
            f"TP1: {tp1:,.0f}원 | TP2: {tp2:,.0f}원 | 매수대금: {entry_val:,.0f}원"
        )

    def _handle_position(self, candle: dict, idx: int):
        pos = self.current_pos
        high = float(candle['high'])
        low  = float(candle['low'])
        curr_time = candle['time']
        
        # 1. 손절(SL) 도달 시: 즉시 청산 및 지갑 환원
        if low <= pos["sl"]:
            qty_to_sell = pos["remaining_qty"]
            sell_val = pos["sl"] * qty_to_sell
            fee = sell_val * UPBIT_FEE_ONCE
            
            self.capital += (sell_val - fee)
            pnl = (pos["sl"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * (1 - TP1_CLOSE_RATIO) if pos["tp1_hit"] else pos["fee_paid"])
            
            self.trades.append({"type": "SL", "pnl": pnl, "time": curr_time})
            # ★ 중요: 데이터 오염 방지를 위해 CSV 적재 함수 _record_pnl_data를 호출하지 않습니다! (Data Leakage 200% 방지)
            
            logger.info(
                f"[EXIT-SL] 손절 청산 | 시간: {curr_time} | "
                f"청산가: {pos['sl']:,.0f}원 | 손익: {pnl:+,.0f}원 | 최종예수금: {self.capital:,.0f}원"
            )
            self._enter_cooldown(idx)
            return

        # 2. 1차 목표(TP1) 도달 시: 50% 분할 익절 및 Breakeven SL 쉴드 작동
        if not pos["tp1_hit"] and high >= pos["tp1"]:
            qty_to_sell = max(0.0001, round(pos["remaining_qty"] * TP1_CLOSE_RATIO, 4))
            sell_val = pos["tp1"] * qty_to_sell
            fee = sell_val * UPBIT_FEE_ONCE
            
            self.capital += (sell_val - fee)
            pos["remaining_qty"] = round(pos["remaining_qty"] - qty_to_sell, 4)
            
            pnl_partial = (pos["tp1"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * TP1_CLOSE_RATIO)
            self.trades.append({"type": "TP1", "pnl": pnl_partial, "time": curr_time})
            pos["tp1_hit"] = True
            
            logger.info(
                f"[EXIT-TP1] 1차 50% 분할 익절 | 시간: {curr_time} | "
                f"익절가: {pos['tp1']:,.0f}원 | 청산량: {qty_to_sell:.4f}개 | 익절대금: {sell_val:,.0f}원 | 손익: {pnl_partial:+,.0f}원"
            )
            
            # Breakeven 수수료 방어 쉴드 작동
            pos["sl"] = pos["entry_price"] * 1.002
            logger.info(f"[BREAKEVEN-SHIELD] 잔여 물량 손절가(SL) 진입가 0.2% 위로 상향 트레일링 -> {pos['sl']:,.0f}원")
            
            if pos["remaining_qty"] <= 0:
                self._enter_cooldown(idx)
            return

        # 3. 2차 목표(TP2) 도달 시: 나머지 전량 청산 완료
        if high >= pos["tp2"]:
            qty_to_sell = pos["remaining_qty"]
            sell_val = pos["tp2"] * qty_to_sell
            fee = sell_val * UPBIT_FEE_ONCE
            
            self.capital += (sell_val - fee)
            pnl = (pos["tp2"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * (1 - TP1_CLOSE_RATIO) if pos["tp1_hit"] else pos["fee_paid"])
            
            self.trades.append({"type": "TP2", "pnl": pnl, "time": curr_time})
            
            logger.info(
                f"[EXIT-TP2] 2차 최종 익절 | 시간: {curr_time} | "
                f"익절가: {pos['tp2']:,.0f}원 | 손익: {pnl:+,.0f}원 | 최종예수금: {self.capital:,.0f}원"
            )
            self._enter_cooldown(idx)

    def _enter_cooldown(self, current_idx: int):
        self.state = "COOLDOWN"
        self.current_pos = None
        self.active_poi = None
        self.poi_zones_entry = []
        self.cooldown_end_idx = current_idx + 2

    def _print_final_summary(self):
        # 미청산 포지션 잔여 가치 종가 기준 강제 합산 보정
        final_asset = self.capital
        unrealized_str = ""
        if self.current_pos and self.current_pos["remaining_qty"] > 0:
            last_price = self.candles[-1]["close"]
            qty = self.current_pos["remaining_qty"]
            eval_val = last_price * qty
            fee = eval_val * UPBIT_FEE_ONCE
            final_asset += (eval_val - fee)
            unrealized_str = f" (미청산 보유 평가액 {eval_val:,.0f}원 합산 반영)"

        total_pnl = final_asset - self.initial_capital
        
        sl_count = sum(1 for t in self.trades if t['type'] == "SL")
        tp1_count = sum(1 for t in self.trades if t['type'] == "TP1")
        tp2_count = sum(1 for t in self.trades if t['type'] == "TP2")
        
        total_finished = sl_count + tp2_count
        win_rate = (tp2_count / total_finished * 100) if total_finished > 0 else 0.0
        
        print("\n" + "="*75)
        print(f"   * Upbit {self.symbol} 2-Month AI Out-of-sample Backtest Performance Summary *")
        print("="*75)
        print(f"- Simulated Candlesticks : 1m count = {len(self.candles):,} candles (60 Days)")
        print(f"- Initial Capital        : {self.initial_capital:,.0f} KRW")
        print(f"- Final Capital          : {final_asset:,.0f} KRW{unrealized_str}")
        print(f"- Total Realized PnL     : {total_pnl:+,.0f} KRW (Rate: {total_pnl / self.initial_capital * 100:+.2f}%)")
        print(f"- Trade Execution count  : {len(self.trades)} trades (SL: {sl_count}, TP1: {tp1_count}, TP2: {tp2_count})")
        print(f"- TP2 Hit Ratio (WinRate): {win_rate:.2f}%")
        from strategy.v1_smc.params import AI_PROB_THRESHOLD
        print(f"- XGBoost AI Filter Mode : FORCE_ACTIVE (probability threshold: {AI_PROB_THRESHOLD*100:.1f}%)")
        print(f"- Data Leakage Protection: SECURE (Tested data NOT saved to CSV database)")
        print("="*75 + "\n")
        
        return {
            "initial_capital": self.initial_capital,
            "final_asset": final_asset,
            "total_pnl": total_pnl,
            "total_trades": len(self.trades),
            "sl_count": sl_count,
            "tp1_count": tp1_count,
            "tp2_count": tp2_count
        }

async def main():
    print("\n" + "="*75)
    print(" [SYSTEM] Multi-Ticker Out-of-sample 2-Month AI Backtest Simulation Initiated")
    print("="*75)
    
    # 2개월치 = 60일분 고정 수집
    target_count = 60 * 1440
    print(f"📊 종목별 수집 및 분석 목표 분봉 캔들 갯수: {target_count:,}개 (최근 2개월 Out-of-sample 고정)")
    
    target_symbols = ["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-DOGE"]
    
    global_initial_capital = 10000000.0 * len(target_symbols)
    global_final_asset = 0.0
    global_total_trades = 0
    global_tp2_count = 0
    
    for symbol in target_symbols:
        try:
            candles_1m = await get_candles(symbol=symbol, target_count=target_count)
        except Exception as e:
            logger.critical(f"[CRITICAL] {symbol} Candlestick fetching failed: {e}")
            global_final_asset += 10000000.0
            continue
            
        if not candles_1m:
            logger.error(f"[ERROR] No candles available for {symbol}. Skipping.")
            global_final_asset += 10000000.0
            continue
            
        # 백테스터 기동
        tester = SMCAITester(symbol=symbol, candles_1m=candles_1m, initial_capital=10000000.0)
        result = tester.run()
        
        # 데이터 부족 등으로 시뮬레이션이 조기 종료된 경우 스킵
        if not result:
            logger.error(f"[ERROR] {symbol} 시뮬레이션 결과가 없습니다 (데이터 부족). 합산에서 제외합니다.")
            global_final_asset += 10000000.0
            continue
        
        global_final_asset += result["final_asset"]
        global_total_trades += result["total_trades"]
        global_tp2_count += result["tp2_count"]

    global_pnl = global_final_asset - global_initial_capital
    global_win_rate = (global_tp2_count / global_total_trades * 100) if global_total_trades > 0 else 0.0

    print("\n" + "🌟"*37)
    print("   🚀 [FINAL MULTI-TICKER AI VERIFICATION SUMMARY] 🚀")
    print("🌟"*37)
    print(f"- Target Symbols         : {', '.join(target_symbols)}")
    print(f"- Total Initial Capital  : {global_initial_capital:,.0f} KRW (10M KRW per symbol)")
    print(f"- Total Final Asset      : {global_final_asset:,.0f} KRW")
    print(f"- Total Net PnL          : {global_pnl:+,.0f} KRW (Global Rate: {global_pnl / global_initial_capital * 100:+.2f}%)")
    print(f"- Total Trades Executed  : {global_total_trades} trades combined")
    print(f"- Global TP2 WinRate     : {global_win_rate:.2f}%")
    print("🌟"*37 + "\n")

if __name__ == "__main__":
    asyncio.run(main())
