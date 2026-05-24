# -*- coding: utf-8 -*-
"""
업비트 비트코인(KRW-BTC) 전용 SMC 전략 백테스터 (backtest_btc.py)

이 스크립트는 main.py(실거래 봇)와 100% 동일한 SMC 진입/청산/수수료 로직을 공유하여
비트코인의 과거 캔들 데이터에 대한 역사적 성과를 검증하고 AI 학습용 데이터를 누적합니다.

[주요 기능]
1. [과거 1분봉 데이터 수집 및 캐싱]:
   - 업비트 Public API를 사용하여 비동기로 최근 1분봉 10,000개(약 7일 분량)를 다운로드해 로컬 CSV에 저장 및 재활용합니다.
2. [실거래 봇과 100% 동기화]:
   - logic.py의 FVG/OB 감지, sl_tp_calculator.py의 손절/익절가 및 2% 리스크 수량 산출식을 직접 호출합니다.
   - 편도 0.05% 수수료율과 1차 TP 익절 후 손절가를 진입가 + 0.2%로 옮기는 Breakeven 쉴드도 정밀 시뮬레이션합니다.
3. [AI 학습 데이터 자동 피드백]:
   - 매매 청산(익절/손절) 완료 시점마다 logic.py의 6대 피처 추출기를 구동하여 라벨(성공 1 / 실패 0)과 함께 
     ai/trading_data_for_ai.csv 파일에 추가 적재해 최신 가중치 학습을 가능케 합니다.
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
logger = logging.getLogger("BTC-BACKTEST")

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

def _is_uptrend(candles_15m: list) -> bool:
    """
    15분봉 기준 HTF(Higher Time Frame) 추세 필터를 적용합니다.
    (미리 연산된 15분봉 리스트를 받아 O(1) 속도로 처리)

    [변경 이유 — HH/HL 구조 조건 제거]
    이전 버전은 EMA50 + HH/HL(최근 5봉 vs 이전 5봉 비교) AND 조건이었으나,
    SMC 전략 특성상 FVG/OB 터치는 '눌림목(Pullback)' 구간에서 발생합니다.
    눌림목 = 최근 저가가 이전보다 낮아지는 구간 = HH/HL 조건이 False가 되는 순간.
    즉, HH/HL 조건이 SMC의 핵심 진입 타점 자체를 차단하는 역효과를 냈습니다.
    EMA50(12.5시간 추세) 하나만으로 대세 방향 필터로 충분합니다.
    """
    try:
        if len(candles_15m) < 60:
            return False

        # 최근 100개만 슬라이싱하여 Series 연산 부하 최소화
        closes_15m = [float(c['close']) for c in candles_15m[-100:]]

        # EMA50 지수이동평균 대비 현재 가격 위치 확인 (유일한 HTF 필터)
        import pandas as pd
        ema50 = pd.Series(closes_15m).ewm(span=50, adjust=False).mean().iloc[-1]
        current_price = closes_15m[-1]

        return current_price > ema50

    except Exception:
        return False

async def get_candles(symbol: str, target_count: int = 10000) -> list:
    """
    지정된 코인의 1분봉 데이터를 대량 수집합니다.
    로컬 캐시파일에 충분한 데이터가 들어있다면 업비트 서버를 호출하지 않고 로컬 슬라이싱하여 중복 수집을 방지합니다.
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
            
            # 캐시 데이터가 요청 갯수 이상 들어있는 경우 즉시 슬라이싱해서 리턴 (중복 수집 및 네트워크 낭비 100% 방지)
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
        
        # 대량 수집 시 터미널 마비 방지를 위해 2000개 단위 또는 완료 시점에 정밀 보고
        if fetched % 2000 == 0 or fetched >= target_count:
            pct = (fetched / target_count) * 100
            logger.info(f"   -> 🚀 {symbol} 시세 대량 수집 진행률: {pct:.1f}% ({fetched:,} / {target_count:,}개 수집 완료)")
        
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

class SMCBacktester:
    """
    실거래 V1SmcBot과 100% 동일하게 동작하는 다중 코인 범용 백테스팅 시뮬레이터입니다.
    """
    def __init__(self, symbol: str, candles_1m: list, initial_capital: float = 10000000.0, use_ai_filter: bool = False, overwrite_csv: bool = False):
        self.symbol = symbol
        self.candles = candles_1m
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.use_ai_filter = use_ai_filter
        self.overwrite_csv = overwrite_csv
        
        self.state = "MONITORING" # MONITORING, STANDBY, IN_POSITION, COOLDOWN
        self.active_poi = None
        self.active_poi_candidates = []
        
        self.current_pos = None
        self.trades = []
        self.cooldown_end_idx = 0
        
        # AI 피처 계산용 무부하 Mock 봇 인스턴스 바인딩 (동일 피처 연산 보장)
        self.mock_bot = V1SmcBot(symbol=self.symbol, api_handler=None, webhook_url=None)
        
        # CSV 새로 쓰기(Overwrite) 쉴드 작동
        if self.overwrite_csv:
            csv_path = os.path.join(PROJECT_ROOT, "ai", "trading_data_for_ai.csv")
            if os.path.exists(csv_path):
                try:
                    os.remove(csv_path)
                    logger.info(f"💾 [SMC AI 데이터 리셋] 덮어쓰기(Overwrite)가 활성화되어 기존 매매 데이터셋 파일을 깨끗이 지우고 처음부터 새로 씁니다: {csv_path}")
                except Exception as e:
                    logger.error(f"[SMC AI 데이터 리셋 에러] CSV 파일 초기화 실패: {e}")
                    
        # AI 필터 가중치 로드
        self.ai_model = None
        if self.use_ai_filter:
            try:
                import xgboost as xgb
                model_path = os.path.join(PROJECT_ROOT, "ai", "smc_ai_filter.json")
                if os.path.exists(model_path):
                    self.ai_model = xgb.Booster()
                    self.ai_model.load_model(model_path)
                    logger.info(f"💾 [SMC AI 백테스터] 최신 XGBoost AI 가중치 주입 완료: {model_path}")
                else:
                    logger.warning(f"⚠️ [SMC AI 백테스터] AI 가중치 파일이 없습니다: {model_path}. 필터링 없이 진입합니다.")
            except Exception as e:
                logger.error(f"[SMC AI 백테스터] XGBoost 모델 로딩 중 에러 발생: {e}")
        
        # O(1) 슬라이싱을 위한 5분봉, 15분봉 전역 Pre-computing
        logger.info(f"🚀 [OPTIMIZATION] 전체 1분봉({len(self.candles)}개)을 5분봉 및 15분봉으로 사전 병렬 변환합니다...")
        df_all = pd.DataFrame(self.candles)
        df_all['time'] = pd.to_datetime(df_all['time'])
        df_all.set_index('time', inplace=True)
        
        df_5m_full = df_all.resample('5min').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna().reset_index()
        df_5m_full['time'] = df_5m_full['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        self.all_5m_candles = df_5m_full.to_dict('records')
        
        df_15m_full = df_all.resample('15min').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna().reset_index()
        df_15m_full['time'] = df_15m_full['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
        self.all_15m_candles = df_15m_full.to_dict('records')

        # Look-ahead Bias 방지를 위한 인덱스 매핑 (완성된 분봉만 사용)
        self.idx_to_5m = []
        self.idx_to_15m = []
        idx_5m = 0
        idx_15m = 0
        
        for c in self.candles:
            curr_dt = datetime.strptime(c['time'], '%Y-%m-%d %H:%M:%S')
            
            while idx_5m < len(self.all_5m_candles):
                bin_dt = datetime.strptime(self.all_5m_candles[idx_5m]['time'], '%Y-%m-%d %H:%M:%S')
                if curr_dt >= bin_dt + timedelta(minutes=5):
                    idx_5m += 1
                else:
                    break
            self.idx_to_5m.append(idx_5m)
            
            while idx_15m < len(self.all_15m_candles):
                bin_dt = datetime.strptime(self.all_15m_candles[idx_15m]['time'], '%Y-%m-%d %H:%M:%S')
                if curr_dt >= bin_dt + timedelta(minutes=15):
                    idx_15m += 1
                else:
                    break
            self.idx_to_15m.append(idx_15m)
            
        logger.info("🚀 [OPTIMIZATION] 사전 변환 및 O(1) 인덱스 매핑 완료!")
        
    def run(self):
        logger.info(f"[RUN-BACKTEST] 비트코인 SMC 전략 백테스트 기동 (총 분봉수: {len(self.candles)}개)")
        
        # 최소 5분봉 50개(250분)의 데이터 축적이 필요하므로 250 인덱스부터 시작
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
                logger.info(f"⏳ [연산 질주 중...] 백테스트 진척도 {pct}% 통과 ➔ 현재 시점: {curr_time_str}")
            
            # 쿨다운 휩소 거름장치 작동
            if self.state == "COOLDOWN":
                if i >= self.cooldown_end_idx:
                    self.state = "MONITORING"
                    logger.debug(f"[{curr_time_str}] 120초 쿨다운 해제 -> 모니터링 복귀")
                else:
                    continue
            
            # 1. MONITORING: 5분 주기 POI 탐지 및 진입 관심구역 터치 감시
            if self.state == "MONITORING":
                # 5분 간격(5분봉 마감 시점)으로 상위 POI 갱신
                if i % 5 == 0:
                    candles_5m = self.all_5m_candles[:self.idx_to_5m[i]]
                    candles_5m = candles_5m[-120:] if len(candles_5m) > 120 else candles_5m
                    
                    atr = calculate_atr(candles_5m)
                    fvg = detect_fvg(candles_5m, atr=atr)
                    ob = detect_ob(candles_5m, fvg)
                    
                    # 상승 롱 진입 구역만 필터링
                    self.active_poi_candidates = [z for z in (fvg + ob) if z["type"] == "bullish"]
                    
                # 매 분마다 현재가가 상승 POI 구간 안으로 미끄러져 터치했는지 체크
                touched = is_price_in_poi(price, self.active_poi_candidates)
                if touched:
                    self.state = "STANDBY"
                    self.active_poi = touched
                    logger.info(f"[TARGET-TOUCH] [{curr_time_str}] 5m POI 진입구역 터치 감지! -> STANDBY 대기 (POI: {touched['type_label']})")
                    
            # 2. STANDBY: 진입 구역 이탈 체크 및 1분봉 CHoCH(구조 전환) 대기
            elif self.state == "STANDBY":
                # 5분봉 POI 상단선 1% 이상 돌파 시 강제 돌파 이탈로 판정해 모니터링 복귀
                if price > self.active_poi["high"] * 1.01:
                    self.state = "MONITORING"
                    self.active_poi = None
                    logger.info(f"[CANCEL-STANDBY] [{curr_time_str}] 5m POI 영역 위로 이탈 -> MONITORING 회귀")
                    continue

                # 1분봉 CHoCH(구조 전환) 감지: 최근 10봉 고점 상향 돌파 시 즉시 진입
                past_candles = self.candles[:i]
                if self._detect_choch_1m(past_candles, price):
                    self._execute_entry(price, i)
                    # ★ 데드락 방어 쉴드:
                    # HTF 필터 등 조건 미달로 진입 무산 시 무한 재시도 방지
                    if self.state == "STANDBY":
                        logger.debug("[ENTRY-DENIED] 진입 조건 미달로 해당 타점 포기 -> MONITORING")
                        self.state = "MONITORING"
                        self.active_poi = None
                    
            # 3. IN_POSITION: 보유 중인 포지션 청산 조건 (SL, TP1, TP2) 체크
            elif self.state == "IN_POSITION":
                self._handle_position(current_candle, i)
                
        self._print_final_summary()

    def _detect_choch_1m(self, past_candles_1m: list, current_price: float) -> bool:
        """
        1분봉 CHoCH(Change of Character, 구조 전환) 감지.

        [판정 기준]
        5분봉 POI 안에서 눌리는 동안, 최근 10개 1분봉의 최고점(Lower High)을
        현재 가격이 상향 돌파하면 반등 구조 전환(CHoCH)으로 판정하여 즉시 진입합니다.

        [기존 방식 대비 장점]
        - 기존: 1분봉 FVG 형성 후 가격이 그 FVG 안에 들어와야 진입 (2단계 조건)
        - 변경: 직전 고점 돌파 하나만 확인 (1단계 조건) → 같은 POI 터치에서 훨씬 자주 발생
        """
        if len(past_candles_1m) < 5:
            return False

        # 현재 봉 이전 최대 10개 봉에서 최고점(Lower High 대역) 추출
        lookback = past_candles_1m[-11:-1]
        if not lookback:
            return False

        prev_swing_high = max(c['high'] for c in lookback)
        triggered = current_price > prev_swing_high

        if triggered:
            logger.debug(
                f"[CHoCH] 1분봉 구조 전환 감지! 현재가 {current_price:.2f} > 직전고점 {prev_swing_high:.2f} → 진입 개시"
            )
        return triggered

    def _execute_entry(self, price: float, idx: int):
        """SMC 전략 기준에 맞추어 포지션 매수를 집행합니다."""
        past_candles = self.candles[:idx]
        
        # 1. 15분 HTF 추세가 롱(상승)인지 확인 -> 역추세 칼날잡기 차단
        candles_15m = self.all_15m_candles[:self.idx_to_15m[idx]]
        if not _is_uptrend(candles_15m):
            return
            
        recent_20_1m = past_candles[-20:]
        
        # 2. 구조적 손절가(SL) 산출
        sl = calc_sl_price(recent_20_1m, direction="long")
        if not sl or sl >= price:
            sl = price * 0.988 # fallback 1.2%
            
        # 3. 최소 리스크 거리 버퍼 필터 (0.8% 이상 가격 격차여야 진입 승인)
        risk_pct = (price - sl) / price
        if risk_pct < 0.008:
            return
            
        # 4. 목표 청산 타점 TP1, TP2 산출
        tp1 = calc_tp1(price, sl)
        
        # 5분봉 POI 리샘플링 후 TP2 계산용 전달
        candles_5m = self.all_5m_candles[:self.idx_to_5m[idx]]
        candles_5m = candles_5m[-120:] if len(candles_5m) > 120 else candles_5m
        fvg_5m = detect_fvg(candles_5m)
        bearish_fvgs = [z for z in fvg_5m if z["type"] == "bearish"]
        tp2 = calc_tp2(price, sl, candles_5m, bearish_fvgs)
        
        # 5. 리스크 2% 기준에 최적화된 매수량 산출
        qty = calc_qty(self.capital, TRADE_RISK_RATIO, price, sl)
        if qty <= 0.0:
            # 원화 최소 주문 5000원 미달 등으로 진입 무산
            return
            
        # 6. 실제 가용 원화 예수금 범위 내에서만 정밀 진입 집행 (예수금 락업 공식 정비)
        entry_val = price * qty
        fee = entry_val * UPBIT_FEE_ONCE
        total_spent = entry_val + fee
        
        if total_spent > self.capital:
            # 예수금이 소폭 모자랄 경우 가용 예수금 최대로 수량 보정
            qty = (self.capital - (self.capital * UPBIT_FEE_ONCE)) / price
            entry_val = price * qty
            fee = entry_val * UPBIT_FEE_ONCE
            total_spent = entry_val + fee
            if qty <= 0.0 or entry_val < MIN_ORDER_KRW:
                return # 진입 자금 전면 부족
                
        # 7. AI 6대 피처 연산 (Mock 봇에 캔들 캐시 이식 후 함수 direct 호출)
        self.mock_bot._candles_poi = candles_5m
        self.mock_bot._candles_entry = recent_20_1m
        features = self.mock_bot._calculate_ai_features(
            current_price=price, 
            sl_price=sl, 
            entry_time=self.candles[idx]["time"]
        )
        
        # 8. AI 성공확률 예측 및 실전 차단 쉴드 작동
        if self.use_ai_filter and self.ai_model:
            try:
                import xgboost as xgb
                # XGBoost 피처 순서 정밀 매칭
                feature_names = ["entry_hour", "atr_5m", "rsi_5m", "bb_percent_b_5m", "fvg_size_ratio", "mfi_5m"]
                feature_values = [features[name] for name in feature_names]
                
                dmatrix = xgb.DMatrix([feature_values], feature_names=feature_names)
                pred_prob = float(self.ai_model.predict(dmatrix)[0])
                
                from strategy.v1_smc.params import AI_PROB_THRESHOLD
                if pred_prob < AI_PROB_THRESHOLD:
                    logger.info(
                        f"🛡️ [SMC AI 차단] 진입 보류 | 시간: {self.candles[idx]['time']} | "
                        f"예측 승률: {pred_prob*100:.2f}% (진입 임계값: {AI_PROB_THRESHOLD*100:.1f}%) -> 타점 Skip"
                    )
                    return # 진입 무산
                else:
                    logger.info(
                        f"🔥 [SMC AI 승인] 진입 허가 | 시간: {self.candles[idx]['time']} | "
                        f"예측 승률: {pred_prob*100:.2f}% (진입 임계값: {AI_PROB_THRESHOLD*100:.1f}%)"
                    )
            except Exception as e:
                logger.error(f"[SMC AI 예측 오류] AI 필터링 실패 (기본 진입 허용): {e}")

        # 예수금 전격 차감 (AI 승인 완료 후 비로소 가용한 예수금 락업 집행)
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
            "features": features,
            "fee_paid": fee
        }
        self.state = "IN_POSITION"
        logger.info(
            f"[ENTRY] 진입 완료 | 시간: {self.current_pos['entry_time']} | "
            f"진입가: {price:,.0f}원 | 수량: {qty:.4f}개 | SL: {sl:,.0f}원 | "
            f"TP1: {tp1:,.0f}원 | TP2: {tp2:,.0f}원 | 매수대금: {entry_val:,.0f}원 (수수료: {fee:,.1f}원)"
        )

    def _handle_position(self, candle: dict, idx: int):
        """보유 포지션에 대한 청산 규칙을 집행합니다."""
        pos = self.current_pos
        high = float(candle['high'])
        low  = float(candle['low'])
        curr_time = candle['time']
        
        # 1. 손절(SL) 도달 시: 즉시 전량 시장가 매도 청산 (편도 0.05% 차감 후 예수금 가산)
        if low <= pos["sl"]:
            qty_to_sell = pos["remaining_qty"]
            sell_val = pos["sl"] * qty_to_sell
            fee = sell_val * UPBIT_FEE_ONCE
            
            # 매도 대금 예수금 환원
            self.capital += (sell_val - fee)
            
            pnl = (pos["sl"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * (1 - TP1_CLOSE_RATIO) if pos["tp1_hit"] else pos["fee_paid"])
            
            self.trades.append({"type": "SL", "pnl": pnl, "time": curr_time})
            self._record_pnl_data(label=0) # 실패(0)
            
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
            
            # 익절금액 예수금 환원
            self.capital += (sell_val - fee)
            pos["remaining_qty"] = round(pos["remaining_qty"] - qty_to_sell, 4)
            
            pnl_partial = (pos["tp1"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * TP1_CLOSE_RATIO)
            self.trades.append({"type": "TP1", "pnl": pnl_partial, "time": curr_time})
            pos["tp1_hit"] = True
            
            logger.info(
                f"[EXIT-TP1] 1차 50% 분할 익절 | 시간: {curr_time} | "
                f"익절가: {pos['tp1']:,.0f}원 | 청산량: {qty_to_sell:.4f}개 | 익절대금: {sell_val:,.0f}원 | 손익: {pnl_partial:+,.0f}원"
            )
            
            # Breakeven 수수료 방어 쉴드: 남은 물량의 손절가를 (진입가 + 0.2%) 로 과감하게 상향 조정
            pos["sl"] = pos["entry_price"] * 1.002
            logger.info(f"[BREAKEVEN-SHIELD] 잔여 물량 손절가(SL) 진입가 0.2% 위로 상향 트레일링 -> {pos['sl']:,.0f}원")
            
            if pos["remaining_qty"] <= 0:
                self._record_pnl_data(label=1)
                self._enter_cooldown(idx)
            return

        # 3. 2차 목표(TP2) 도달 시: 나머지 전량 청산 완료 (편도 0.05% 차감 후 예수금 가산)
        if high >= pos["tp2"]:
            qty_to_sell = pos["remaining_qty"]
            sell_val = pos["tp2"] * qty_to_sell
            fee = sell_val * UPBIT_FEE_ONCE
            
            # 매도 대금 예수금 환원
            self.capital += (sell_val - fee)
            
            pnl = (pos["tp2"] - pos["entry_price"]) * qty_to_sell - fee - (pos["fee_paid"] * (1 - TP1_CLOSE_RATIO) if pos["tp1_hit"] else pos["fee_paid"])
            
            self.trades.append({"type": "TP2", "pnl": pnl, "time": curr_time})
            self._record_pnl_data(label=1) # 성공(1)
            
            logger.info(
                f"[EXIT-TP2] 2차 최종 익절 | 시간: {curr_time} | "
                f"익절가: {pos['tp2']:,.0f}원 | 손익: {pnl:+,.0f}원 | 최종예수금: {self.capital:,.0f}원"
            )
            self._enter_cooldown(idx)

    def _record_pnl_data(self, label: int):
        """매매 종료 청산이 완성되면, logic.py에 설계된 헬퍼를 경유하여 CSV에 피처 데이터를 자동 피드백 적재합니다."""
        if self.current_pos and "features" in self.current_pos:
            # 실거래 봇에 데이터 바인딩 후 적재 트리거 작동
            self.mock_bot._pos.features = self.current_pos["features"]
            self.mock_bot._record_ai_data(label=label)

    def _enter_cooldown(self, current_idx: int):
        """청산 후 휩소 노이즈 방지를 위해 120초(1분봉 2개 구간) 동안 거래 제한 쿨다운에 들어갑니다."""
        self.state = "COOLDOWN"
        self.current_pos = None
        self.active_poi = None
        self.poi_zones_entry = []
        self.cooldown_end_idx = current_idx + 2  # 1분봉 2개 = 120초

    def _print_final_summary(self):
        # 백테스트 종료 시점까지 아직 청산되지 않은 포지션이 보유 상태라면 종가 기준 평가액 반영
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
        
        print("\n" + "="*70)
        print(f"      * Upbit {self.symbol} SMC Backtest Final Performance Summary *")
        print("="*70)
        print(f"- Simulated Candlesticks : 1m count = {len(self.candles):,} candles")
        print(f"- Initial Capital        : {self.initial_capital:,.0f} KRW")
        print(f"- Final Capital          : {final_asset:,.0f} KRW{unrealized_str}")
        print(f"- Total Realized PnL     : {total_pnl:+,.0f} KRW (Rate: {total_pnl / self.initial_capital * 100:+.2f}%)")
        print(f"- Trade Execution count  : {len(self.trades)} trades (SL: {sl_count}, TP1: {tp1_count}, TP2: {tp2_count})")
        print(f"- TP2 Hit Ratio (WinRate): {win_rate:.2f}%")
        print("="*70)
        print(f"[AI-FEEDBACK] {self.symbol} trading data has been saved to ai/trading_data_for_ai.csv")
        print("="*70 + "\n")

async def main():
    print("\n" + "="*70)
    print(" [SYSTEM] Multi-Ticker SMC Feature Collection Engine (backtest_btc.py)")
    print("="*70)
    
    # 1. 학습 피처 수집 기간(일수) 입력받기
    days_input = input("💡 학습용 피처 데이터를 수집할 기간(일수)을 입력하세요 [기본값: 300] (엔터 입력 시 300일 = 10개월): ").strip()
    test_days = 300
    if days_input.isdigit():
        test_days = int(days_input)
    
    # ★ 데이터 누수(Data Leakage) 차단 쉴드
    out_of_sample_days = 60
    total_days_to_fetch = test_days + out_of_sample_days
    target_count = total_days_to_fetch * 1440
    print(f"📊 종목당 총 수집 캔들 갯수: {target_count:,}개 (학습 {test_days}일 + 검증격리 {out_of_sample_days}일)")
    
    # 2. CSV 완전 리셋 여부 질문
    reset_input = input("💡 기존에 수집된 AI 피처 데이터(CSV)를 완전히 지우고 처음부터 새로 수집할까요? (y: 리셋 후 새로 쓰기 / n: 기존 파일에 이어서 수집) [y/n] [기본값: n]: ").strip().lower()
    overwrite_csv = True if reset_input == 'y' else False
    
    target_symbols = ["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-DOGE"]
    logger.info(f"🔥 다중 코인 타겟팅 수집 개시: {target_symbols}")
    
    for i, symbol in enumerate(target_symbols):
        print("\n" + "*"*60)
        print(f"   [{i+1}/{len(target_symbols)}] {symbol} 백테스팅 및 피처 수집 시작...")
        print("*"*60)
        
        # 첫 번째 코인에서만 CSV 덮어쓰기 실행 (이후 코인들은 이어붙임)
        current_overwrite = overwrite_csv if i == 0 else False
        
        try:
            candles_1m = await get_candles(symbol=symbol, target_count=target_count)
        except Exception as e:
            logger.critical(f"[CRITICAL] {symbol} Candlestick fetching failed: {e}")
            continue
            
        if not candles_1m:
            logger.error(f"[ERROR] No candles available for {symbol}. Skipping.")
            continue
            
        leakage_cut_idx = out_of_sample_days * 1440
        train_candles = candles_1m[:-leakage_cut_idx]
        logger.info(f"🛡️ [{symbol} 데이터 누수 차단] 최근 {out_of_sample_days}일({leakage_cut_idx}개 분봉)의 검증용 데이터를 싹둑 잘라내어 오염 차단!")
            
        tester = SMCBacktester(symbol=symbol, candles_1m=train_candles, initial_capital=10000000.0, use_ai_filter=True, overwrite_csv=current_overwrite)
        tester.run()

    print("\n" + "="*70)
    print("[SYSTEM] 모든 종목의 백테스팅 및 AI 피처 데이터 수집이 완료되었습니다!")
    print("Please execute train_ai_filter.py to train new XGBoost weights next.")
    print("="*70 + "\n")

if __name__ == "__main__":
    asyncio.run(main())
