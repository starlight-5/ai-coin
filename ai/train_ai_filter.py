# -*- coding: utf-8 -*-
"""
가상자산(코인) 전용 SMC AI 필터 XGBoost 기계학습 엔진 (train_ai_filter.py)

매매 과정에서 자동 수집 및 축적된 캔들 변동성 데이터(trading_data_for_ai.csv)를 바탕으로
XGBoost Classifier 모델을 학습시켜 실시간 매수 진입 시의 성공 확률을 예측하는 학습기입니다.
초보자분들을 위해 아주 친절한 한국어 주석과 동작 설명을 상세히 달아 두었습니다.

[학습용 6대 핵심 변동성 피처(Features)]
1. entry_hour      : 진입 시간대 (24시간 순환 주기 분석)
2. atr_5m          : 5분봉 기준 실시간 변동성 크기 (현재 가격 대비 % 비율로 정규화됨)
3. rsi_5m          : 5분봉 기준 실시간 RSI 강도 (과매수/과매도 피처)
4. bb_percent_b_5m : 5분봉 볼린저 밴드 %B (변동성을 반영한 고점/저점 과매수/과매도 추적)
5. fvg_size_ratio  : 진입 시 FVG 갭 크기 및 손절가 대비 리스크율
6. mfi_5m          : 5분봉 기준 MFI 자금 유입 강도 (RSI의 거래량 버전)
"""

import os
import sys
import pandas as pd
import numpy as np

try:
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    print("[XGBoost 학습기] 오류: 필요한 필수 패키지(xgboost, scikit-learn)가 설치되어 있지 않습니다.")
    print("가상환경 패키지 설치 완료를 기다린 뒤 다시 실행해 주세요.")
    sys.exit(1)

def train_model():
    """
    수집된 매매 데이터를 가공하고 XGBoost 모델을 학습하여 파일로 내보냅니다.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "trading_data_for_ai.csv")
    
    if not os.path.exists(csv_path):
        print(f"[AI 학습 오류] 매매 수집 데이터 파일({csv_path})이 존재하지 않습니다.")
        print("  - 가이드: 봇을 가동하거나 시뮬레이션 테스트를 통해 실시간 데이터를 수집해 주세요.")
        return False

    try:
        # 1. 데이터 로드 및 정제
        df = pd.read_csv(csv_path)
        
        if len(df) < 10:
            print(f"[데이터 부족] 현재 수집된 데이터 수가 {len(df)}개로 너무 적습니다.")
            print("  - 가이드: 신뢰성 높은 학습을 위해 최소 50~100개 이상의 데이터를 수집하는 것을 권장합니다.")
            # 극단적으로 적을 때는 학습을 건너뜁니다.
            if len(df) < 5:
                return False

        # 2. 피처(X)와 라벨(y) 분리
        # 종목코드 및 원시 데이터는 제외하고 오직 순수 시장 변동성 지표만 피처로 사용합니다.
        feature_cols = ["entry_hour", "atr_5m", "rsi_5m", "bb_percent_b_5m", "fvg_size_ratio", "mfi_5m"]
        
        # 없는 열이 있다면 채워줍니다.
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0.0

        X = df[feature_cols]
        y = df["label"]

        # 성공(1)과 실패(0)의 클래스 불균형 확인
        val_counts = y.value_counts(normalize=True)
        print("=" * 60)
        print(" [SMC 가상자산 AI 필터 모델 학습 구동]")
        print("=" * 60)
        print(f"- 총 학습 데이터 셋: {len(df)}개")
        print(f"- 라벨별 성공 분포  : \n{val_counts}")
        print("-" * 60)

        # 3. 학습 및 검증용 데이터 분할 (8:2 비율)
        test_sz = 0.2 if len(df) >= 10 else 0.1
        # 샘플 수가 너무 적을 때는 stratify를 적용하면 클래스 개수 불일치 오류가 발생하므로 우회합니다.
        stratify_y = y if (len(df) >= 15 and len(y.unique()) > 1) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_sz, random_state=42, stratify=stratify_y
        )

        # 4. XGBoost Classifier 모델 파라미터 세팅 및 피팅
        # 코인 변동성 휩소 노이즈 오버피팅을 방지하기 위해 보수적인 max_depth(3~4)를 설정합니다.

        # 클래스 불균형 보정: 승리(1) 데이터가 손실(0) 대비 적으므로, scale_pos_weight를 이용해
        # 모델이 '승리' 패턴을 학습하는 데 더 높은 가중치를 부여합니다.
        # scale_pos_weight = count(loss) / count(win) → 손실 대비 승리 샘플의 상대적 희소성 보정
        n_loss = int((y_train == 0).sum())
        n_win  = int((y_train == 1).sum())
        scale_pos_weight = n_loss / n_win if n_win > 0 else 1.0
        print(f"- 클래스 불균형 보정 weight: {scale_pos_weight:.2f} (손실 {n_loss}개 / 승리 {n_win}개)")

        model = XGBClassifier(
            n_estimators=80,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,  # 클래스 불균형 자동 보정
            random_state=42,
            use_label_encoder=False,
            eval_metric="logloss"
        )

        model.fit(X_train, y_train)

        # 5. 검증 데이터로 성능 측정
        y_pred = model.predict(X_test)
        
        print("[1] AI 모델 분류 성능 레포트 (Classification Report)")
        print(classification_report(y_test, y_pred, zero_division=0))
        print("-" * 60)

        print("[2] 피처 중요도 분석 (SMC Feature Importance)")
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        for rank in range(len(feature_cols)):
            col_name = feature_cols[indices[rank]]
            col_imp = importances[indices[rank]]
            print(f"  {rank + 1}위. {col_name:<15} : {col_imp:.4%}")

        # 6. 완성된 가중치 모델 파일 저장
        model_path = os.path.join(base_dir, "smc_ai_filter.json")
        model.save_model(model_path)
        
        print("=" * 60)
        print(f"[성공] 가상자산 특화형 SMC AI 모델 가중치가 저장되었습니다.")
        print(f"[저장 경로] {model_path}")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"[AI 학습 중 오류 발생]: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    train_model()
