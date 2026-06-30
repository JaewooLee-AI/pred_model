#!/bin/bash

echo "==========================================="
echo "🚀 S&P 500 V9 (V8 + V4 하이브리드 아키텍처) 파이프라인 업데이트"
echo "==========================================="
echo "기능 요약:"
echo " 1. V8 프록시 + V4 기술적 지표(RSI, BB) & 스프레드 피처 엔지니어링"
echo " 2. V4 다중 클래스(Bull/Bear/Sideways) 삼중 장벽 라벨링"
echo " 3. 다중 클래스 XGBoost 훈련 및 SHAP 노이즈 제거 (V8 Focal Weight 적용)"
echo " 4. 최종 모델 추론 및 동적 포지션(Bet Size) 도출"
echo "==========================================="
echo ""

cd runs

echo "[1/5] 피처링, 결측치 복원 및 프록시 생성 중..."
python 1_sp500_v9_features_and_proxy.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (1_sp500_v9_features_and_proxy.py)"; exit 1; fi

echo "[2/5] 다중 클래스 삼중 장벽 라벨링 중..."
python 2_sp500_v9_triple_barrier_labeling.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (2_sp500_v9_triple_barrier_labeling.py)"; exit 1; fi

echo "[3/5] XGBoost 훈련 및 SHAP 가지치기 중..."
python 3_sp500_v9_xgboost_shap.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (3_sp500_v9_xgboost_shap.py)"; exit 1; fi

echo "[4/5] 전체 추론 및 최종 포지션 사이징 중..."
python 4_sp500_v9_inference.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (4_sp500_v9_inference.py)"; exit 1; fi

echo "[5/5] S&P500 V9 하이브리드 대시보드 노트북 생성 중..."
python generate_v9_notebook.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (generate_v9_notebook.py)"; exit 1; fi

echo "==========================================="
echo "✅ V9 하이브리드 파이프라인 업데이트 완료!"
echo "S&P500_V9_Viewer.ipynb 를 열어서 실행하세요!"
echo "==========================================="
