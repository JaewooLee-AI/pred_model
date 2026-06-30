#!/bin/bash

echo "==========================================="
echo "🚀 S&P 500 V9 (Hybrid) 파이프라인 자동 업데이트 스크립트"
echo "==========================================="
echo "데이터(SP500.csv 등)가 변경된 후 이 스크립트를 실행하면,"
echo "모든 예측과 앙상블이 최신 데이터 기준으로 새로 계산됩니다."
echo ""

cd runs

echo "[1/6] V9 고급 피처(NASDAQ V4 피처 결합) 생성 중..."
python 1_sp500_v9_features.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (1_sp500_v9_features.py)"; exit 1; fi

echo "[2/6] 초기 방어형(Initial) 모델 생성 중..."
python 2_sp500_v9_initial.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (2_sp500_v9_initial.py)"; exit 1; fi

echo "[3/6] 고급 공격형(Advanced) SHAP Pruning 진행 중..."
python 3_sp500_v9_shap_pruning.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (3_sp500_v9_shap_pruning.py)"; exit 1; fi

echo "[4/6] 고급 공격형(Advanced) 앙상블 진행 중..."
python 4_sp500_v9_meta_ensemble.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (4_sp500_v9_meta_ensemble.py)"; exit 1; fi

echo "[5/6] 최종 융합! V9 Super Ensemble 기계학습 중..."
python 5_sp500_v9_super_ensemble.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (5_sp500_v9_super_ensemble.py)"; exit 1; fi

echo "[6/6] V9 삼중 장벽(Triple-Barrier) 메타 라벨링 중..."
python 6_sp500_v9_meta_labeling.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (6_sp500_v9_meta_labeling.py)"; exit 1; fi

echo "==========================================="
echo "✅ 모든 파이프라인 업데이트가 완료되었습니다!"
echo "이제 S&P500_V9_Viewer.ipynb 를 열어서"
echo "새로운 미래 예측 데이터를 확인하세요!"
echo "==========================================="
