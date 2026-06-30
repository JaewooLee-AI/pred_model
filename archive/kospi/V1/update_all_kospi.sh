#!/bin/bash

echo "==========================================="
echo "🇰🇷 KOSPI V1 예측 파이프라인 자동 업데이트 스크립트"
echo "==========================================="
echo "데이터(KOSPI.csv 등)가 변경된 후 이 스크립트를 실행하면,"
echo "KOSPI 맞춤형 모델이 최신 데이터 기준으로 새로 계산됩니다."
echo ""

cd runs

echo "[1/6] 삼중 장벽 라벨링 및 Track A 훈련 중..."
python generate_initial_v1.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (generate_initial_v1.py)"; exit 1; fi

echo "[2/6] 분수 차분 및 미시구조 피처 생성 중..."
python 1_kospi_v1_features.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (1_kospi_v1_features.py)"; exit 1; fi

echo "[3/6] SHAP 기반 노이즈 피처 자가 정제(Pruning) 중..."
python 2_kospi_v1_shap_pruning.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (2_kospi_v1_shap_pruning.py)"; exit 1; fi

echo "[4/6] 투 트랙(Track A+B) 소프트 보팅 앙상블 중..."
python 3_kospi_v1_meta_ensemble.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (3_kospi_v1_meta_ensemble.py)"; exit 1; fi

echo "[5/6] 3-State 은닉 마르코프 모델(HMM) 체제 추론 중..."
python 4_kospi_v1_hmm.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (4_kospi_v1_hmm.py)"; exit 1; fi

echo "[6/6] Focal Loss 기반 동적 토글링 최종 메타 분류기 훈련 중..."
python 5_kospi_v1_super_ensemble.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (5_kospi_v1_super_ensemble.py)"; exit 1; fi

echo "==========================================="
echo "✅ 모든 파이프라인 업데이트가 완료되었습니다!"
echo "이제 KOSPI_V1_Viewer.ipynb 를 열어서"
echo "새로운 미래 예측 데이터를 확인하세요!"
echo "==========================================="
