#!/bin/bash

echo "==========================================="
echo "🚀 S&P 500 V8 파이프라인 자동 업데이트 스크립트"
echo "==========================================="
echo "기능: 추세 스캐닝(Trend Scanning), 커스텀 Focal Loss, 미래 프록시 100% 통합"
echo "==========================================="
echo ""

cd runs

echo "[1/6] 피처 엔지니어링 및 합성 프록시 종가 생성 중..."
python 1_sp500_v8_features_and_proxy.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (1_sp500_v8_features_and_proxy.py)"; exit 1; fi

echo "[2/6] 추세 스캐닝(Trend-Scanning) 동적 라벨링 중..."
python 2_sp500_v8_trend_scanning.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (2_sp500_v8_trend_scanning.py)"; exit 1; fi

echo "[3/6] Track A/B 공격형 모델 (Custom Focal Loss) 학습 중..."
python 3_sp500_v8_advanced_models.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (3_sp500_v8_advanced_models.py)"; exit 1; fi

echo "[4/6] 로지스틱 메타 토글링(Dynamic Toggling) 진행 중..."
python 4_sp500_v8_meta_toggling.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (4_sp500_v8_meta_toggling.py)"; exit 1; fi

echo "[5/6] 삼중 장벽(Triple-Barrier) 및 2차 Focal Loss 메타 라벨링 중..."
python 5_sp500_v8_triple_barrier.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (5_sp500_v8_triple_barrier.py)"; exit 1; fi

echo "[6/6] S&P500 V8 대시보드 노트북 생성 중..."
python generate_v8_notebook.py
if [ $? -ne 0 ]; then echo "❌ 에러 발생 (generate_v8_notebook.py)"; exit 1; fi

echo "==========================================="
echo "✅ V8 모든 파이프라인 업데이트가 완료되었습니다!"
echo "이제 S&P500_V8_Viewer.ipynb 를 열어서 확인하세요!"
echo "==========================================="
