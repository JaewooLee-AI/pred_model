# 📈 자산군 분석 기본 규칙 및 파일 경로 정리 (base_rule.md)

전체 10개 자산군에 대한 머신러닝 모멘텀(F12, F24, F6) 추출 파이프라인의 입출력 구조 및 현재까지의 작업 내역을 정리한 마스터 룰 문서입니다.

## 1. 자산별 파일 매핑 테이블

| 자산명 | 모델명 | 원본 데이터 (Input) | F12/F24 1차 추출결과 | F6 훈련 후 최종 병합파일 | 상태 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S&P500** | M1980 | `datasets/^spx_d_1980.csv` | `docs/SP500_M1980.csv` | `output/SP500.csv` | ✅ 통합완료 |
| **S&P500** | M2000 | `datasets/^spx_d_2000.csv` | `docs/SP500_M2000.csv` | 👆 | ✅ 통합완료 |
| **NASDAQ** | M1980 | `datasets/^ndq_d_1980.csv` | `docs/NASDAQ_M1980.csv` | `output/NASDAQ.csv` | ⏳ 대기중 |
| **NASDAQ** | M2000 | `datasets/^ndq_d_2000.csv` | `docs/NASDAQ_M2000.csv` | 👆 | ⏳ 대기중 |
| **KOSPI** | M1980 | `datasets/^kospi_d_1980.csv` | `docs/KOSPI_M1980.csv` | `output/KOSPI.csv` | ✅ 통합완료 |
| **KOSPI** | M2000 | `datasets/^kospi_d_2000.csv` | `docs/KOSPI_M2000.csv` | 👆 | ✅ 통합완료 |
| **GOLD** | M1980 | `datasets/xauusd_d_1980.csv` | `docs/GOLD_M1980.csv` | `output/GOLD.csv` | ⏳ 대기중 |
| **GOLD** | M2000 | `datasets/xauusd_d_2000.csv` | `docs/GOLD_M2000.csv` | 👆 | ⏳ 대기중 |
| **10YUSB** | M1980 | `datasets/10yusy_b_d_1980.csv` | `docs/10YUSB_M1980.csv` | `output/10YUSB.csv` | ✅ 통합완료 |
| **10YUSB** | M2000 | `datasets/10yusy_b_d_2000.csv` | `docs/10YUSB_M2000.csv` | 👆 | ✅ 통합완료 |
| **DX** | M1980 | `datasets/dx_d_1980.csv` | `docs/DX_M1980.csv` | `output/DX.csv` | ⏳ 대기중 |
| **DX** | M2000 | `datasets/dx_d_2000.csv` | `docs/DX_M2000.csv` | 👆 | ⏳ 대기중 |
| **USDKRW** | M1980 | `datasets/usdkrw_d_1980.csv` | `docs/USDKRW_M1980.csv` | `output/USDKRW.csv` | ✅ 통합완료 |
| **USDKRW** | M2000 | `datasets/usdkrw_d_2000.csv` | `docs/USDKRW_M2000.csv` | 👆 | ✅ 통합완료 |
| **USDJPY** | M1980 | `datasets/usdjpy_d_1980.csv` | `docs/USDJPY_M1980.csv` | `output/USDJPY.csv` | ⏳ 대기중 |
| **USDJPY** | M2000 | `datasets/usdjpy_d_2000.csv` | `docs/USDJPY_M2000.csv` | 👆 | ⏳ 대기중 |
| **USDEUR** | M2000 | `datasets/usdeur_d_2000.csv` | `docs/USDEUR_M2000.csv` | `output/USDEUR.csv` | ⏳ 대기중 |
| **WTI** | M2000 | `datasets/wti1_d.csv` | `docs/WTI_M2000.csv` | `output/WTI.csv` | ⏳ 대기중 |

*(※ USDEUR와 WTI는 M2000 기반 결과 파일(`docs/`)만 존재합니다.)*

---

## 2. 파일 스키마 구조 정의

### A. 1차 추출 파일 구조 (`docs/자산명_M1980.csv`, `docs/자산명_M2000.csv`)
* **Date**: 날짜 인덱스
* **자산명_M(연도)_F12**: 12주 단기/중기 앵커 예측 점수 (%)
* **자산명_M(연도)_F24**: 24주 장기 앵커 예측 점수 (%)
* **자산명_Close**: 자산의 종가 데이터

### B. 최종 통합 파일 구조 (`output/자산명.csv`)
> F6(6주 초단기 트리거) 딥러닝(REPEAT 50 등) 훈련 연산이 모두 끝난 후 병합(Merge)되는 완전체 데이터셋입니다.

* **Date**
* **자산명_M1980_F12**
* **자산명_M1980_F24**
* **자산명_M2000_F12**
* **자산명_M2000_F24**
* **자산명_M1980_F6**  *(추가됨)*
* **자산명_M2000_F6**  *(추가됨)*
* **자산명_Close**

---

## 3. 진행 현황 (F6 연산 및 병합 완료 자산)
현재 백그라운드 딥러닝 훈련 및 `output` 폴더 내 **최종 파일 병합까지 모두 100% 완료된 자산**은 아래 4종입니다.

* **S&P500** (`output/SP500.csv` 완료)
* **KOSPI** (`output/KOSPI.csv` 완료)
* **10YUSB** (`output/10YUSB.csv` 완료)
* **USDKRW** (`output/USDKRW.csv` 완료)