# 한강 실시간 홍수 예측 및 경보 시스템

## 시스템 개요
한강 실시간 홍수 예측 및 경보 시스템은 서울 반포한강공원 일대에서 발생할 수 있는 홍수 위험을 실시간으로 감지하고 대응하기 위한 지능형 재난 대응 플랫폼이다. 본 시스템은 다양한 기상 및 수문 데이터를 통합하여 침수, 수위, 유속 변화를 상시 감시하며, 사용자에게 조기에 경보를 제공한다.

## 개발 목적
- 서울 반포한강공원 일대의 실시간 홍수 위험 예측
- 침수 위험 지역 및 시간대 선제 파악을 통한 대응 체계 구축
- 시민 및 관계기관에 대한 조기 경보 제공으로 인명 및 재산 피해 최소화

## 데이터 소스
- 기상청 초단기 강수량 데이터
- 한강에 영향을 미치는 인근 상류 하천의 수위 데이터
- RN1, 수위, 침수 면적, 유속 등 수문 모니터링 데이터

## 예측 방법
시계열 예측 모델을 활용하여 T+1시간부터 T+6시간까지의 홍수 위험을 예측한다. 주요 모델은 다음과 같다.

- ConvLSTM
- LGBM
- XGBoost
- LSTM

각 모델은 RN1, 수위, 침수 면적, 유속 시계열 입력 데이터를 기반으로 향후 홍수 발생 가능성을 산출한다.

## 기대 효과
- 실시간 홍수 감시 및 예측 정확도 향상
- 홍수 대응 의사결정의 신속성 확보
- 지역 주민 및 방문객 대상 안전 정보 제공 강화

## 코드 구조

- `hanriver/config.py` – API, 스토리지, 모델 하이퍼파라미터를 정의하는 설정 객체
- `hanriver/data_fetcher.py` – 기상청, 한강홍수통제소 API에서 실시간 강수량·수위·유속 데이터를 수집
- `hanriver/feature_engineering.py` – 시계열을 지도학습 데이터셋으로 변환하고 통계적 특징을 생성
- `hanriver/models.py` – ConvLSTM·LSTM(파이토치) 및 LGBM/XGBoost(또는 히스토그램 GBM) 기반 예측 모델 래퍼
- `hanriver/predictor.py` – 데이터 수집, 학습, 추론, 위험도 산정을 수행하는 고수준 파이프라인
- `main.py` – 명령줄 인터페이스(CLI)

## 환경 준비

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # 또는 필요 라이브러리 수동 설치
```

### 필수/선택 라이브러리

- 필수: `pandas`, `numpy`, `requests`, `scikit-learn`, `joblib`
- 선택: `torch`, `lightgbm`, `xgboost` (미설치 시 자동으로 히스토그램 GBM으로 대체)

## 실행 방법

1. [공공데이터포털](https://www.data.go.kr/)에서 기상청/한강홍수통제소 초단기 강수량·수위 API 키를 발급받는다.
2. 다음과 같이 CLI를 실행한다.

```bash
python main.py \
  --api-key <공공데이터포털 서비스키> \
  --station-id Banpo \
  --history-hours 24 \
  --forecast-horizon 6 \
  --output output/banpo_forecast.json \
  --log-level INFO
```

또는 `KMA_API_KEY` 환경변수에 서비스키를 설정한 뒤 `--api-key` 옵션을 생략할 수 있다.

3. `output/banpo_forecast.json` 파일에는 모델별 예측값과 앙상블 결과, 위험도 지표가 JSON 형태로 저장된다.

## 모델 학습 및 추론 흐름

1. `RealTimeDataFetcher`가 최근 `history-hours` 동안의 강수량·수위·유속 데이터를 불러온다.
2. `ObservationStore`가 데이터를 10분 간격으로 리샘플링하고 로컬 CSV에 누적 저장한다.
3. ConvLSTM/LSTM 시퀀스 모델과 LGBM/XGBoost 탭형 모델을 학습하거나 기학습 모델을 로드한다.
4. 각 모델의 T+1~T+6 시간 예측치를 앙상블하여 최대 수위, 강수 강도 등을 기반으로 홍수 위험도를 산출한다.

## 주의 사항

- 최초 실행 시 학습 데이터가 충분하지 않으면 일부 모델이 생략될 수 있으며, 로그를 통해 확인할 수 있다.
- 파이토치 또는 부가 라이브러리가 설치되어 있지 않은 경우 해당 모델은 자동으로 비활성화된다.
- 공공데이터포털 API 호출 제한을 고려하여 호출 주기를 조정해야 한다.

