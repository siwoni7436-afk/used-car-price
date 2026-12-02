# 중고차 가격 예측 서비스 (현대자동차)

중고차 정보를 입력하면 머신러닝 회귀 모델로 시세를 예측하고,
감가상각 흐름과 매물 가격의 적정성을 알려주는 터미널(CLI) 프로그램입니다.

- 과목: 데이터과학과인공지능 / 과제: 데이터 기반 예측 모델 및 서비스 개발하기
- 최종 모델: GradientBoostingRegressor (평가 데이터 R² 0.966, MAE £724, MAPE 5.9%)

## 기능

| 번호 | 기능 | 설명 |
|---|---|---|
| 1 | 중고차 시세 예측 | 차종·연식·주행거리·변속기·연료·배기량을 입력하면 예상 시세와 범위를 알려줌 |
| 2 | 감가상각 시뮬레이션 | 연간 주행거리를 가정해 앞으로 N년간의 예상 가격과 감가가 큰 시기를 보여줌 |
| 3 | 매물 적정가 판단 | 매물의 판매가를 예측 시세와 비교해 저렴/적정/비쌈을 판정하고 협상가를 제안함 |

## 실행 방법

```bash
pip install -r requirements.txt
python used_car_model.py        # 모델 학습 및 models/used_car_model.joblib 저장 (약 1~2분)
python used_car_app.py          # 응용 SW 실행
python used_car_app.py --rate 2000   # 환율(1파운드당 원화) 지정
```

## 폴더 구조

```
used_car_model.py      # 모델 생성 코드: 전처리, EDA, 알고리즘 비교, 튜닝, 평가, joblib 저장
used_car_app.py        # 응용 SW: 저장된 모델을 불러와 메뉴로 기능 제공
features/
  common.py            # 모델 불러오기, 입력, 예측, 단위·환율 변환 공통 함수
  price.py             # 기능 1. 중고차 시세 예측
  depreciation.py      # 기능 2. 감가상각 시뮬레이션
  fair_price.py        # 기능 3. 매물 적정가 판단
data/hyundi.csv        # 원본 데이터
models/                # 학습된 모델 파일
figures/               # EDA·평가 그림, 알고리즘 비교 결과
```

## 데이터 출처

- Aditya Desai, "100,000 UK Used Car Data set", Kaggle
  https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
- 2020년 영국 중고차 매물을 수집한 데이터로, 이 중 현대자동차 매물(hyundi.csv, 4,860건)을 사용

## 참고

- 강의 예제 코드: https://github.com/cgsong0730/ds_and_ai
- 코드 작성에 GitHub Copilot과 AI 코딩 도구를 활용함
