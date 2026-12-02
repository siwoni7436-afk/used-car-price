"""
기능 1. 중고차 시세 예측
차량 정보를 입력하면 학습된 모델로 현재 시세와 예상 가격 범위를 알려줌.
"""

from features.common import (
    KM_PER_L_PER_MPG,
    ask_car,
    describe_car,
    fill_tax_mpg,
    fmt_money,
    predict_prices,
)

TITLE = "중고차 시세 예측"


def run(bundle):
    meta = bundle["meta"]
    car = ask_car(meta)
    price = predict_prices(bundle, [car])[0]

    # 평가 데이터의 평균 절대 백분율 오차(MAPE)로 예상 범위를 표시
    err = meta["metrics"]["mape"] / 100
    low, high = price * (1 - err), price * (1 + err)
    _, mpg = fill_tax_mpg(meta, car)

    print("\n" + "=" * 56)
    print(f" {describe_car(car)}")
    print("-" * 56)
    print(f" 예상 시세     : {fmt_money(price)}")
    print(f" 예상 범위     : £{low:,.0f} ~ £{high:,.0f}  (±{err * 100:.1f}%)")
    print(f" 참고 공인연비 : {mpg * KM_PER_L_PER_MPG:.1f} km/L (같은 차종·배기량 중앙값)")
    print("=" * 56)
    print(" * 2020년 영국 중고차 시장 데이터로 학습한 모델의 예측값입니다.")
    return car, price
