"""
기능 3. 매물 적정가 판단
중고차 사이트에서 본 매물의 판매가를 입력하면 모델 예측 시세와 비교해
'저렴 / 적정 / 비쌈'을 판정하고 협상 목표 가격을 제안함.
"""

import features.common as common
from features.common import ask_car, ask_choice, ask_number, describe_car, fmt_money, predict_prices

TITLE = "매물 적정가 판단 (이 가격, 사도 될까?)"


def judge(listed, predicted, tolerance):
    """판매가와 예측가의 차이 비율로 판정. tolerance는 모델의 평균 오차율."""
    gap = (listed - predicted) / predicted
    if gap < -tolerance:
        return gap, "저렴", "시세보다 싼 매물입니다. 사고·침수 이력 등 싼 이유가 없는지 확인하세요."
    if gap > tolerance:
        return gap, "비쌈", "시세보다 비싼 매물입니다. 아래 목표가로 가격 협상을 시도해 보세요."
    return gap, "적정", "시세 범위 안의 매물입니다."


def run(bundle):
    meta = bundle["meta"]
    car = ask_car(meta)
    print("판매가 단위")
    unit = ask_choice("단위", ["만 원", "파운드(£)"])
    if unit == "만 원":
        listed = ask_number("판매가(만 원)", 1, 100_000) * 10_000 / common.GBP_TO_KRW  # 실행 시 지정한 환율 사용
    else:
        listed = ask_number("판매가(£)", 1, 200_000)

    predicted = predict_prices(bundle, [car])[0]
    tol = meta["metrics"]["mape"] / 100
    gap, label, advice = judge(listed, predicted, tol)

    print("\n" + "=" * 56)
    print(f" {describe_car(car)}")
    print("-" * 56)
    print(f" 판매가   : {fmt_money(listed)}")
    print(f" 예측 시세: {fmt_money(predicted)}")
    print(f" 차이     : {gap * 100:+.1f}%  (판정 기준 ±{tol * 100:.1f}%)")
    print(f" 판정     : [{label}] {advice}")
    if label == "비쌈":
        print(f" 협상 목표: {fmt_money(predicted)} 이하 (약 £{listed - predicted:,.0f} 인하 요청)")
    print("=" * 56)
    return label
