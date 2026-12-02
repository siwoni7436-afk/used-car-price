"""
기능 2. 감가상각 시뮬레이션
지금 차를 계속 탈 때 앞으로 N년 동안 가격이 어떻게 떨어지는지 예측하고,
감가가 가장 큰 시기와 잔존가치가 절반 아래로 내려가는 시기를 알려줌.
"""

from features.common import ask_car, ask_number, describe_car, fmt_money, krw, predict_prices

TITLE = "감가상각 시뮬레이션 (언제 팔아야 할까?)"


def simulate(bundle, car, years, annual_km):
    """0~years년 뒤의 차량 상태(연식 -1년, 주행거리 +연간 주행거리)를 만들어 한 번에 예측"""
    future = []
    for t in range(years + 1):
        c = dict(car)
        c["year"] = car["year"] - t  # 같은 기준연도에서 차량 나이가 t년 늘어난 효과
        c["mileage_km"] = car["mileage_km"] + annual_km * t
        future.append(c)
    prices = predict_prices(bundle, future)
    # 트리 모델은 구간별로 값이 같을 수 있어, 미래 가격이 현재보다 오르지 않도록 보정
    for i in range(1, len(prices)):
        prices[i] = min(prices[i], prices[i - 1])
    return future, prices


def run(bundle):
    car = ask_car(bundle["meta"])
    annual_km = ask_number("연간 예상 주행거리(km)", 0, 100_000, default=12000)
    years = ask_number("시뮬레이션 기간(년)", 1, 10, default=5, cast=int)

    future, prices = simulate(bundle, car, years, annual_km)
    now = prices[0]

    print("\n" + "=" * 64)
    print(f" {describe_car(car)} / 연 {annual_km:,.0f}km 주행 가정")
    print("-" * 64)
    # 학습 데이터에 없던 연식·주행거리는 트리 모델이 외삽하지 못하므로 표시해 줌
    meta = bundle["meta"]
    oldest_year = meta["model_info"][car["model"]]["year_range"][0]
    max_km = meta["mileage_max"] * 1.609344
    print(f" {'시점':<6}{'주행거리':>12}{'예상 가격':>12}{'잔존가치':>10}{'1년 감가':>16}")
    out_of_range = False
    for t, (c, p) in enumerate(zip(future, prices)):
        drop = "" if t == 0 else f"-£{prices[t - 1] - p:,.0f}"
        mark = "*" if (c["year"] < oldest_year or c["mileage_km"] > max_km) else ""
        out_of_range |= bool(mark)
        print(f" {('현재' if t == 0 else f'{t}년 후'):<6}{c['mileage_km']:>12,.0f}"
              f"{'£' + format(p, ',.0f'):>12}{p / now * 100:>9.1f}%{drop:>16} {mark}")
    print("-" * 64)
    if out_of_range:
        print(" * 학습 데이터 범위(연식·주행거리)를 벗어난 시점으로, 감가가 실제보다 작게 나올 수 있음")

    drops = [prices[t - 1] - prices[t] for t in range(1, len(prices))]
    worst = drops.index(max(drops)) + 1
    print(f" {years}년간 총 감가  : {fmt_money(now - prices[-1])} "
          f"(연평균 {(now - prices[-1]) / years / now * 100:.1f}%)")
    print(f" 감가가 가장 큰 해: {worst}년 후 (-£{max(drops):,.0f}, 약 {krw(max(drops)) / 10_000:,.0f}만 원)")
    half = next((t for t, p in enumerate(prices) if p <= now * 0.5), None)
    if half is None:
        print(f" 잔존가치 50%    : {years}년 안에는 도달하지 않음")
    else:
        print(f" 잔존가치 50%    : {half}년 후 도달 → 그 전에 판매하는 것을 고려하세요")
    print("=" * 64)
    return prices
