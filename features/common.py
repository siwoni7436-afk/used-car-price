"""
응용 SW 공통 모듈: 저장된 모델 불러오기, 사용자 입력, 예측, 단위·통화 변환
"""

import joblib
import pandas as pd

MODEL_PATH = "models/used_car_model.joblib"
KM_PER_MILE = 1.609344
KM_PER_L_PER_MPG = 0.354006  # 영국 갤런 기준 1 mpg = 0.354 km/L
GBP_TO_KRW = 1950  # 1파운드당 원화(대략적인 값, 실행 시 --rate 옵션으로 변경 가능)


# ---------------------------------------------------------------------------
# 모델 불러오기
# ---------------------------------------------------------------------------
def load_bundle(path=MODEL_PATH):
    """used_car_model.py가 저장한 {'model': 파이프라인, 'meta': 부가정보}를 불러옴"""
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise SystemExit(
            f"모델 파일({path})이 없습니다. 먼저 'python used_car_model.py'를 실행하세요."
        )


# ---------------------------------------------------------------------------
# 입력 도우미: 잘못 입력하면 다시 물어봄
# ---------------------------------------------------------------------------
def ask_choice(title, options):
    for i, opt in enumerate(options, 1):
        print(f"  {i:>2}. {opt}")
    while True:
        s = input(f"{title} 번호 선택 > ").strip()
        if s.isdigit() and 1 <= int(s) <= len(options):
            return options[int(s) - 1]
        print("  목록에 있는 번호를 입력하세요.")


def ask_number(title, lo, hi, default=None, cast=float):
    hint = f" (기본값 {default})" if default is not None else ""
    while True:
        s = input(f"{title}{hint} > ").strip().replace(",", "")
        if s == "" and default is not None:
            return cast(default)
        try:
            v = cast(s)
        except ValueError:
            print("  숫자를 입력하세요.")
            continue
        if lo <= v <= hi:
            return v
        print(f"  {lo} ~ {hi} 사이 값을 입력하세요.")


def ask_car(meta):
    """차종 → 연식 → 주행거리 → 변속기 → 연료 → 배기량 순서로 차량 정보를 입력받음"""
    info = meta["model_info"]
    print("\n[차량 정보 입력]")
    model = ask_choice("차종", sorted(info))
    mi = info[model]
    y_lo, y_hi = mi["year_range"]
    year = ask_number(f"연식 ({y_lo}~{meta['base_year']})", y_lo, meta["base_year"], cast=int)
    mileage_km = ask_number("주행거리(km)", 0, 400_000, cast=float)
    print("변속기")
    transmission = ask_choice("변속기", mi["transmissions"])
    print("연료")
    fuel = ask_choice("연료", mi["fuel_types"])
    print("배기량(L)")
    engine = ask_choice("배기량", mi["engine_sizes"])
    return {
        "model": model,
        "year": year,
        "mileage_km": mileage_km,
        "transmission": transmission,
        "fuelType": fuel,
        "engineSize": engine,
    }


# ---------------------------------------------------------------------------
# 예측
# ---------------------------------------------------------------------------
def fill_tax_mpg(meta, car):
    """세금·연비는 사용자가 모르는 경우가 많아 같은 차종·배기량·연료의 중앙값으로 채움"""
    for row in meta["defaults"]:
        if (row["model"], row["engineSize"], row["fuelType"]) == (
            car["model"], car["engineSize"], car["fuelType"]
        ):
            return row["tax"], row["mpg"]
    return meta["global_tax"], meta["global_mpg"]


def to_frame(meta, cars):
    rows = []
    for car in cars:
        tax, mpg = fill_tax_mpg(meta, car)
        rows.append({
            "car_age": meta["base_year"] - car["year"],
            "mileage": car["mileage_km"] / KM_PER_MILE,  # 학습 데이터는 마일 단위
            "tax": tax,
            "mpg": mpg,
            "engineSize": car["engineSize"],
            "model": car["model"],
            "transmission": car["transmission"],
            "fuelType": car["fuelType"],
        })
    return pd.DataFrame(rows, columns=meta["num_cols"] + meta["cat_cols"])


def predict_prices(bundle, cars):
    """차량 정보(dict) 리스트 → 예측 가격(파운드) 리스트"""
    X = to_frame(bundle["meta"], cars)
    return [max(0.0, float(p)) for p in bundle["model"].predict(X)]


# ---------------------------------------------------------------------------
# 출력 도우미
# ---------------------------------------------------------------------------
def krw(gbp):
    return gbp * GBP_TO_KRW


def fmt_money(gbp):
    return f"£{gbp:,.0f} (약 {krw(gbp) / 10_000:,.0f}만 원)"


def describe_car(car):
    return (
        f"{car['year']}년식 {car['model']} {car['engineSize']}L {car['fuelType']} "
        f"{car['transmission']}, {car['mileage_km']:,.0f}km"
    )
