"""
중고차 가격 예측 응용 SW (used_car_app.py)

used_car_model.py가 저장한 모델(models/used_car_model.joblib)을 불러와
터미널에서 세 가지 기능을 제공한다.
  1. 중고차 시세 예측
  2. 감가상각 시뮬레이션
  3. 매물 적정가 판단

실행: python used_car_app.py            (기본 환율 1파운드 = 1,950원)
      python used_car_app.py --rate 2000 (환율 직접 지정)
"""

import argparse
import importlib

import features.common as common

# (메뉴 번호, 모듈 경로) - 기능 파일이 아직 없으면 메뉴에서 자동으로 빠짐
FEATURE_MODULES = [
    ("1", "features.price"),
    ("2", "features.depreciation"),
    ("3", "features.fair_price"),
]


def load_features():
    features = {}
    for key, path in FEATURE_MODULES:
        try:
            features[key] = importlib.import_module(path)
        except ModuleNotFoundError:
            pass
    return features


def main():
    parser = argparse.ArgumentParser(description="중고차 가격 예측 CLI")
    parser.add_argument("--rate", type=float, default=common.GBP_TO_KRW,
                        help="1파운드당 원화 환율 (기본 1950)")
    args = parser.parse_args()
    common.GBP_TO_KRW = args.rate

    bundle = common.load_bundle()
    meta = bundle["meta"]
    features = load_features()

    print("=" * 56)
    print("  중고차 가격 예측 서비스 - 현대자동차")
    print(f"  모델: {meta['algorithm']} / 평가 R² {meta['metrics']['test_r2']:.3f}"
          f" / 환율 £1 = {common.GBP_TO_KRW:,.0f}원")
    print("=" * 56)

    while True:
        print("\n[메뉴]")
        for key, mod in features.items():
            print(f"  {key}. {mod.TITLE}")
        print("  0. 종료")
        choice = input("선택 > ").strip()
        if choice == "0":
            print("이용해 주셔서 감사합니다.")
            break
        if choice in features:
            try:
                features[choice].run(bundle)
            except (KeyboardInterrupt, EOFError):
                print("\n  입력을 취소하고 메뉴로 돌아갑니다.")
        else:
            print("  메뉴 번호를 다시 입력하세요.")


if __name__ == "__main__":
    main()
