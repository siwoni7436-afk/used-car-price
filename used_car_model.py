"""
중고차 가격 예측 모델 생성 코드 (used_car_model.py)

- 데이터: Kaggle "100,000 UK Used Car Data Set" 중 현대차(hyundi.csv)
  https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
- 흐름: 데이터 불러오기 → 정제(결측·중복·이상치) → 탐색적 분석(그림 저장)
        → 여러 회귀 알고리즘 5겹 교차검증 비교 → 상위 모델 GridSearchCV 튜닝
        → 평가 데이터로 최종 평가 → joblib으로 모델 저장
- 실행: python used_car_model.py
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 그림 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/hyundi.csv"
MODEL_PATH = "models/used_car_model.joblib"
FIG_DIR = "figures"
RANDOM_STATE = 42
BASE_YEAR = 2020  # 데이터 수집 시점(2020년) 기준으로 차량 나이를 계산

NUM_COLS = ["car_age", "mileage", "tax", "mpg", "engineSize"]
CAT_COLS = ["model", "transmission", "fuelType"]
TARGET = "price"


# ---------------------------------------------------------------------------
# 1. 데이터 불러오기
# ---------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    # 현대차 파일은 세금 컬럼명이 'tax(£)'로 되어 있어 다른 브랜드 파일과 맞춰줌
    df = df.rename(columns={"tax(£)": "tax"})
    print(f"[데이터 불러오기] {df.shape[0]}행 x {df.shape[1]}열")
    return df


# ---------------------------------------------------------------------------
# 2. 데이터 정제 (3장 데이터 전처리 전략 적용)
# ---------------------------------------------------------------------------
def clean_data(df):
    log = []
    n0 = len(df)

    # (1) 문자열 앞뒤 공백 제거: 원본의 차종명이 ' Tucson'처럼 공백으로 시작함
    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip()

    # (2) 결측치 확인 및 제거
    n_na = int(df.isna().sum().sum())
    df = df.dropna()
    log.append(("결측치 제거", n_na))

    # (3) 중복 행 제거
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log.append(("중복 행 제거", n_dup))

    # (4) 잘못된 값 제거: 수집 시점 이후 연식, 배기량 0(전기차 외 오류값)
    bad = (df["year"] > BASE_YEAR) | ((df["engineSize"] == 0) & (df["fuelType"] != "Electric"))
    log.append(("오류값 제거(연식·배기량)", int(bad.sum())))
    df = df[~bad]

    # (5) 데이터가 너무 적은 범주(10건 미만)는 학습이 어려워 제외
    #     예: Getz·Accent 같은 단종 차종, 연료/변속기 'Other'
    n_rare = 0
    for col in CAT_COLS:
        counts = df[col].value_counts()
        rare = counts[counts < 10].index
        n_rare += int(df[col].isin(rare).sum())
        df = df[~df[col].isin(rare)]
    log.append(("희소 범주 제거(10건 미만)", n_rare))

    # (6) 이상치 제거 (IQR 1.5배 규칙)
    #  - 가격: 차종마다 가격대가 달라 차종별로 IQR을 계산 (전체 기준이면 정상적인 고가 SUV가 잘림)
    #  - 주행거리: 신차급(주행거리 적음)은 정상이므로 위쪽 극단값만 제거
    #  - 연비: 플러그인 하이브리드처럼 공인연비가 비정상적으로 높은 값 제거
    def iqr_bounds(s):
        q1, q3 = s.quantile([0.25, 0.75])
        return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

    lo = df.groupby("model")["price"].transform(lambda s: iqr_bounds(s)[0])
    hi = df.groupby("model")["price"].transform(lambda s: iqr_bounds(s)[1])
    out = (df["price"] < lo) | (df["price"] > hi)
    log.append(("이상치 제거(price, 차종별 IQR)", int(out.sum())))
    df = df[~out]

    for col, upper_only in [("mileage", True), ("mpg", False)]:
        lo, hi = iqr_bounds(df[col])
        out = (df[col] > hi) if upper_only else ((df[col] < lo) | (df[col] > hi))
        log.append((f"이상치 제거({col}, IQR)", int(out.sum())))
        df = df[~out]

    # (7) 특성 생성: 연식 → 차량 나이
    df = df.copy()
    df["car_age"] = BASE_YEAR - df["year"]

    print("[데이터 정제]")
    for name, n in log:
        print(f"  - {name}: {n}건")
    print(f"  => {n0}행 → {len(df)}행")
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------------------
# 3. 탐색적 분석(EDA): 4장 시각화 내용을 활용해 그림 저장
# ---------------------------------------------------------------------------
def explore(df):
    os.makedirs(FIG_DIR, exist_ok=True)
    print("[탐색적 분석]")
    print(df[["price", "car_age", "mileage", "tax", "mpg", "engineSize"]].describe().round(1).to_string())

    # 가격 분포
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["price"], bins=40, color="#4C72B0")
    axes[0].set_title("Price distribution")
    axes[0].set_xlabel("price (GBP)")
    axes[1].hist(np.log1p(df["price"]), bins=40, color="#55A868")
    axes[1].set_title("log(price) distribution")
    axes[1].set_xlabel("log(1 + price)")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/01_price_distribution.png", dpi=150)
    plt.close(fig)

    # 수치형 특성과 가격의 관계
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["car_age", "mileage", "engineSize"]):
        ax.scatter(df[col], df["price"], s=6, alpha=0.3)
        ax.set_xlabel(col)
        ax.set_ylabel("price (GBP)")
        ax.set_title(f"{col} vs price")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/02_numeric_vs_price.png", dpi=150)
    plt.close(fig)

    # 차종별 평균 가격
    by_model = df.groupby("model")["price"].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(by_model.index, by_model["mean"], color="#8172B2")
    ax.set_xlabel("mean price (GBP)")
    ax.set_title("Mean price by model")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/03_price_by_model.png", dpi=150)
    plt.close(fig)

    # 상관계수 히트맵
    corr = df[["price", "car_age", "mileage", "tax", "mpg", "engineSize"]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Correlation")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/04_correlation.png", dpi=150)
    plt.close(fig)

    print("  가격과의 상관계수:")
    print(corr["price"].drop("price").round(3).to_string())
    print(f"  그림 저장: {FIG_DIR}/01~04_*.png")
    return corr, by_model


# ---------------------------------------------------------------------------
# 4. 모델링: 전처리 파이프라인 + 여러 알고리즘 비교 (6~8장)
# ---------------------------------------------------------------------------
def make_preprocessor():
    # 수치형은 표준화, 범주형은 원-핫 인코딩 (8장 전처리 파이프라인)
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def make_pipe(regressor):
    return Pipeline([("prep", make_preprocessor()), ("reg", regressor)])


def compare_models(X_train, y_train):
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "DecisionTree": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    print("[알고리즘 비교] 5겹 교차검증 R² (학습 데이터)")
    for name, reg in candidates.items():
        scores = cross_val_score(make_pipe(reg), X_train, y_train, cv=kf, scoring="r2")
        rows.append({"model": name, "cv_r2_mean": scores.mean(), "cv_r2_std": scores.std()})
        print(f"  {name:<17} 평균 {scores.mean():.3f} (±{scores.std():.3f})")
    return pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)


def tune_models(X_train, y_train):
    """교차검증 상위 두 앙상블 모델을 GridSearchCV로 튜닝하고 더 좋은 쪽을 선택 (7장)"""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = {
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "reg__n_estimators": [200, 400],
                "reg__max_depth": [None, 20],
                "reg__min_samples_leaf": [1, 2],
                "reg__max_features": [0.5, 1.0],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "reg__n_estimators": [300, 600],
                "reg__learning_rate": [0.05, 0.1],
                "reg__max_depth": [3, 5],
            },
        ),
    }
    results = {}
    print("[하이퍼파라미터 튜닝] GridSearchCV (cv=5)")
    for name, (reg, params) in searches.items():
        grid = GridSearchCV(make_pipe(reg), params, cv=kf, scoring="r2", n_jobs=-1)
        grid.fit(X_train, y_train)
        results[name] = grid
        short = {k.replace("reg__", ""): v for k, v in grid.best_params_.items()}
        print(f"  {name:<17} 최적 {short}  CV R² {grid.best_score_:.3f}")
    best_name = max(results, key=lambda k: results[k].best_score_)
    print(f"  => 최종 선택: {best_name}")
    return best_name, results


# ---------------------------------------------------------------------------
# 5. 평가
# ---------------------------------------------------------------------------
def evaluate(model, X_train, y_train, X_test, y_test):
    pred_tr = model.predict(X_train)
    pred = model.predict(X_test)
    metrics = {
        "train_r2": r2_score(y_train, pred_tr),
        "test_r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mape": float(np.mean(np.abs((y_test - pred) / y_test)) * 100),
        "within_10pct": float(np.mean(np.abs(pred - y_test) / y_test <= 0.10) * 100),
    }
    print("[최종 평가] 평가 데이터(20%)")
    print(f"  학습 R²  : {metrics['train_r2']:.3f}")
    print(f"  평가 R²  : {metrics['test_r2']:.3f}")
    print(f"  MAE      : £{metrics['mae']:,.0f}")
    print(f"  RMSE     : £{metrics['rmse']:,.0f}")
    print(f"  MAPE     : {metrics['mape']:.1f}%")
    print(f"  오차 10% 이내 비율: {metrics['within_10pct']:.1f}%")

    # 실제값 vs 예측값 그림
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, pred, s=8, alpha=0.4)
    lim = [0, max(y_test.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("actual price (GBP)")
    ax.set_ylabel("predicted price (GBP)")
    ax.set_title(f"Actual vs Predicted (R2={metrics['test_r2']:.3f})")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/05_actual_vs_pred.png", dpi=150)
    plt.close(fig)
    return metrics, pred


def feature_importance(model):
    """트리 앙상블의 특성 중요도를 원래 특성 단위로 합산"""
    reg = model.named_steps["reg"]
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(reg.feature_importances_, index=names)
    grouped = {}
    for col in NUM_COLS + CAT_COLS:
        grouped[col] = imp[[n for n in names if n.split("__", 1)[1].startswith(col)]].sum()
    s = pd.Series(grouped).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(s.index, s.values, color="#C44E52")
    ax.set_title("Feature importance")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/06_feature_importance.png", dpi=150)
    plt.close(fig)
    print("[특성 중요도]")
    print(s.sort_values(ascending=False).round(3).to_string())
    return s.sort_values(ascending=False)


# ---------------------------------------------------------------------------
# 6. 응용 SW에서 쓸 정보와 함께 모델 저장 (joblib)
# ---------------------------------------------------------------------------
def build_meta(df, metrics, best_name, best_params):
    # 사용자가 세금·연비를 모를 때 채워 넣을 기본값: 같은 차종·배기량·연료의 중앙값
    defaults = (
        df.groupby(["model", "engineSize", "fuelType"])[["tax", "mpg"]].median().reset_index()
    )
    model_info = {}
    for m, g in df.groupby("model"):
        model_info[m] = {
            "engine_sizes": sorted(g["engineSize"].unique().tolist()),
            "fuel_types": sorted(g["fuelType"].unique().tolist()),
            "transmissions": sorted(g["transmission"].unique().tolist()),
            "year_range": (int(g["year"].min()), int(g["year"].max())),
            "count": int(len(g)),
        }
    return {
        "base_year": BASE_YEAR,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "model_info": model_info,
        "defaults": defaults.to_dict("records"),
        "global_tax": float(df["tax"].median()),
        "global_mpg": float(df["mpg"].median()),
        "mileage_max": float(df["mileage"].max()),
        "metrics": metrics,
        "algorithm": best_name,
        "best_params": {k.replace("reg__", ""): v for k, v in best_params.items()},
    }


def main():
    df = load_data(DATA_PATH)
    df, _ = clean_data(df)
    explore(df)

    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"[데이터 분할] 학습 {len(X_train)}건 / 평가 {len(X_test)}건")

    comparison = compare_models(X_train, y_train)
    best_name, grids = tune_models(X_train, y_train)
    best = grids[best_name].best_estimator_  # GridSearchCV가 전체 학습 데이터로 다시 학습한 모델

    metrics, _ = evaluate(best, X_train, y_train, X_test, y_test)
    feature_importance(best)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    bundle = {
        "model": best,
        "meta": build_meta(df, metrics, best_name, grids[best_name].best_params_),
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_mb = os.path.getsize(MODEL_PATH) / 1024 / 1024
    print(f"[모델 저장] {MODEL_PATH} ({size_mb:.1f} MB)")
    comparison.to_csv(f"{FIG_DIR}/model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
