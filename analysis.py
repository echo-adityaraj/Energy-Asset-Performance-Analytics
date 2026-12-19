from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
LABELS = dict(AT="Temperature (°C)", V="Exhaust vacuum (cm Hg)",
              AP="Ambient pressure (mbar)", RH="Relative humidity (%)")
FEATURES = list(LABELS)


def evaluate():
    data = pd.read_excel(ROOT / "Folds5x2_pp.xlsx", sheet_name=0)
    assert list(data) == FEATURES + ["PE"] and np.isfinite(data.values).all()
    data.index += 2  # Excel row number
    data.index.name = "Workbook row"
    x, y = data[FEATURES], data.PE
    groups = x.groupby(FEATURES).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train, test = next(split.split(x, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=4),
        "XGBoost": XGBRegressor(n_estimators=500, max_depth=6, learning_rate=.06,
                                random_state=42, n_jobs=4, tree_method="hist")
    }
    scores = {}
    predictions = data.iloc[test].copy()
    xt, yt = x.iloc[test], y.iloc[test]
    for name, model in models.items():
        model.fit(x.iloc[train], y.iloc[train])
        pred = model.predict(xt)
        predictions[name] = pred
        scores[name] = [mean_absolute_error(yt, pred), root_mean_squared_error(yt, pred),
                        r2_score(yt, pred)]
    metrics = pd.DataFrame.from_dict(scores, orient="index", columns=["MAE (MW)", "RMSE (MW)", "R²"])
    explanation = shap.TreeExplainer(models["XGBoost"])(xt)
    effects = pd.DataFrame(explanation.values, index=xt.index, columns=FEATURES)
    effects["Base"] = explanation.base_values
    np.testing.assert_allclose(effects.sum(axis=1), predictions.XGBoost, atol=.003)
    return data, predictions, metrics, effects


if __name__ == "__main__":
    data, predictions, metrics, effects = evaluate()
    print(len(predictions), metrics, data.corr().PE, effects[FEATURES].abs().mean(), sep="\n")
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    for name, frame in dict(metrics=metrics, predictions=predictions,
                            shap_values=effects, correlations=data.corr()).items():
        frame.to_csv(output / f"{name}.csv")
