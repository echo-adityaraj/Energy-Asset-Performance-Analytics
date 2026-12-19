# Combined cycle power plant performance

Estimate net electrical output (MW) from hourly sensor readings at full load. The Streamlit dashboard compares three regression models and explains XGBoost predictions with SHAP.

## Run locally

Use Python 3.13 (tested with 3.13.3). Keep `Folds5x2_pp.xlsx` beside `analysis.py` and run the commands from that directory. On macOS, XGBoost needs the OpenMP runtime, available via `brew install libomp`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

Open the local URL printed by Streamlit. To reproduce the results and run the checks, stop Streamlit with Ctrl+C and run these commands in the activated environment.

```sh
python3 -m pip check
python3 analysis.py
python3 test_dashboard.py
```

The analysis writes `metrics.csv`, `predictions.csv`, `shap_values.csv` and `correlations.csv` to `results/`. The smoke test uses the saved predictions to check filtered metrics. Run the analysis first to refresh them.

Streamlit trains on first load and caches the results. The dashboard works independently of the CSV exports.

## Methodology

### Preprocessing

The analysis reads the first worksheet with Pandas and checks the expected column order and that every value is finite. No imputation, scaling, or outlier removal is applied. The two tree models split on individual features, and ordinary least squares uses the original numeric units. Workbook row numbers identify observations and are excluded from training.

| Workbook column | Measurement | Role |
|---|---|---|
| AT | Ambient temperature (°C) | Input |
| V | Exhaust vacuum (cm Hg) | Input |
| AP | Ambient pressure (mbar) | Input |
| RH | Relative humidity (%) | Input |
| PE | Net electrical output (MW) | Target |

### Train–test split

The first Excel sheet contains 9,568 complete observations from 2006–2011. The other four sheets repeat those readings in different orders. All rows are retained, including 41 repeated records. GroupShuffleSplit reserves 20% of distinct sensor combinations for testing (seed 42), keeping identical inputs together. This gives 7,655 training rows (7,621 distinct input combinations) and 1,913 test rows (1,906 combinations). The pipeline checks that no input combination crosses the split. Only the four sensors enter model fitting. The target is excluded from grouping, and full-dataset correlations are descriptive only. The reported scores come from one grouped split, distinct from the original dataset’s 5×2 cross-validation protocol. Results describe one holdout at full load. The shuffled data lack timestamps, so future performance and degradation trends remain untested.

### Training and evaluation

All models fit the same training rows. The baseline uses ordinary least squares. Random forest uses 150 trees. XGBoost uses 500 boosting rounds, a maximum depth of 6, a learning rate of 0.06 and histogram-based tree construction. Both ensembles use seed 42. The model settings are fixed without a hyperparameter search.

For each held-out observation, the residual equals measured output minus predicted output.

- **MAE** averages absolute residuals in MW.
- **RMSE** takes the square root of the mean squared residual in MW, giving larger errors more weight.
- **R²** equals one minus the sum of squared residuals divided by the sum of squared deviations from the evaluation sample’s mean output. The dashboard shows N/A for constant output.

Performance KPIs and the residual histogram use the selected model and temperature interval. The comparison table always uses the entire test set. The sensor plots describe the full dataset. TreeSHAP explains XGBoost on the holdout, and the pipeline checks that each baseline plus its four contributions reproduces the prediction within numerical tolerance.

## Holdout results

| Model | MAE (MW) | RMSE (MW) | R² |
|---|---:|---:|---:|
| Linear regression | 3.626 | 4.492 | 0.9315 |
| Random forest | 2.364 | 3.199 | 0.9652 |
| XGBoost | 2.170 | 2.910 | 0.9712 |

XGBoost reduced MAE by about 40% against linear regression. Output decreased with higher temperature (Pearson r = −0.948) and exhaust vacuum readings (−0.870). Ambient pressure (+0.518) and relative humidity (+0.390) showed weaker positive associations. Sensors are correlated, so these associations cannot isolate individual physical effects.

Temperature dominated XGBoost predictions with a mean absolute SHAP contribution of 12.76 MW, followed by exhaust vacuum at 2.73 MW. Global bars rank features by mean absolute SHAP value in MW. Select a workbook row to see the waterfall start at the model baseline (454.28 MW), apply signed contributions, and end at the prediction. The final bar may differ slightly from the sum of displayed labels due to rounding. Workbook row numbers refer to the first sheet, including its header.

The performance tab starts with an illustrative 5 MW absolute error threshold. Change it to explore deviations. A negative residual means actual output was lower than predicted. At the default XGBoost settings, 1,769 readings fall within ±5 MW (inclusive), 69 fall below the lower limit and 75 exceed the upper limit. Investigate deviations alongside operational records before attributing them to equipment issues.

## Dataset credit

UCI Combined Cycle Power Plant. Pınar Tüfekci (2014), [Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods](https://doi.org/10.1016/j.ijepes.2014.02.027). See Readme.txt for the supplied dataset notes and additional references.
