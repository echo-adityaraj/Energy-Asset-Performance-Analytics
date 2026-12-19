from sklearn.metrics import root_mean_squared_error, r2_score
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analysis import ROOT, FEATURES, LABELS, evaluate

st.set_page_config(page_title="Plant performance", layout="wide")
st.caption("COMBINED CYCLE POWER PLANT   /   UCI   •   2006–2011")
st.title("Power output & performance")
st.write("Hourly averages at full load. Each point represents one observation. Workbook rows are shuffled.")


@st.cache_data(show_spinner="Training three regressors and calculating XGBoost SHAP values…")
def load(workbook_time, code_time):
    return evaluate()


data, test, scores, effects = load(*[(ROOT / f).stat().st_mtime for f in ("Folds5x2_pp.xlsx", "analysis.py")])
teal, orange = "#00796B", "#C45225"


columns = {**LABELS, "PE": "Electrical output (MW)", "Residual": "Residual (MW)"}


within = "Within threshold"
below = "Below predicted output"
above = "Above predicted output"
colors = {within: teal, below: orange, above: "#3455B5"}


def chart(fig):
    fig.update_layout(
        height=550, margin=dict(l=20, r=30, t=40, b=30),
        font=dict(size=16, color="#133344"), hoverlabel=dict(font_size=15),
        legend=dict(orientation="h", y=-.2, yanchor="top", title_text="", font_size=15))
    fig.update_xaxes(automargin=True, tickfont_size=15, title_font_size=17)
    fig.update_yaxes(automargin=True, tickfont_size=15, title_font_size=17)
    st.plotly_chart(fig, use_container_width=True, theme=None)


performance, sensors, explain = st.tabs(["Performance", "Sensor relationships", "SHAP explanations · XGBoost"])
with performance:
    a, b, c = st.columns(3)
    model = a.selectbox("Regression model", scores.index.tolist(), index=2)
    limits = b.slider("Temperature range (°C)", 0, 40, (0, 40))
    threshold = c.number_input("Deviation threshold (MW)", 0.0, value=5.0, step=.5)
    sample = test[test.AT.between(*limits)].copy()
    if sample.empty:
        st.warning("No test readings in this range. Widen the temperature interval.")
    else:
        sample["Residual"] = err = sample.PE - sample[model]
        sample["Category"] = within
        sample.loc[err < -threshold, "Category"] = below
        sample.loc[err > threshold, "Category"] = above
        counts = sample.Category.value_counts().reindex(colors, fill_value=0)
        st.caption(f"{len(sample):,} of {len(test):,} test observations · Residual = actual − predicted. Negative values mean output fell below the estimate.")
        r2 = (f"{r2_score(sample.PE, sample[model]):.4f}"
              if sample.PE.nunique() > 1 else "N/A")
        kpis = [
            ("Mean absolute error", f"{err.abs().mean():.2f} MW"),
            ("RMSE", f"{root_mean_squared_error(sample.PE, sample[model]):.2f} MW"),
            ("R²", r2),
            ("Within threshold", f"{counts[within]/len(err):.1%}"),
            ("Actual mean", f"{sample.PE.mean():.2f} MW"),
            ("Predicted mean", f"{sample[model].mean():.2f} MW"),
            ("Mean residual", f"{err.mean():+.2f} MW"),
            ("Largest absolute error", f"{err.abs().max():.2f} MW"),
        ]
        for start in (0, 4):
            for col, (label, value) in zip(st.columns(4), kpis[start:start+4]):
                col.metric(label, value)
        if r2 == "N/A":
            st.caption("R² requires at least two distinct actual output values.")
        st.subheader("Performance deviations")
        st.caption(f"Residuals from −{threshold:g} to +{threshold:g} MW are within threshold, including both endpoints.")
        summary = counts.rename_axis("Category").reset_index(name="Observations")
        summary["Share"] = summary.Observations.map(lambda n: f"{n/len(err):.1%}")
        st.dataframe(summary, hide_index=True, width="stretch", row_height=40,
                     column_config={"Observations": st.column_config.NumberColumn(format="localized")})
        left, right = st.columns(2)
        for col, x, y, title in [(left, "PE", model, "Actual vs predicted"),
                                 (right, model, "Residual", "Residuals vs predicted")]:
            with col:
                st.subheader(title)
                fig = px.scatter(sample.reset_index(), x=x, y=y, color="Category", opacity=.65,
                                 hover_data=["Workbook row"] + FEATURES,
                                 labels={**columns, "PE":"Actual output (MW)", model:"Predicted output (MW)"},
                                 color_discrete_map=colors, category_orders={"Category": list(colors)})
                if x == "PE":
                    bounds = sample[[x,y]]
                    lo, hi = bounds.min().min(), bounds.max().max()
                    fig.add_shape(type="line", x0=lo, x1=hi, y0=lo, y1=hi, line_dash="dot")
                else:
                    fig.add_hline(y=0)
                    for level in (-threshold, threshold):
                        fig.add_hline(y=level, line_dash="dot", line_color=colors[below if level < 0 else above])
                chart(fig)
        st.subheader("Residual distribution")
        histogram = px.histogram(sample, x="Residual", nbins=45, labels=columns,
                                 color_discrete_sequence=[teal])
        histogram.update_layout(bargap=.04, yaxis_title="Observations")
        histogram.add_vline(x=0, line_color="#133344")
        if threshold:
            for cutoff in (-threshold, threshold):
                histogram.add_vline(x=cutoff, line_dash="dash", line_color=colors[below if cutoff < 0 else above])
        chart(histogram)
        st.subheader("Observations outside the threshold")
        st.caption("Rows are ordered by absolute error. Deviations alone do not establish equipment faults.")
        report = sample[["Category", "PE", model, "Residual"] + FEATURES].sort_values("Residual", key=abs, ascending=False)
        report = report.rename(columns={**columns, model: f"{model} prediction (MW)"})
        if counts[below] + counts[above]:
            st.dataframe(report[report.Category != within].round(2), height=360, width="stretch", row_height=38)
        else:
            st.success("All errors fall within the threshold.")
        st.download_button("Download filtered predictions", report.to_csv(), "performance.csv")
    st.subheader("Model comparison · full test set")
    st.caption(f"{len(data)-len(test):,} training rows · {len(test):,} test rows · Identical sensor readings stay in the same split. Lower MAE and RMSE and higher R² are better.")
    st.dataframe(scores.rename_axis("Model").style.format("{:.4f}"), width="stretch", row_height=42)
with sensors:
    st.subheader(f"Sensor relationships · all {len(data):,} observations")
    feature = st.selectbox("Sensor", FEATURES, format_func=LABELS.get)
    st.subheader("Electrical output by sensor reading")
    chart(px.scatter(data, x=feature, y="PE", opacity=.25, labels=columns, color_discrete_sequence=[teal]))
    st.subheader("Pearson correlation")
    heatmap = px.imshow(data.rename(columns=columns).corr(), text_auto=".2f", aspect="auto",
                        zmin=-1, zmax=1, color_continuous_scale=[orange,"white",teal])
    heatmap.update_traces(textfont_size=17)
    heatmap.update_xaxes(tickangle=-25)
    chart(heatmap)
    stats = data.describe().T.rename(index=columns, columns={
        "count":"Readings", "mean":"Mean", "std":"Std. dev.", "min":"Minimum",
        "50%":"Median", "max":"Maximum"})
    st.dataframe(stats.rename_axis("Measurement").style.format(precision=2).format(
        "{:,.0f}", subset=["Readings"]), width="stretch", row_height=42)

with explain:
    st.subheader("Global SHAP feature importance")
    st.caption(f"Mean absolute contribution across all {len(test):,} XGBoost test predictions. Performance filters do not apply here.")
    importance = effects[FEATURES].abs().mean().rename(index=LABELS).sort_values()
    bars = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h",
                            marker_color=teal, texttemplate="%{x:.2f}", textposition="outside"))
    bars.update_xaxes(title="Mean absolute SHAP value (MW)", range=[0, importance.max()*1.15])
    chart(bars)
    st.subheader("Individual prediction")
    row = st.selectbox("Test observation by workbook row", sorted(test.index))
    base = effects.at[row, "Base"]
    predicted = test.at[row, "XGBoost"]
    values = effects.loc[row, FEATURES].sort_values(key=abs, ascending=False)
    for col, label, number in zip(st.columns(3), ["Baseline", "Predicted output", "Actual output"],
                                  [base, predicted, test.at[row, "PE"]]):
        col.metric(label, f"{number:.2f} MW")
    driver = values.index[0]
    direction = "raised" if values.iloc[0] > 0 else "lowered"
    st.write(f"{LABELS[driver]} had the largest contribution. It {direction} the estimate by {abs(values.iloc[0]):.2f} MW relative to the baseline.")
    names = [f"{LABELS[k]}<br>{test.at[row,k]:.2f}" for k in values.index]
    waterfall = go.Figure(go.Waterfall(
        x=["Baseline", *names, "Prediction"], y=[base, *values, 0],
        measure=["absolute", *(["relative"] * len(values)), "total"],
        text=[f"{base:.2f}", *[f"{v:+.2f}" for v in values], f"{predicted:.2f}"],
        textposition="outside", increasing_marker_color=teal,
        decreasing_marker_color=orange, totals_marker_color="#133344"))
    levels = [base, *(base + values.cumsum())]
    pad = max(2, (max(levels)-min(levels))*.2)
    waterfall.update_yaxes(title="Electrical output (MW)", range=[min(levels)-pad, max(levels)+pad])
    waterfall.update_xaxes(tickangle=-20)
    chart(waterfall)
    st.caption("Teal contributions increase the estimate and orange contributions decrease it. SHAP explains model behavior and cannot establish causation.")
