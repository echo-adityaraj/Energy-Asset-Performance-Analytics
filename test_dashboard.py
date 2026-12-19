import pandas as pd
from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_dashboard():
    app = AppTest.from_file("app.py", default_timeout=150).run()
    assert not app.exception, app.exception
    assert len(app.get("plotly_chart")) == 7
    assert app.metric[1].value == "2.91 MW"
    assert app.metric[2].value == "0.9712"
    summary = app.dataframe[0].value
    assert summary["Category"].tolist() == [
        "Within threshold", "Below predicted output", "Above predicted output"]
    assert summary["Observations"].tolist() == [1769, 69, 75]
    assert len(app.dataframe[1].value) == 144
    app.selectbox[2].select_index(2)
    app.selectbox[0].select("Random forest")
    app.selectbox[1].select("RH")
    app.slider[0].set_range(15, 25)
    app.number_input[0].set_value(3.).run()
    assert not app.exception and len(app.metric) == 11
    data = pd.read_csv(Path(__file__).parent / "results/predictions.csv")
    subset = data[data.AT.between(15, 25)]
    residuals = subset.PE - subset["Random forest"]
    assert app.dataframe[0].value["Observations"].tolist() == [
        (residuals.abs() <= 3).sum(), (residuals < -3).sum(), (residuals > 3).sum()]
    squared = (subset.PE - subset["Random forest"])**2
    assert app.metric[1].value == f"{squared.mean()**.5:.2f} MW"
    score = 1 - squared.sum() / ((subset.PE - subset.PE.mean())**2).sum()
    assert app.metric[2].value == f"{score:.4f}"
    app.number_input[0].set_value(100.).run()
    assert app.dataframe[0].value["Observations"].tolist() == [len(subset), 0, 0]
    app.slider[0].set_range(0, 1).run()
    assert not app.exception and app.warning


if __name__ == "__main__":
    test_dashboard()
