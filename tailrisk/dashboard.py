"""Read-only views for the TailRisk portfolio monitor."""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tailrisk.brief import generate_brief

MODEL_NAMES = {
    "historical": "Historical",
    "volatility_adjusted": "Volatility-adjusted",
    "gradient_boosting": "Gradient boosting",
}
MODEL_COLORS = {
    "historical": "#93ACE1",
    "volatility_adjusted": "#5EE2BD",
    "gradient_boosting": "#BDD20A",
}
INDUSTRY_NAMES = {
    "NoDur": "Consumer nondurables",
    "Durbl": "Consumer durables",
    "Manuf": "Manufacturing",
    "Enrgy": "Energy",
    "HiTec": "Technology",
    "Telcm": "Telecom",
    "Shops": "Retail",
    "Hlth": "Health",
    "Utils": "Utilities",
    "Other": "Other",
}
PERIOD_NAMES = {
    "validation": "Validation · 2015–2020",
    "holdout": "Holdout · 2021–2025",
    "stress_2020_03": "Stress replay · March 2020",
    "stress_2022": "Stress replay · 2022",
}
PALETTE = {
    "panel": "#111C2C",
    "grid": "#24344A",
    "line": "#5EE2BD",
    "muted": "#A9B8CD",
    "text": "#EBF1FA",
    "loss": "#FF987D",
}
CHART_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": False}

STYLES = """
<style>
.block-container {max-width: 86rem; padding-top: 3.2rem; padding-bottom: 3rem;}
.st-key-page-header {border-bottom: 1px solid #283951; padding-bottom: .65rem; margin-bottom: .7rem;}
.st-key-page-header h1 {font-size: clamp(2rem, 5vw, 3.7rem); line-height: 1.05; letter-spacing: -.065em;}
.st-key-page-header [data-testid="stCaptionContainer"] p {color: #9AC9BF; font-weight: 600;}
div[data-baseweb="tab-list"] {gap: clamp(.2rem, 1.6vw, 1.5rem); overflow-x: auto;}
button[data-baseweb="tab"] {white-space: nowrap;}
[data-testid="stMetric"] {background: #111C2C; border-color: #283951; border-radius: .75rem;}
[data-testid="stMetricLabel"] {color: #A9B8CD;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; letter-spacing: -.04em;}
[data-testid="stMetricValue"] > div {overflow: visible; white-space: normal;}
[data-testid="stPlotlyChart"] {border: 1px solid #283951; border-radius: .75rem; overflow: hidden;}
</style>
"""


@st.cache_data(ttl=30, show_spinner=False)
def read_dashboard(db_path: str, db_version: int) -> dict:
    """Read tables from one transaction so refreshes never mix snapshots."""
    with duckdb.connect(db_path, read_only=True) as connection:
        connection.execute("BEGIN TRANSACTION")
        tables = {
            row[0] for row in connection.execute(
                "select table_name from information_schema.tables where table_schema = 'main'"
            ).fetchall()
        }
        if not {"active_snapshot", "source_snapshots"}.issubset(tables):
            return {}

        snapshot = connection.execute("""
            select s.* from source_snapshots s
            join active_snapshot a using (source_sha256)
        """).fetchdf()
        if snapshot.empty:
            return {}

        source_hash = snapshot.iloc[0]["source_sha256"]
        result = {
            "snapshot": snapshot.iloc[0].to_dict(),
            "features": pd.DataFrame(),
            "contributions": pd.DataFrame(),
            "forecasts": pd.DataFrame(),
            "backtest": pd.DataFrame(),
            "runs": pd.DataFrame(),
            "warehouse_time": None,
        }
        result["snapshot_history"] = connection.execute("""
            select left(source_sha256, 12) as snapshot, retrieved_at, first_date, last_date,
                   row_count, rejected_days, revised_days
            from source_snapshots order by retrieved_at desc limit 10
        """).fetchdf()
        if "mart_features" in tables:
            result["features"] = connection.execute("""
                select target_date, latest_input_date, actual_loss, vol_21
                from mart_features where source_sha256 = ?
                order by target_date
            """, [source_hash]).fetchdf()
        if "fct_contributions" in tables:
            result["contributions"] = connection.execute("""
                select trading_date, industry, return_pct, weight, loss_contribution
                from fct_contributions where source_sha256 = ?
                order by trading_date, industry
            """, [source_hash]).fetchdf()
        if "warehouse_runs" in tables:
            result["warehouse_time"] = connection.execute("""
                select max(transformed_at) from warehouse_runs where source_sha256 = ?
            """, [source_hash]).fetchone()[0]

        if {"model_runs", "fct_forecasts", "mart_backtest"}.issubset(tables):
            result["runs"] = connection.execute("""
                select run_id, evaluated_at_utc, validation_winner, end_year
                from model_runs where source_sha256 = ?
                order by end_year desc, evaluated_at_utc desc
            """, [source_hash]).fetchdf()
            if not result["runs"].empty:
                run_id = result["runs"].iloc[0]["run_id"]
                result["forecasts"] = connection.execute("""
                    select * from fct_forecasts where run_id = ?
                    order by target_date, model
                """, [run_id]).fetchdf()
                result["backtest"] = connection.execute("""
                    select * from mart_backtest where run_id = ?
                """, [run_id]).fetchdf()
        connection.execute("COMMIT")

    for key, column in (
        ("features", "target_date"),
        ("contributions", "trading_date"),
        ("forecasts", "target_date"),
        ("backtest", "start_date"),
        ("backtest", "end_date"),
    ):
        if not result[key].empty:
            result[key][column] = pd.to_datetime(result[key][column])
    return result


def chart_theme(fig: go.Figure, *, height: int = 320, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"t": 28, "b": 24, "l": 18, "r": 20},
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        font={"family": "Inter, Arial, sans-serif", "size": 13, "color": PALETTE["muted"]},
        hoverlabel={"bgcolor": "#172437", "font_color": PALETTE["text"]},
        legend={"orientation": "h", "x": 0, "y": -0.17, "yanchor": "top"},
        xaxis={"gridcolor": PALETTE["grid"], "zeroline": False, "title": None},
        yaxis={"gridcolor": PALETTE["grid"], "zeroline": False, "title": y_title},
    )
    return fig


def plot(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, theme=None, config=CHART_CONFIG, width="stretch", key=key)


def date_label(value) -> str:
    if pd.isna(value):
        return "—"
    date = pd.Timestamp(value)
    return f"{date.day} {date:%b %Y}"


def time_label(value) -> str:
    if pd.isna(value):
        return "—"
    timestamp = pd.Timestamp(value)
    if timestamp.tz:
        timestamp = timestamp.tz_convert("UTC")
    return f"{date_label(timestamp)} · {timestamp:%H:%M} UTC"


def readiness() -> None:
    st.info("Run the pipeline to populate this view.")
    st.code("python -m tailrisk demo", language="shell")


def show_overview(data: dict) -> None:
    history = data["features"].copy()
    if history.empty:
        readiness()
        return

    history["value"] = (1 - history["actual_loss"] / 100).cumprod()
    history["drawdown"] = 100 * (history["value"] / history["value"].cummax().clip(lower=1) - 1)
    range_options = {
        "Last 252 trading days": 252,
        "Last 756 trading days": 756,
        "Full feature history": len(history),
    }
    controls, _ = st.columns([1, 2], vertical_alignment="bottom")
    with controls:
        window = st.selectbox("Overview window", range_options, key="overview-window")
    shown = history.tail(range_options[window]).copy()
    shown["relative_return"] = 100 * (shown["value"] / shown.iloc[0]["value"] - 1)
    last = shown.iloc[-1]
    kpis = st.columns(4)
    kpis[0].metric("Portfolio return", f"{last['relative_return']:+.1f}%", border=True)
    kpis[1].metric(
        "Worst drawdown", f"{shown['drawdown'].min():.1f}%", border=True,
        help="Worst decline from a prior peak in the full feature history, observed in this window.",
    )
    kpis[2].metric(
        "21-day volatility", f"{last['vol_21']:.2f}%", border=True,
        help="Standard deviation of daily returns through the prior trading day.",
    )
    kpis[3].metric("Latest daily loss", f"{last['actual_loss']:+.2f}%", border=True)
    st.caption(f"{date_label(shown['target_date'].iloc[0])} to {date_label(last['target_date'])} · "
               "Daily rebalancing to ten equal industry weights · Transaction costs excluded")

    trend, drawdown = st.columns([1.45, 1])
    with trend:
        st.subheader("Growth since window start")
        fig = go.Figure(go.Scatter(
            x=shown["target_date"], y=shown["relative_return"], mode="lines",
            line={"width": 2.2, "color": PALETTE["line"]},
            fill="tozeroy", fillcolor="rgba(94,226,189,.09)",
            hovertemplate="%{x|%d %b %Y}<br>%{y:+.2f}%<extra></extra>",
        ))
        chart_theme(fig).update_yaxes(ticksuffix="%")
        plot(fig, "portfolio-return")
    with drawdown:
        st.subheader("Drawdown")
        fig = go.Figure(go.Scatter(
            x=shown["target_date"], y=shown["drawdown"], mode="lines",
            line={"width": 1.9, "color": PALETTE["loss"]},
            fill="tozeroy", fillcolor="rgba(255,152,125,.16)",
            hovertemplate="%{x|%d %b %Y}<br>%{y:.2f}%<extra></extra>",
        ))
        chart_theme(fig).update_yaxes(ticksuffix="%")
        plot(fig, "portfolio-drawdown")

    with st.expander("Return distribution and industry correlations"):
        losses = shown["actual_loss"]
        tail = losses[losses >= losses.quantile(0.95)]
        volatility = losses.std()
        sharpe = -losses.mean() / volatility * (252 ** 0.5) if volatility > 0 else float("nan")
        tail_column, sharpe_column = st.columns(2)
        tail_column.metric(
            "Historical expected shortfall (95%)", f"{tail.mean():.2f}%", border=True,
            help="Mean observed loss at or above the 95th-percentile loss in the selected window.",
        )
        sharpe_column.metric(
            "Annualized Sharpe ratio", f"{sharpe:.2f}" if pd.notna(sharpe) else "—", border=True,
            help="Mean daily return divided by its sample standard deviation, scaled by √252. Risk-free rate is zero.",
        )
        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Histogram(
                x=-shown["actual_loss"], nbinsx=48,
                marker_color=PALETTE["line"],
                hovertemplate="Return %{x:.2f}%<br>%{y} days<extra></extra>",
            ))
            chart_theme(fig, height=300, y_title="Trading days").update_xaxes(title="Daily return (%)")
            plot(fig, "return-distribution")
        with right:
            contributions = data["contributions"]
            if not contributions.empty:
                industry_returns = contributions[
                    contributions["trading_date"].isin(shown["target_date"])
                ].pivot(index="trading_date", columns="industry", values="return_pct")
                correlation = industry_returns.corr()
                fig = go.Figure(go.Heatmap(
                    z=correlation, x=correlation.columns, y=correlation.columns,
                    zmin=-1, zmax=1, colorscale=[[0, "#FF987D"], [0.5, "#15263D"], [1, "#5EE2BD"]],
                    hovertemplate="%{x} and %{y}<br>Pearson r = %{z:.2f}<extra></extra>",
                    colorbar={"len": 0.8, "thickness": 10},
                ))
                chart_theme(fig, height=300).update_yaxes(autorange="reversed")
                plot(fig, "industry-correlations")


def model_metrics(block: pd.DataFrame) -> None:
    results = block.set_index("model")
    for column, model in zip(st.columns(3), MODEL_NAMES):
        if model not in results.index:
            continue
        row = results.loc[model]
        with column:
            st.metric(
                MODEL_NAMES[model], f"{row['mean_pinball_loss']:.4f}", border=True,
                help="Mean pinball loss in percentage points. Lower scores indicate better forecasts.",
            )
            st.caption(f"{row['breach_rate']:.1%} breached · {int(row['n_breaches'])} of "
                       f"{int(row['n_predictions']):,} trading days")


def forecast_figure(rows: pd.DataFrame, marked_model: str) -> go.Figure:
    fig = go.Figure()
    realized = rows[rows["model"].eq(marked_model)]
    fig.add_trace(go.Scatter(
        x=realized["target_date"], y=realized["actual_loss"], mode="lines",
        line={"color": "#F1F4FE", "width": 2}, name="Actual loss",
        hovertemplate="%{y:+.2f}%<extra>Actual</extra>",
    ))
    for model, label in MODEL_NAMES.items():
        values = rows[rows["model"].eq(model)]
        fig.add_trace(go.Scatter(
            x=values["target_date"], y=values["forecast_loss"], mode="lines",
            line={"color": MODEL_COLORS[model], "width": 1.7}, name=label,
            hovertemplate=f"%{{y:.2f}}%<extra>{label}</extra>",
        ))
    breaches = realized[realized["breach"].astype(bool)]
    fig.add_trace(go.Scatter(
        x=breaches["target_date"], y=breaches["actual_loss"], mode="markers",
        marker={"color": PALETTE["loss"], "size": 9, "symbol": "diamond"},
        name=f"{MODEL_NAMES[marked_model]} breach",
        hovertemplate="%{y:+.2f}%<extra>Breach</extra>",
    ))
    chart_theme(fig, height=390, y_title="Daily portfolio loss (%)").update_layout(hovermode="x unified")
    fig.update_yaxes(ticksuffix="%")
    return fig


def show_models(data: dict) -> None:
    metrics = data["backtest"]
    forecasts = data["forecasts"]
    if metrics.empty or forecasts.empty:
        readiness()
        return

    st.subheader("Forecasts versus actual losses")
    controls = st.columns(2)
    periods = [period for period in PERIOD_NAMES if period in metrics["period"].values]
    if not periods:
        st.info("The selected run has no evaluation periods.")
        return
    default_period = periods.index("stress_2020_03") if "stress_2020_03" in periods else 0
    with controls[0]:
        period = st.selectbox("Evaluation period", periods, index=default_period,
                              format_func=PERIOD_NAMES.get, key="forecast-period")
    with controls[1]:
        marked_model = st.selectbox("Highlight breaches for", list(MODEL_NAMES), index=1,
                                    format_func=MODEL_NAMES.get, key="forecast-breach-model")
    block = metrics[metrics["period"].eq(period)]
    model_metrics(block)
    first, last = block.iloc[0][["start_date", "end_date"]]
    rows = forecasts[forecasts["target_date"].between(first, last)]
    plot(forecast_figure(rows, marked_model), "forecast-comparison")
    st.caption("A breach occurs when the actual loss exceeds the one-day 95% Value at Risk "
               "(VaR). Over long periods, a calibrated estimate should be breached about 5% of the time.")

    with st.expander("Breach runs and rolling calibration"):
        details = block[["model", "n_breaches", "breach_rate", "max_breach_gap", "longest_breach_streak"]].copy()
        details["model"] = details["model"].map(MODEL_NAMES)
        details["breach_rate"] = 100 * details["breach_rate"]
        st.dataframe(
            details,
            hide_index=True,
            column_config={
                "model": "Model",
                "n_breaches": "Breaches",
                "breach_rate": st.column_config.NumberColumn("Breach rate (%)", format="%.2f"),
                "max_breach_gap": st.column_config.NumberColumn("Largest miss (pp)", format="%.2f"),
                "longest_breach_streak": "Longest streak (days)",
            },
        )
        fig = go.Figure()
        all_history = forecasts[forecasts["model"].eq(marked_model)].copy()
        rolling_rate = all_history["breach"].astype(int).rolling(60).mean()
        view = all_history["target_date"].between(first, last)
        fig.add_trace(go.Scatter(
            x=all_history.loc[view, "target_date"], y=100 * rolling_rate[view],
            mode="lines", line={"color": MODEL_COLORS[marked_model], "width": 2},
            hovertemplate="%{y:.1f}%<extra>Rolling breach rate</extra>",
        ))
        fig.add_hline(y=5, line_dash="dot", line_color=PALETTE["muted"])
        chart_theme(fig, height=265, y_title="60-day breach rate").update_yaxes(ticksuffix="%")
        plot(fig, "rolling-calibration")
        annual = metrics[metrics["period"].astype(str).str.fullmatch(r"\d{4}")].sort_values("period")
        if not annual.empty:
            yearly = annual.pivot(index="period", columns="model", values="mean_pinball_loss")
            yearly = yearly.rename(columns=MODEL_NAMES).rename_axis("Year").reset_index()
            st.caption("Mean pinball loss by year · lower is better")
            st.dataframe(yearly, hide_index=True)


def industry_figure(block: pd.DataFrame) -> go.Figure:
    ordered = block.sort_values("loss_contribution")
    labels = ordered["industry"].map(INDUSTRY_NAMES).fillna(ordered["industry"])
    fig = go.Figure(go.Bar(
        x=ordered["loss_contribution"], y=labels, orientation="h",
        marker_color=[PALETTE["loss"] if x > 0 else PALETTE["line"] for x in ordered["loss_contribution"]],
        hovertemplate="%{y}<br>%{x:+.3f} pp<extra></extra>",
    ))
    chart_theme(fig, height=368).update_xaxes(title="Weighted loss contribution (percentage points)",
                                              zeroline=True, zerolinecolor=PALETTE["muted"])
    fig.update_xaxes(automargin=True, title_standoff=10)
    fig.update_layout(margin_b=56)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def show_day(data: dict) -> None:
    forecasts, contributions = data["forecasts"], data["contributions"]
    if forecasts.empty or contributions.empty:
        readiness()
        return

    st.subheader("Trading-day replay")
    dates = sorted(forecasts["target_date"].unique(), reverse=True)
    default_day = pd.Timestamp("2020-03-16")
    if default_day not in dates:
        default_day = forecasts.loc[forecasts["actual_loss"].idxmax(), "target_date"]
    left, right = st.columns(2)
    with left:
        target = st.selectbox(
            "Trading date", dates, index=dates.index(default_day), format_func=date_label, key="day-target",
        )
    with right:
        model = st.selectbox("Forecast model", list(MODEL_NAMES), index=1, format_func=MODEL_NAMES.get,
                             key="day-model")
    day = forecasts[forecasts["target_date"].eq(target)]
    row = day[day["model"].eq(model)].iloc[0]
    actual, forecast = float(row["actual_loss"]), float(row["forecast_loss"])
    kpis = st.columns(3)
    kpis[0].metric("Actual loss", f"{actual:+.3f}%", border=True)
    kpis[1].metric("Forecast threshold", f"{forecast:.3f}%", border=True)
    kpis[2].metric("Actual less forecast", f"{actual - forecast:+.3f} pp", border=True)

    block = contributions[contributions["trading_date"].eq(target)]
    if block.empty:
        st.info("Industry contributions are unavailable for this trading day.")
        return
    breakdown, brief = st.columns([1.35, 1])
    with breakdown:
        st.subheader("Industry contribution to loss")
        plot(industry_figure(block), "loss-contributions")
        st.caption(f"The ten weighted contributions sum to {block['loss_contribution'].sum():+.3f} percentage points.")
    with brief:
        st.subheader("Risk brief")
        features = data["features"]
        prior_volatility = features.loc[features["target_date"].eq(target), "vol_21"]
        facts = {
            "target_date": pd.Timestamp(target).date().isoformat(),
            "actual_loss": actual,
            "forecast_loss": forecast,
            "model": model,
            "contributions": dict(zip(block["industry"], block["loss_contribution"].astype(float))),
        }
        if not prior_volatility.empty and pd.notna(prior_volatility.iloc[0]):
            facts["vol_21"] = float(prior_volatility.iloc[0])
        brief_key = (str(row["run_id"]), facts["target_date"], model)
        if st.button("Generate AI brief", type="primary", key="ai-brief-button"):
            with st.spinner("Selecting facts for this trading day…"):
                response = generate_brief(facts, use_ai=True)
                st.session_state["ai_brief"] = (brief_key, response)
        cached = st.session_state.get("ai_brief")
        response = cached[1] if cached and cached[0] == brief_key else generate_brief(facts)
        with st.container(border=True):
            st.caption("AI-selected facts" if response["mode"] == "ai" else "Fact-based summary")
            st.write(response["text"])
            if response.get("error") and cached and cached[0] == brief_key:
                st.caption("The AI brief was unavailable. This summary uses verified metrics.")
        st.caption(f"Inputs through {date_label(row['latest_input_date'])} · "
                   f"Model training cutoff {date_label(row['training_cutoff'])}")

    with st.expander("Compare all models on this day"):
        comparison = day[["model", "forecast_loss", "breach", "pinball_loss"]].copy()
        comparison["model"] = comparison["model"].map(MODEL_NAMES)
        st.dataframe(
            comparison, hide_index=True, column_config={
                "model": "Model",
                "forecast_loss": st.column_config.NumberColumn("Forecast threshold (%)", format="%.3f"),
                "breach": "Breached",
                "pinball_loss": st.column_config.NumberColumn("Pinball loss (pp)", format="%.4f"),
            },
        )


def show_pipeline(data: dict) -> None:
    st.subheader("Data lineage and quality")
    snapshot = data["snapshot"]
    transformed = data["warehouse_time"]
    runs = data["runs"]
    run = None if runs.empty else runs.iloc[0]
    stats = st.columns(3)
    stats[0].metric("Rows accepted", f"{int(snapshot['row_count']):,}", border=True)
    stats[1].metric("Days rejected", f"{int(snapshot['rejected_days']):,}", border=True)
    stats[2].metric("Days revised", f"{int(snapshot['revised_days']):,}", border=True)
    with st.container(border=True):
        st.write("**Active source snapshot**")
        st.write(f"{date_label(snapshot['first_date'])} to {date_label(snapshot['last_date'])}")
        st.caption(f"Retrieved {time_label(snapshot['retrieved_at'])} · "
                   f"{int(snapshot['added_days']):,} added dates · {int(snapshot['removed_days']):,} removed dates")
        st.code(snapshot["source_sha256"], language=None)
        url = snapshot["source_url"]
        if url.startswith(("http://", "https://")):
            st.link_button("Open source archive", url)
        else:
            st.caption(url)
    with st.container(border=True):
        st.write("**Warehouse and model runs**")
        if transformed is not None:
            st.write(f"Warehouse checks passed on {time_label(transformed)}.")
        else:
            st.write("Warehouse checks pending for this snapshot.")
        if run is not None:
            winner = MODEL_NAMES.get(run["validation_winner"], run["validation_winner"])
            st.write(f"Model run evaluated on {time_label(run['evaluated_at_utc'])} · "
                     f"Validation winner {winner}")
            st.code(str(run["run_id"]), language=None)
        else:
            st.write("Model evaluation pending for this snapshot.")
    with st.expander("Snapshot history"):
        history = data["snapshot_history"].copy()
        history["retrieved_at"] = history["retrieved_at"].map(time_label)
        st.dataframe(
            history, hide_index=True, column_config={
                "snapshot": "SHA-256 prefix",
                "retrieved_at": "Retrieved",
                "first_date": st.column_config.DateColumn("First date", format="YYYY-MM-DD"),
                "last_date": st.column_config.DateColumn("Last date", format="YYYY-MM-DD"),
                "row_count": "Accepted rows",
                "rejected_days": "Rejected days",
                "revised_days": "Revised days",
            },
        )


def render(db_path: Path) -> None:
    st.set_page_config(page_title="TailRisk | Portfolio monitor", page_icon="📉", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)

    data = {}
    db_error = False
    if db_path.is_file():
        try:
            data = read_dashboard(str(db_path.resolve()), db_path.stat().st_mtime_ns)
        except (duckdb.Error, OSError):
            db_error = True
    with st.container(key="page-header"):
        st.caption("TAILRISK / PORTFOLIO MONITOR")
        st.title("Portfolio risk")
        if data:
            snapshot = data["snapshot"]
            source = "Synthetic demo" if snapshot["source_url"].startswith("synthetic://") else "Historical replay"
            st.write(f"{source} · 10 U.S. industries · Data through {date_label(snapshot['last_date'])}")
        else:
            st.write("Compare one-day downside forecasts across ten U.S. industries.")
    if db_error:
        st.error("The DuckDB database could not be read. If a refresh is in progress, reload when it finishes.")
        return
    if not data:
        readiness()
        return

    overview, models, day, pipeline = st.tabs(["Overview", "Forecasts & stress", "Day detail", "Pipeline health"])
    with overview:
        show_overview(data)
    with models:
        show_models(data)
    with day:
        show_day(data)
    with pipeline:
        show_pipeline(data)
