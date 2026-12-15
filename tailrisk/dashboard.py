"""Read-only views for the financial risk analytics platform."""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tailrisk.brief import gemini_key, generate_brief
from tailrisk.gemini_demo import DemoBriefs

MODEL_NAMES = {
    "historical": "Historical",
    "volatility_adjusted": "Volatility-adjusted",
    "gradient_boosting": "Gradient boosting",
}
MODEL_COLORS = {
    "historical": "#626B68",
    "volatility_adjusted": "#187058",
    "gradient_boosting": "#665182",
}
MODEL_DASHES = {
    "historical": "dash",
    "volatility_adjusted": "solid",
    "gradient_boosting": "dashdot",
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
    "paper": "#F8F7F2",
    "grid": "#DDDCD2",
    "line": "#245644",
    "muted": "#515D54",
    "text": "#202B25",
    "loss": "#AA4D3A",
}
CHART_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": False}
STYLES = Path(__file__).with_name("dashboard.css")
PROJECT_TITLE = "AI-Powered Financial Risk Analytics Platform"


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
        margin={"t": 12, "b": 35, "l": 8, "r": 18},
        paper_bgcolor=PALETTE["paper"],
        plot_bgcolor=PALETTE["paper"],
        font={"family": "Arial, sans-serif", "size": 12, "color": PALETTE["muted"]},
        hoverlabel={"bgcolor": PALETTE["paper"], "bordercolor": PALETTE["grid"],
                    "font_color": PALETTE["text"]},
        legend={"orientation": "h", "x": 0, "y": 1.025, "yanchor": "bottom"},
        xaxis={"showgrid": False, "showline": True, "linecolor": PALETTE["grid"],
               "zeroline": False, "automargin": True},
        yaxis={"gridcolor": PALETTE["grid"], "zeroline": False, "automargin": True,
               "title": y_title},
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
    title, controls = st.columns([2.6, 1], vertical_alignment="bottom", gap="large")
    with title:
        st.header("Portfolio performance", anchor=False)
        st.caption("Ten equally weighted U.S. industries, rebalanced daily. Transaction costs excluded.")
    with controls:
        window = st.selectbox("Portfolio window", range_options, key="overview-window")
    shown = history.tail(range_options[window]).copy()
    shown["relative_return"] = 100 * (shown["value"] / shown.iloc[0]["value"] - 1)
    last = shown.iloc[-1]
    trend, summary = st.columns([3.05, 1], gap="large")
    with trend:
        st.subheader("Cumulative return", anchor=False)
        st.caption(f"{date_label(shown['target_date'].iloc[0])} to {date_label(last['target_date'])}")
        fig = go.Figure(go.Scatter(
            x=shown["target_date"], y=shown["relative_return"], mode="lines",
            line={"width": 2.2, "color": PALETTE["line"]},
            fill="tozeroy", fillcolor="rgba(36,86,68,.10)",
            hovertemplate="%{x|%d %b %Y}<br>%{y:+.2f}%<extra></extra>",
        ))
        chart_theme(fig, height=368).update_yaxes(ticksuffix="%", zeroline=True,
                                                 zerolinecolor=PALETTE["grid"])
        plot(fig, "portfolio-return")
    with summary, st.container(key="portfolio-summary"):
        st.subheader("Portfolio at a glance", anchor=False)
        st.metric("Return in window", f"{last['relative_return']:+.1f}%")
        st.metric("Worst drawdown", f"{shown['drawdown'].min():.1f}%",
                  help="Worst decline from a prior peak in the full feature history, observed in this window.")
        st.metric("21-day volatility", f"{last['vol_21']:.2f}%",
                  help="Standard deviation of daily returns through the prior trading day.")
        st.metric("Latest daily return", f"{-last['actual_loss']:+.2f}%")

    with st.container(key="drawdown-section"):
        st.subheader("Drawdown from the running peak", anchor=False)
        fig = go.Figure(go.Scatter(
            x=shown["target_date"], y=shown["drawdown"], mode="lines",
            line={"width": 1.9, "color": PALETTE["loss"]},
            fill="tozeroy", fillcolor="rgba(170,77,58,.12)",
            hovertemplate="%{x|%d %b %Y}<br>%{y:.2f}%<extra></extra>",
        ))
        chart_theme(fig, height=223).update_yaxes(ticksuffix="%")
        plot(fig, "portfolio-drawdown")

    with st.expander("Return distribution and industry correlations"):
        losses = shown["actual_loss"]
        tail = losses[losses >= losses.quantile(0.95)]
        volatility = losses.std()
        sharpe = -losses.mean() / volatility * (252 ** 0.5) if volatility > 0 else float("nan")
        with st.container(key="distribution-metrics"):
            tail_column, sharpe_column = st.columns(2)
            tail_column.metric(
                "Historical expected shortfall (95%)", f"{tail.mean():.2f}%",
                help="Mean observed loss at or above the 95th-percentile loss in the selected window.",
            )
            sharpe_column.metric(
                "Annualized Sharpe ratio", f"{sharpe:.2f}" if pd.notna(sharpe) else "—",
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
                    zmin=-1, zmax=1, colorscale=[[0, "#AA4D3A"], [0.5, "#F8F7F2"], [1, "#245644"]],
                    hovertemplate="%{x} and %{y}<br>Pearson r = %{z:.2f}<extra></extra>",
                    colorbar={"len": 0.8, "thickness": 10},
                ))
                chart_theme(fig, height=300).update_yaxes(autorange="reversed")
                plot(fig, "industry-correlations")


def model_metrics(block: pd.DataFrame) -> None:
    results = block.set_index("model")
    lowest_score = results["mean_pinball_loss"].min()
    rows = []
    for model, label in MODEL_NAMES.items():
        if model not in results.index:
            continue
        row = results.loc[model]
        score = row["mean_pinball_loss"]
        score_class = "best-score" if score == lowest_score else ""
        rows.append(
            f'<tr><th scope="row"><span class="score-swatch" aria-hidden="true" '
            f'style="--series-color:{MODEL_COLORS[model]}"></span>{label}</th>'
            f'<td class="{score_class}">{score:.4f}</td>'
            f'<td>{row["breach_rate"]:.2%}</td>'
            f'<td>{int(row["n_breaches"]):,} / {int(row["n_predictions"]):,}</td></tr>'
        )
    st.subheader("Scores for the selected period", anchor=False)
    st.html(
        '<div class="score-wrapper"><table class="score-sheet" aria-label="Model scores">'
        '<thead><tr><th scope="col">Model</th><th scope="col">Pinball loss</th>'
        '<th scope="col">Breach rate</th><th scope="col">Days breached</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )
    st.caption("Lower pinball loss is better. A well-calibrated 95% VaR is breached on about 5% of days over time.")


def forecast_figure(rows: pd.DataFrame, marked_model: str) -> go.Figure:
    fig = go.Figure()
    realized = rows[rows["model"].eq(marked_model)]
    fig.add_trace(go.Scatter(
        x=realized["target_date"], y=realized["actual_loss"], mode="lines",
        line={"color": PALETTE["text"], "width": 2.3}, name="Actual loss",
        hovertemplate="%{y:+.2f}%<extra>Actual</extra>",
    ))
    for model, label in MODEL_NAMES.items():
        values = rows[rows["model"].eq(model)]
        fig.add_trace(go.Scatter(
            x=values["target_date"], y=values["forecast_loss"], mode="lines",
            line={"color": MODEL_COLORS[model], "width": 2.25 if model == marked_model else 1.45,
                  "dash": MODEL_DASHES[model]},
            name=label,
            hovertemplate=f"%{{y:.2f}}%<extra>{label}</extra>",
        ))
    breaches = realized[realized["breach"].astype(bool)]
    fig.add_trace(go.Scatter(
        x=breaches["target_date"], y=breaches["actual_loss"], mode="markers",
        marker={"color": PALETTE["loss"], "size": 8, "symbol": "diamond"},
        name=f"{MODEL_NAMES[marked_model]} breach",
        hovertemplate="%{y:+.2f}%<extra>Breach</extra>",
    ))
    chart_theme(fig, height=374).update_layout(hovermode="x unified", margin_t=62)
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=PALETTE["grid"])
    return fig


def show_models(data: dict) -> None:
    metrics = data["backtest"]
    forecasts = data["forecasts"]
    if metrics.empty or forecasts.empty:
        readiness()
        return

    st.header("Forecasts versus actual losses", anchor=False)
    st.caption("Compare next-day 95% value-at-risk (VaR) thresholds with observed portfolio losses.")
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
    first, last = block.iloc[0][["start_date", "end_date"]]
    rows = forecasts[forecasts["target_date"].between(first, last)]
    plot(forecast_figure(rows, marked_model), "forecast-comparison")
    model_metrics(block)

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
    chart_theme(fig, height=345).update_xaxes(title="Contribution to loss (percentage points)",
                                              showgrid=True, gridcolor=PALETTE["grid"],
                                              zeroline=True, zerolinecolor=PALETTE["muted"])
    fig.update_xaxes(automargin=True, title_standoff=10)
    fig.update_layout(margin_b=56)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def _select_replay(day: pd.Timestamp, model: str) -> None:
    st.session_state["day-target"] = day
    st.session_state["day-model"] = model


def show_day(data: dict, *, enable_ai: bool, demo_briefs: DemoBriefs | None) -> None:
    forecasts, contributions = data["forecasts"], data["contributions"]
    if forecasts.empty or contributions.empty:
        readiness()
        return

    st.header("Trading-day replay", anchor=False)
    dates = sorted(forecasts["target_date"].unique(), reverse=True)
    default_day = pd.Timestamp("2020-03-16")
    if default_day not in dates:
        default_day = forecasts.loc[forecasts["actual_loss"].idxmax(), "target_date"]
    if demo_briefs is not None and demo_briefs.source_sha256 == data["snapshot"]["source_sha256"]:
        stored = [
            (pd.Timestamp(day), model) for day, models in demo_briefs.selections.items()
            for model in models if pd.Timestamp(day) in dates and model in MODEL_NAMES
        ]
        if stored:
            st.caption("Gemini examples")
            multiple_models = len({model for _, model in stored}) > 1
            for col, (day, model) in zip(st.columns(len(stored)), stored):
                label = f"{date_label(day)} · {MODEL_NAMES[model]}" if multiple_models else date_label(day)
                col.button(label, key=f"gemini-example-{day.date()}-{model}", width="stretch",
                           on_click=_select_replay, args=(day, model))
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
    with st.container(key="replay-metrics"):
        kpis = st.columns(3, gap="medium")
        kpis[0].metric("Actual loss", f"{actual:+.3f}%")
        kpis[1].metric("Forecast threshold", f"{forecast:.3f}%")
        gap = actual - forecast
        gap_label = "Breach by" if gap > 0 else "Below forecast by" if gap < 0 else "Forecast gap"
        kpis[2].metric(gap_label, f"{abs(gap):.3f} pp")

    block = contributions[contributions["trading_date"].eq(target)]
    if block.empty:
        st.info("Industry contributions are unavailable for this trading day.")
        return
    breakdown, brief = st.columns([1.75, 1], gap="large")
    with breakdown:
        st.subheader("Industry contribution to loss", anchor=False)
        plot(industry_figure(block), "loss-contributions")
        st.caption(f"The ten weighted contributions sum to {block['loss_contribution'].sum():+.3f} percentage points.")
    with brief:
        st.subheader("Risk brief", anchor=False)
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
        brief_body = st.container(key="brief-body")
        available = enable_ai and bool(gemini_key())
        cached = st.session_state.get("ai_brief") if available else None
        current = cached[1] if cached and cached[0] == brief_key else None
        if available and st.button(
            "Generate AI brief", key="ai-brief-button", disabled=bool(current and current["mode"] == "ai")
        ):
            with st.spinner("Gemini is selecting facts for this trading day…"):
                response = generate_brief(facts, use_ai=True)
                st.session_state["ai_brief"] = (brief_key, response)
                current = response
        recorded = demo_briefs.for_replay(
            data["snapshot"]["source_sha256"], facts["target_date"], model
        ) if demo_briefs is not None else None
        response = current if current is not None else generate_brief(facts, example_selection=recorded)
        with brief_body:
            labels = {"ai": "Gemini-selected facts", "example": "Gemini example · Generated in advance",
                      "fallback": "Fact-based summary"}
            st.caption(labels[response["mode"]])
            st.write(response["text"])
            if current is not None and response.get("error") == "quota":
                st.caption("Gemini’s request limit was reached. This summary uses verified metrics.")
            elif current is not None and response.get("error"):
                st.caption("Gemini was unavailable. This summary uses verified metrics.")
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
    st.header("Data lineage and quality", anchor=False)
    snapshot = data["snapshot"]
    transformed = data["warehouse_time"]
    runs = data["runs"]
    run = None if runs.empty else runs.iloc[0]
    with st.container(key="lineage-metrics"):
        stats = st.columns(3)
        stats[0].metric("Rows accepted", f"{int(snapshot['row_count']):,}")
        stats[1].metric("Days rejected", f"{int(snapshot['rejected_days']):,}")
        stats[2].metric("Days revised", f"{int(snapshot['revised_days']):,}")
    with st.container(key="lineage-details"):
        source, processing = st.columns(2, gap="large")
    with source:
        st.subheader("Active source snapshot", anchor=False)
        st.write(f"{date_label(snapshot['first_date'])} to {date_label(snapshot['last_date'])}")
        st.caption(f"Retrieved {time_label(snapshot['retrieved_at'])} · "
                   f"{int(snapshot['added_days']):,} added dates · {int(snapshot['removed_days']):,} removed dates")
        st.code(snapshot["source_sha256"], language=None)
        url = snapshot["source_url"]
        if url.startswith(("http://", "https://")):
            st.link_button("Open source archive", url)
        else:
            st.caption(url)
    with processing:
        st.subheader("Warehouse and model runs", anchor=False)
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


def configure_page() -> None:
    st.set_page_config(page_title=PROJECT_TITLE, layout="wide")


def render(db_path: Path, *, enable_ai: bool = True, demo_briefs: DemoBriefs | None = None) -> None:
    st.html(STYLES)

    data = {}
    db_error = False
    if db_path.is_file():
        try:
            data = read_dashboard(str(db_path.resolve()), db_path.stat().st_mtime_ns)
        except (duckdb.Error, OSError):
            db_error = True
    snapshot_note = ""
    if data:
        snapshot = data["snapshot"]
        source = "Synthetic demo" if snapshot["source_url"].startswith("synthetic://") else "Historical replay"
        snapshot_note = (
            '<div class="masthead-source">'
            f'<p class="source-label">{source}</p>'
            f'<p class="source-date">Data through {date_label(snapshot["last_date"])}</p></div>'
        )
    st.html(
        f'<header class="risk-masthead"><div><h1>{PROJECT_TITLE}</h1>'
        '<p class="masthead-description">Portfolio risk forecasts, stress testing, and Gemini-assisted briefs for ten U.S. industries.</p></div>'
        f'{snapshot_note}</header>'
    )
    if db_error:
        st.error("The DuckDB database could not be read. If a refresh is in progress, reload when it finishes.")
        return
    if not data:
        readiness()
        return

    overview, models, day, pipeline = st.tabs(["Portfolio", "Model comparison", "Daily replay", "Data quality"])
    with overview:
        show_overview(data)
    with models:
        show_models(data)
    with day:
        show_day(data, enable_ai=enable_ai, demo_briefs=demo_briefs)
    with pipeline:
        show_pipeline(data)
