"""Streamlit dashboard for 5G network failure detection."""

from __future__ import annotations

import time
from datetime import datetime

import pandas as pd
import streamlit as st

from data_simulator import NetworkDataSimulator, SimulationConfig
from model import FEATURE_COLUMNS, FailureDetectionModel
from utils import (
    append_to_log,
    create_anomaly_history_figure,
    create_live_figure,
    create_probability_figure,
    dataframe_to_csv_bytes,
    get_recent_normal_samples,
    load_log_data,
)


MAX_SESSION_ROWS = 400

st.set_page_config(
    page_title="5G Network Failure Detection System",
    page_icon="📡",
    layout="wide",
)


def inject_dark_theme() -> None:
    """Apply a custom dark visual style across the app."""

    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(56, 189, 248, 0.10), transparent 30%),
                    radial-gradient(circle at bottom right, rgba(168, 85, 247, 0.12), transparent 30%),
                    linear-gradient(180deg, #020617 0%, #0f172a 100%);
                color: #e2e8f0;
            }
            .block-container {
                padding-top: 1.1rem;
                padding-bottom: 2rem;
            }
            .hero-panel, .summary-panel, .metric-panel, .panel-shell {
                border-radius: 22px;
                border: 1px solid rgba(148, 163, 184, 0.16);
                box-shadow: 0 12px 36px rgba(2, 6, 23, 0.30);
            }
            .hero-panel {
                background:
                    radial-gradient(circle at top right, rgba(34, 197, 94, 0.12), transparent 28%),
                    linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.92) 100%);
                padding: 1.5rem 1.4rem;
                margin-bottom: 1rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: 0.02em;
                margin-bottom: 0.35rem;
            }
            .hero-subtitle {
                color: #cbd5e1;
                font-size: 1rem;
            }
            .summary-panel {
                background: rgba(15, 23, 42, 0.86);
                padding: 1rem 1.1rem;
                margin-bottom: 1rem;
            }
            .summary-title {
                color: #94a3b8;
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin-bottom: 0.4rem;
            }
            .summary-value {
                font-size: 1.65rem;
                font-weight: 800;
                color: #f8fafc;
            }
            .summary-delta {
                color: #cbd5e1;
                margin-top: 0.2rem;
                font-size: 0.92rem;
            }
            .metric-panel {
                padding: 0.9rem 1rem;
                background: rgba(15, 23, 42, 0.82);
                margin-bottom: 0.8rem;
            }
            .metric-label {
                color: #94a3b8;
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }
            .metric-value {
                font-size: 1.45rem;
                font-weight: 800;
                color: #f8fafc;
                margin-top: 0.35rem;
            }
            .metric-state {
                display: inline-block;
                margin-top: 0.55rem;
                padding: 0.2rem 0.55rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 700;
            }
            .indicator-green {
                background: rgba(34, 197, 94, 0.18);
                color: #86efac;
            }
            .indicator-yellow {
                background: rgba(250, 204, 21, 0.16);
                color: #fde68a;
            }
            .indicator-red {
                background: rgba(239, 68, 68, 0.16);
                color: #fca5a5;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #111827 0%, #0b1120 100%);
                border-right: 1px solid rgba(148, 163, 184, 0.15);
            }
            .alert-box, .status-box, .insight-box {
                border-radius: 18px;
                padding: 1rem 1.15rem;
                margin-bottom: 1rem;
                border: 1px solid rgba(148, 163, 184, 0.18);
                box-shadow: 0 10px 30px rgba(2, 6, 23, 0.28);
            }
            .alert-box.high { background: rgba(127, 29, 29, 0.9); color: #fecaca; }
            .alert-box.medium { background: rgba(120, 53, 15, 0.9); color: #ffedd5; }
            .alert-box.low { background: rgba(69, 26, 3, 0.82); color: #fef3c7; }
            .status-box { background: rgba(6, 78, 59, 0.82); color: #dcfce7; }
            .insight-box { background: rgba(15, 23, 42, 0.88); color: #e2e8f0; }
            .panel-shell {
                background: rgba(15, 23, 42, 0.78);
                padding: 0.8rem 0.9rem 0.4rem 0.9rem;
                margin-bottom: 1rem;
            }
            .loading-pulse {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.75rem 1rem;
                border-radius: 999px;
                background: rgba(30, 41, 59, 0.82);
                border: 1px solid rgba(56, 189, 248, 0.22);
                color: #e0f2fe;
                animation: pulseGlow 1.8s ease-in-out infinite;
            }
            @keyframes pulseGlow {
                0% { box-shadow: 0 0 0 rgba(56, 189, 248, 0.15); transform: translateY(0px); }
                50% { box-shadow: 0 0 18px rgba(56, 189, 248, 0.28); transform: translateY(-1px); }
                100% { box-shadow: 0 0 0 rgba(56, 189, 248, 0.15); transform: translateY(0px); }
            }
            .stButton > button, .stDownloadButton > button {
                width: 100%;
                border-radius: 999px;
                border: 1px solid rgba(56, 189, 248, 0.28);
                background: linear-gradient(90deg, #0f172a 0%, #1d4ed8 100%);
                color: white;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_trained_model(contamination: float = 0.08) -> FailureDetectionModel:
    """Create and train a fresh detector on synthetic normal data."""

    simulator = NetworkDataSimulator(SimulationConfig(failure_probability=0.0, random_seed=7))
    training_data = pd.DataFrame(simulator.generate_training_data(size=1500))
    model = FailureDetectionModel(contamination=contamination, random_state=7)
    model.train(training_data)
    return model


def initialize_session_state() -> None:
    """Prepare session state containers used by the UI."""

    st.session_state.setdefault("is_running", False)
    st.session_state.setdefault("data", pd.DataFrame())
    st.session_state.setdefault("simulator", NetworkDataSimulator())
    st.session_state.setdefault("model", build_trained_model())
    st.session_state.setdefault("last_update", None)
    st.session_state.setdefault("retrain_count", 0)


def render_header() -> None:
    """Show the title and current system status."""

    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-title">5G Network Failure Detection System</div>
            <div class="hero-subtitle">
                Real-time network monitoring with explainable AI, predictive failure risk, and presentation-ready operations visibility.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_controls() -> dict:
    """Render sidebar controls and return selected settings."""

    with st.sidebar:
        st.header("Controls")
        failure_probability = st.slider("Failure Scenario Rate", 0.0, 0.5, 0.18, 0.01)
        contamination = st.slider("Model Sensitivity", 0.01, 0.20, 0.08, 0.01)
        refresh_interval = st.slider("Refresh Interval (seconds)", 0.4, 2.0, 0.8, 0.2)
        history_window = st.slider("History Window", 20, 250, 80, 5)
        low_threshold = st.slider("Low Alert Score", -0.02, 0.10, 0.02, 0.01)
        medium_threshold = st.slider("Medium Alert Score", -0.12, 0.04, -0.04, 0.01)
        high_threshold = st.slider("High Alert Score", -0.25, -0.02, -0.10, 0.01)

        if high_threshold > medium_threshold:
            high_threshold = medium_threshold
        if medium_threshold > low_threshold:
            medium_threshold = low_threshold

        col1, col2 = st.columns(2)
        if col1.button("Start Simulation"):
            st.session_state.is_running = True
        if col2.button("Stop Simulation"):
            st.session_state.is_running = False

        if st.button("Retrain Model"):
            retrain_model(contamination)

        st.markdown("---")
        st.write(f"Simulation status: {'Running' if st.session_state.is_running else 'Stopped'}")
        st.write(f"Last update: {st.session_state.last_update or 'Not started'}")
        st.write(f"Retraining rounds: {st.session_state.retrain_count}")

    return {
        "failure_probability": failure_probability,
        "contamination": contamination,
        "refresh_interval": refresh_interval,
        "history_window": history_window,
        "low_threshold": low_threshold,
        "medium_threshold": medium_threshold,
        "high_threshold": high_threshold,
    }


def retrain_model(contamination: float) -> None:
    """Retrain the detector using recent stable observations."""

    normal_samples = get_recent_normal_samples(st.session_state.data, limit=300)
    if len(normal_samples) < 50:
        st.warning("Need at least 50 stable observations before retraining.")
        return

    model = FailureDetectionModel(contamination=contamination, random_state=7)
    model.retrain(normal_samples)
    st.session_state.model = model
    st.session_state.retrain_count += 1
    st.success("Model retrained using recent non-anomalous telemetry.")


def get_severity_from_thresholds(score: float, is_anomaly: bool, settings: dict) -> str:
    """Map anomaly score to a user-tuned severity."""

    if not is_anomaly:
        return "Low"
    if score <= settings["high_threshold"]:
        return "High"
    if score <= settings["medium_threshold"]:
        return "Medium"
    if score <= settings["low_threshold"]:
        return "Low"
    return "Low"


def collect_sample(settings: dict) -> None:
    """Generate one sample, score it, update memory, and persist it."""

    st.session_state.simulator.config.failure_probability = settings["failure_probability"]
    recent_frame = st.session_state.data.tail(10).copy()
    sample = st.session_state.simulator.generate_sample()
    result = st.session_state.model.predict(sample, recent_frame=recent_frame)
    severity = get_severity_from_thresholds(
        result.anomaly_score,
        bool(result.is_anomaly),
        settings,
    )

    row = {
        **sample,
        "timestamp": pd.to_datetime(sample["timestamp"]),
        "is_anomaly": bool(result.is_anomaly),
        "anomaly_score": round(result.anomaly_score, 4),
        "failure_type": result.failure_type,
        "severity": severity,
        "top_metric": result.top_metric,
        "explanation": result.explanation,
        "failure_probability": round(result.failure_probability, 4),
    }

    next_frame = pd.concat([st.session_state.data, pd.DataFrame([row])], ignore_index=True)
    st.session_state.data = next_frame.tail(MAX_SESSION_ROWS).reset_index(drop=True)
    st.session_state.last_update = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    append_to_log(row)


def render_status(latest: pd.Series) -> None:
    """Display anomaly alerts and predicted failure type."""

    if bool(latest["is_anomaly"]):
        css_class = str(latest["severity"]).lower()
        icon = {"High": "🚨", "Medium": "⚠️", "Low": "🟡"}.get(str(latest["severity"]), "⚠️")
        handover_note = ""
        if str(latest["failure_type"]) == "handover failure":
            handover_note = " Base station handover instability detected during cell transition."
        st.markdown(
            f"""
            <div class="alert-box {css_class}">
                {icon} {latest['severity'].upper()} ALERT: Anomalous 5G network behavior detected.
                Probable failure type: {latest['failure_type'].title()}.
                Upcoming failure probability: {latest['failure_probability'] * 100:.1f}%.{handover_note}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-box">
                ✅ Network stable. Current classification: {latest['failure_type'].title()}.
                Upcoming failure probability: {latest['failure_probability'] * 100:.1f}%.
            </div>
            """,
            unsafe_allow_html=True,
        )


def get_indicator_class(metric_name: str, value: float) -> str:
    """Return a color-coded indicator class for a metric."""

    if metric_name == "latency":
        if value >= 75:
            return "indicator-red"
        if value >= 35:
            return "indicator-yellow"
        return "indicator-green"
    if metric_name == "packet_loss":
        if value >= 5:
            return "indicator-red"
        if value >= 1.5:
            return "indicator-yellow"
        return "indicator-green"
    if metric_name == "throughput":
        if value <= 180:
            return "indicator-red"
        if value <= 380:
            return "indicator-yellow"
        return "indicator-green"
    if metric_name == "signal_strength":
        if value <= -95:
            return "indicator-red"
        if value <= -82:
            return "indicator-yellow"
        return "indicator-green"
    if metric_name == "failure_probability":
        if value >= 0.75:
            return "indicator-red"
        if value >= 0.4:
            return "indicator-yellow"
        return "indicator-green"
    return "indicator-green"


def render_summary_panel(frame: pd.DataFrame, latest: pd.Series) -> None:
    """Show high-level KPI panels for presentation-friendly scanning."""

    total_anomalies = int(frame["is_anomaly"].sum())
    handover_failures = int((frame["failure_type"] == "handover failure").sum())
    uptime_percentage = 100.0 * (1.0 - (total_anomalies / len(frame))) if len(frame) else 100.0
    current_status = "Failure" if bool(latest["is_anomaly"]) else "Normal"
    status_indicator = "indicator-red" if bool(latest["is_anomaly"]) else "indicator-green"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class="summary-panel">
                <div class="summary-title">Current Status</div>
                <div class="summary-value">{current_status}</div>
                <div class="summary-delta"><span class="metric-state {status_indicator}">Live</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="summary-panel">
                <div class="summary-title">Total Anomalies Detected</div>
                <div class="summary-value">{total_anomalies}</div>
                <div class="summary-delta">Across current session history</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="summary-panel">
                <div class="summary-title">Handover Failures</div>
                <div class="summary-value">{handover_failures}</div>
                <div class="summary-delta">Detected base station transition faults</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="summary-panel">
                <div class="summary-title">Uptime Percentage</div>
                <div class="summary-value">{uptime_percentage:.1f}%</div>
                <div class="summary-delta">Normal operating samples over total observations</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_metric_cards(latest: pd.Series) -> None:
    """Show the latest core network metrics."""

    col1, col2, col3, col4, col5 = st.columns(5)
    cards = [
        ("Latency", float(latest["latency"]), "ms", "latency"),
        ("Packet Loss", float(latest["packet_loss"]), "%", "packet_loss"),
        ("Throughput", float(latest["throughput"]), "Mbps", "throughput"),
        ("Signal Strength", float(latest["signal_strength"]), "dBm", "signal_strength"),
        ("Failure Risk", float(latest["failure_probability"]) * 100, "%", "failure_probability"),
    ]
    for container, (label, value, unit, key) in zip((col1, col2, col3, col4, col5), cards):
        indicator_class = get_indicator_class(key, value if key != "failure_probability" else value / 100)
        state_text = {
            "indicator-green": "Normal",
            "indicator-yellow": "Warning",
            "indicator-red": "Failure",
        }[indicator_class]
        container.markdown(
            f"""
            <div class="metric-panel">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value:.2f} {unit}</div>
                <span class="metric-state {indicator_class}">{state_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_insights(latest: pd.Series) -> None:
    """Render explainability and alert intelligence panels."""

    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Explainability</strong><br/>
            Root metric: {str(latest['top_metric']).replace('_', ' ').title()}<br/>
            {latest['explanation']}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Smart Alerting</strong><br/>
            Severity: {latest['severity']}<br/>
            Anomaly score: {latest['anomaly_score']:.4f}<br/>
            Failure class: {latest['failure_type'].title()}<br/>
            Scenario source: {latest['scenario'].title()}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_charts(frame: pd.DataFrame, history_window: int) -> None:
    """Render live charts, history, and predictive risk view."""

    visible_frame = frame.tail(history_window).copy()

    col1, col2 = st.columns((1.35, 1))
    with col1:
        with st.container():
            st.markdown('<div class="panel-shell">', unsafe_allow_html=True)
            st.plotly_chart(
                create_live_figure(visible_frame, FEATURE_COLUMNS),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        with st.container():
            st.markdown('<div class="panel-shell">', unsafe_allow_html=True)
            st.plotly_chart(
                create_anomaly_history_figure(visible_frame),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="panel-shell">', unsafe_allow_html=True)
        st.plotly_chart(
            create_probability_figure(visible_frame),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Historical Data")
    display_columns = [
        "timestamp",
        "latency",
        "packet_loss",
        "throughput",
        "signal_strength",
        "anomaly_score",
        "severity",
        "failure_type",
        "scenario",
        "top_metric",
        "failure_probability",
    ]
    st.dataframe(
        visible_frame[display_columns].sort_values("timestamp", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


def render_downloads(frame: pd.DataFrame) -> None:
    """Expose CSV downloads for current session data and logs."""

    historical_logs = load_log_data()
    col1, col2 = st.columns(2)
    col1.download_button(
        label="Download Session Report",
        data=dataframe_to_csv_bytes(frame),
        file_name="5g_session_report.csv",
        mime="text/csv",
    )
    col2.download_button(
        label="Download Historical Logs",
        data=dataframe_to_csv_bytes(historical_logs),
        file_name="5g_historical_logs.csv",
        mime="text/csv",
    )


def main() -> None:
    """Run the Streamlit dashboard."""

    inject_dark_theme()
    initialize_session_state()
    render_header()
    settings = sidebar_controls()

    if settings["contamination"] != st.session_state.model.contamination:
        st.session_state.model = build_trained_model(settings["contamination"])

    if st.session_state.is_running:
        with st.spinner("Streaming live 5G telemetry..."):
            st.markdown(
                '<div class="loading-pulse">📡 Updating network intelligence feed...</div>',
                unsafe_allow_html=True,
            )
            collect_sample(settings)

    frame = st.session_state.data.copy()
    if frame.empty:
        st.info("Press Start Simulation to begin streaming synthetic 5G network data.")
        return

    latest = frame.iloc[-1]
    render_summary_panel(frame, latest)
    status_col, insight_col = st.columns((1.15, 1))
    with status_col:
        render_status(latest)
    with insight_col:
        render_insights(latest)
    render_metric_cards(latest)
    render_charts(frame, settings["history_window"])
    render_downloads(frame)

    if st.session_state.is_running:
        time.sleep(settings["refresh_interval"])
        st.rerun()


if __name__ == "__main__":
    main()
