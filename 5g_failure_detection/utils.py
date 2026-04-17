"""Shared utility helpers for logging, formatting, and chart creation."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.graph_objects as go


LOG_FILE = Path("network_failure_logs.csv")


def ensure_log_file() -> None:
    """Create the CSV log file with headers if it does not exist."""

    if not LOG_FILE.exists():
        pd.DataFrame(
            columns=[
                "timestamp",
                "latency",
                "packet_loss",
                "throughput",
                "signal_strength",
                "scenario",
                "is_anomaly",
                "anomaly_score",
                "failure_type",
                "severity",
                "top_metric",
                "explanation",
                "failure_probability",
            ]
        ).to_csv(LOG_FILE, index=False)


def append_to_log(row: dict) -> None:
    """Append a row to the CSV log."""

    ensure_log_file()
    pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", header=False, index=False)


def dataframe_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Convert a DataFrame to CSV bytes for download buttons."""

    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def load_log_data() -> pd.DataFrame:
    """Return the historical log data if present."""

    ensure_log_file()
    frame = pd.read_csv(LOG_FILE)
    if not frame.empty and "timestamp" in frame:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def create_live_figure(frame: pd.DataFrame, feature_columns: Iterable[str]) -> go.Figure:
    """Create a dark themed multi-series plot for live telemetry."""

    figure = go.Figure()
    color_map = {
        "latency": "#f97316",
        "packet_loss": "#ef4444",
        "throughput": "#22c55e",
        "signal_strength": "#38bdf8",
    }
    for column in feature_columns:
        figure.add_trace(
            go.Scatter(
                x=frame["timestamp"],
                y=frame[column],
                mode="lines",
                name=column.replace("_", " ").title(),
                line=dict(color=color_map.get(column, "#e2e8f0"), width=2),
            )
        )

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", y=1.08, x=0),
        title="Live 5G Network Metrics",
        xaxis_title="Time",
        yaxis_title="Value",
        height=420,
        transition=dict(duration=450, easing="cubic-in-out"),
        hovermode="x unified",
    )
    return figure


def create_anomaly_history_figure(frame: pd.DataFrame) -> go.Figure:
    """Plot anomaly score history with highlighted anomaly markers."""

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["anomaly_score"],
            mode="lines",
            name="Anomaly Score",
            line=dict(color="#38bdf8", width=2),
        )
    )

    anomalies = frame[frame["is_anomaly"] == True]
    if not anomalies.empty:
        figure.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies["anomaly_score"],
                mode="markers",
                name="Detected Anomalies",
                marker=dict(
                    color=anomalies["severity"].map(
                        {"Low": "#facc15", "Medium": "#fb923c", "High": "#ef4444"}
                    ).fillna("#ef4444"),
                    size=10,
                    symbol="diamond",
                ),
            )
        )

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        margin=dict(l=20, r=20, t=40, b=20),
        title="Historical Anomaly Scores",
        xaxis_title="Time",
        yaxis_title="Score",
        height=420,
        transition=dict(duration=450, easing="cubic-in-out"),
        hovermode="x unified",
    )
    return figure


def create_probability_figure(frame: pd.DataFrame) -> go.Figure:
    """Plot upcoming failure probability over time."""

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["failure_probability"] * 100,
            mode="lines",
            name="Failure Probability",
            line=dict(color="#a78bfa", width=3),
            fill="tozeroy",
            fillcolor="rgba(167, 139, 250, 0.18)",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        margin=dict(l=20, r=20, t=40, b=20),
        title="Upcoming Failure Probability",
        xaxis_title="Time",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=340,
        transition=dict(duration=450, easing="cubic-in-out"),
        hovermode="x unified",
    )
    return figure


def get_recent_normal_samples(frame: pd.DataFrame, limit: int = 300) -> pd.DataFrame:
    """Return recent non-anomalous rows for incremental retraining."""

    if frame.empty:
        return frame
    filtered = frame[frame["is_anomaly"] == False].tail(limit).copy()
    return filtered
