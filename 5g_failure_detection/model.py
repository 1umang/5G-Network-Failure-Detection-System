"""Model helpers for anomaly detection, explainability, and forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = ["latency", "packet_loss", "throughput", "signal_strength"]
BASELINE_MEAN = pd.Series(
    {"latency": 18.0, "packet_loss": 0.4, "throughput": 620.0, "signal_strength": -72.0}
)
BASELINE_STD = pd.Series(
    {"latency": 4.0, "packet_loss": 0.25, "throughput": 65.0, "signal_strength": 5.0}
)
METRIC_DIRECTIONS = {
    "latency": "high",
    "packet_loss": "high",
    "throughput": "low",
    "signal_strength": "low",
}


@dataclass
class DetectionResult:
    """Structured result returned by the anomaly detector."""

    is_anomaly: bool
    anomaly_score: float
    failure_type: str
    severity: str
    top_metric: str
    explanation: str
    failure_probability: float


class FailureDetectionModel:
    """Isolation Forest based detector for abnormal network behavior."""

    def __init__(self, contamination: float = 0.08, random_state: int = 42) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.model = self._build_model()
        self.training_stats_mean = BASELINE_MEAN.copy()
        self.training_stats_std = BASELINE_STD.copy()
        self.is_trained = False

    def _build_model(self) -> IsolationForest:
        return IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=250,
        )

    def train(self, training_frame: pd.DataFrame) -> None:
        """Fit the detector on normal network behavior."""

        feature_frame = training_frame[FEATURE_COLUMNS].copy()
        self.model = self._build_model()
        self.model.fit(feature_frame)
        self.training_stats_mean = feature_frame.mean()
        self.training_stats_std = feature_frame.std().replace(0, 1e-6)
        self.is_trained = True

    def retrain(self, training_frame: pd.DataFrame) -> None:
        """Retrain the detector using new user-observed normal samples."""

        self.train(training_frame)

    def _classify_failure(
        self,
        row: Dict[str, float],
        recent_frame: pd.DataFrame | None = None,
    ) -> str:
        """Map anomalous metrics to an interpretable failure type."""

        latency = row["latency"]
        packet_loss = row["packet_loss"]
        throughput = row["throughput"]
        signal_strength = row["signal_strength"]
        recent_frame = recent_frame if recent_frame is not None else pd.DataFrame()

        if not recent_frame.empty:
            trailing = recent_frame.tail(3)
            signal_drop = float(trailing["signal_strength"].mean() - signal_strength)
            latency_jump = float(latency - trailing["latency"].mean())
            throughput_drop = float(trailing["throughput"].mean() - throughput)

            if (
                signal_drop >= 7.5
                and latency_jump >= 18
                and packet_loss >= 2.0
                and throughput_drop >= 80
            ):
                return "handover failure"

        if signal_strength <= -95:
            return "signal loss"
        if (
            signal_strength <= -80
            and signal_strength > -95
            and latency >= 40
            and packet_loss >= 2.0
            and throughput <= 360
        ):
            return "handover failure"
        if latency >= 55 and packet_loss >= 2.5 and throughput <= 320:
            return "congestion"
        if packet_loss >= 6 or throughput <= 140 or latency >= 110:
            return "hardware fault"
        return "unknown anomaly"

    def _severity_from_score(self, score: float, is_anomaly: bool) -> str:
        """Translate anomaly score into a severity label."""

        if not is_anomaly:
            return "Low"
        if score <= -0.12:
            return "High"
        if score <= -0.05:
            return "Medium"
        return "Low"

    def _explain_anomaly(self, row: Dict[str, float], failure_type: str) -> tuple[str, str]:
        """Identify the most abnormal metric and describe the reason."""

        row_series = pd.Series(row)[FEATURE_COLUMNS].astype(float)
        z_scores = ((row_series - self.training_stats_mean) / self.training_stats_std).abs()
        top_metric = str(z_scores.idxmax())
        metric_value = row_series[top_metric]
        direction = METRIC_DIRECTIONS[top_metric]

        if direction == "high":
            reason = f"{top_metric.replace('_', ' ')} is elevated at {metric_value:.2f}"
        else:
            reason = f"{top_metric.replace('_', ' ')} is degraded at {metric_value:.2f}"

        explanation = (
            f"Primary driver: {reason}. Deviation from learned normal baseline is strongest for "
            f"{top_metric.replace('_', ' ')}."
        )
        if failure_type == "handover failure":
            explanation += (
                " Pattern suggests a disrupted base station handover, where radio conditions weaken "
                "during cell transition and traffic recovery stalls."
            )
        return top_metric, explanation

    def predict_failure_probability(self, recent_frame: pd.DataFrame, window_size: int = 10) -> float:
        """Estimate near-future failure probability from the latest time-series window."""

        if recent_frame.empty:
            return 0.0

        window = recent_frame.tail(window_size).copy()
        means = window[FEATURE_COLUMNS].mean()
        stds = window[FEATURE_COLUMNS].std().fillna(0)
        anomaly_rate = float(window["is_anomaly"].mean()) if "is_anomaly" in window else 0.0

        pressure = (
            max(0.0, (means["latency"] - self.training_stats_mean["latency"]) / 45.0)
            + max(0.0, (means["packet_loss"] - self.training_stats_mean["packet_loss"]) / 4.0)
            + max(0.0, (self.training_stats_mean["throughput"] - means["throughput"]) / 260.0)
            + max(0.0, (self.training_stats_mean["signal_strength"] - means["signal_strength"]) / 20.0)
            + max(0.0, stds["latency"] / 25.0)
            + max(0.0, stds["throughput"] / 180.0)
            + max(0.0, stds["signal_strength"] / 8.0)
            + anomaly_rate * 1.8
        )

        probability = 1.0 / (1.0 + np.exp(-(pressure - 1.2)))
        return float(np.clip(probability, 0.0, 1.0))

    def predict(self, row: Dict[str, float], recent_frame: pd.DataFrame | None = None) -> DetectionResult:
        """Predict anomaly status, probable failure class, severity, and explanation."""

        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")

        row_frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        prediction = self.model.predict(row_frame)[0]
        score = float(self.model.decision_function(row_frame)[0])
        is_anomaly = prediction == -1
        failure_type = self._classify_failure(row, recent_frame=recent_frame) if is_anomaly else "normal"
        severity = self._severity_from_score(score, is_anomaly)
        top_metric, explanation = self._explain_anomaly(row, failure_type)
        failure_probability = self.predict_failure_probability(
            recent_frame if recent_frame is not None else pd.DataFrame([row]),
            window_size=10,
        )

        return DetectionResult(
            is_anomaly=is_anomaly,
            anomaly_score=score,
            failure_type=failure_type,
            severity=severity,
            top_metric=top_metric,
            explanation=explanation,
            failure_probability=failure_probability,
        )
