"""Utilities for simulating 5G network telemetry."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional


FAILURE_TYPES = ("normal", "congestion", "signal loss", "hardware fault", "handover failure")


@dataclass
class SimulationConfig:
    """Parameters used to generate synthetic network samples."""

    failure_probability: float = 0.18
    random_seed: Optional[int] = 42


class NetworkDataSimulator:
    """Generate realistic-looking 5G network metrics with failure scenarios."""

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        self.config = config or SimulationConfig()
        self.rng = random.Random(self.config.random_seed)
        self.active_failure_type: Optional[str] = None
        self.remaining_failure_steps = 0

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def _normal_sample(self) -> Dict[str, float]:
        latency = self._clip(self.rng.gauss(18, 4), 8, 35)
        packet_loss = self._clip(self.rng.gauss(0.4, 0.25), 0.0, 2.0)
        throughput = self._clip(self.rng.gauss(620, 65), 420, 780)
        signal_strength = self._clip(self.rng.gauss(-72, 5), -90, -55)

        return {
            "latency": round(latency, 2),
            "packet_loss": round(packet_loss, 2),
            "throughput": round(throughput, 2),
            "signal_strength": round(signal_strength, 2),
            "scenario": "normal",
        }

    def _failure_sample(self, failure_type: str) -> Dict[str, float]:
        if failure_type == "congestion":
            latency = self._clip(self.rng.gauss(82, 12), 45, 160)
            packet_loss = self._clip(self.rng.gauss(4.5, 1.4), 1.5, 10.0)
            throughput = self._clip(self.rng.gauss(210, 45), 80, 340)
            signal_strength = self._clip(self.rng.gauss(-74, 4), -90, -58)
        elif failure_type == "signal loss":
            latency = self._clip(self.rng.gauss(48, 10), 20, 90)
            packet_loss = self._clip(self.rng.gauss(7.2, 1.5), 3.0, 15.0)
            throughput = self._clip(self.rng.gauss(175, 40), 50, 320)
            signal_strength = self._clip(self.rng.gauss(-108, 6), -125, -90)
        elif failure_type == "hardware fault":
            latency = self._clip(self.rng.gauss(132, 18), 70, 220)
            packet_loss = self._clip(self.rng.gauss(10.5, 2.8), 4.0, 25.0)
            throughput = self._clip(self.rng.gauss(95, 25), 10, 180)
            signal_strength = self._clip(self.rng.gauss(-88, 8), -110, -60)
        elif failure_type == "handover failure":
            latency = self._clip(self.rng.gauss(64, 12), 28, 120)
            packet_loss = self._clip(self.rng.gauss(3.8, 1.2), 1.0, 9.5)
            throughput = self._clip(self.rng.gauss(255, 55), 90, 420)
            signal_strength = self._clip(self.rng.gauss(-87, 5), -100, -74)
        else:
            raise ValueError(f"Unsupported failure type: {failure_type}")

        return {
            "latency": round(latency, 2),
            "packet_loss": round(packet_loss, 2),
            "throughput": round(throughput, 2),
            "signal_strength": round(signal_strength, 2),
            "scenario": failure_type,
        }

    def generate_sample(self) -> Dict[str, float]:
        """Return a single telemetry sample with timestamp and scenario label."""

        if self.remaining_failure_steps > 0 and self.active_failure_type is not None:
            failure_type = self.active_failure_type
            self.remaining_failure_steps -= 1
            sample = self._failure_sample(failure_type)
        else:
            self.active_failure_type = None
            self.remaining_failure_steps = 0
            if self.rng.random() < self.config.failure_probability:
                failure_type = self.rng.choice(FAILURE_TYPES[1:])
                self.active_failure_type = failure_type
                self.remaining_failure_steps = self.rng.randint(1, 3)
                sample = self._failure_sample(failure_type)
            else:
                sample = self._normal_sample()

        sample["timestamp"] = datetime.now()
        return sample

    def generate_training_data(self, size: int = 1000) -> list[Dict[str, float]]:
        """Generate only normal samples for anomaly model training."""

        return [
            {
                **self._normal_sample(),
                "timestamp": datetime.now(),
            }
            for _ in range(size)
        ]
