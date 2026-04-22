from dataclasses import dataclass, field
import numpy as np


@dataclass
class Metrics:
    revenue: float = 0.0
    trips: int = 0
    served_passengers: int = 0
    generated_passengers: int = 0
    total_wait_time: float = 0.0  # in minutes (or ticks)
    driver_busy_time: float = 0.0
    driver_total_time: float = 0.0
    waiting_hist: list = field(default_factory=list)

    def finalize(self):
        avg_wait = self.total_wait_time / max(1, self.served_passengers)
        util = self.driver_busy_time / max(1e-9, self.driver_total_time)
        return {
            "revenue": self.revenue,
            "trips": self.trips,
            "served": self.served_passengers,
            "generated": self.generated_passengers,
            "avg_wait": avg_wait,
            "driver_util": util,
            "service_rate": self.served_passengers / max(1, self.generated_passengers),
            "avg_waiting_queue": float(np.mean(self.waiting_hist)) if self.waiting_hist else 0.0,
        }