from dataclasses import dataclass
import math


@dataclass
class FixedPricing:
    p0: float = 20.0  # baseline fare multiplier (simplified)


@dataclass
class SurgePricing:
    p0: float = 20.0
    kappa: float = 0.8           # demand/supply sensitivity
    gamma_cong: float = 0.6      # congestion sensitivity
    pmin: float = 10.0
    pmax: float = 80.0

    def price(self, waiting: int, idle_drivers: int, congestion: float) -> float:
        # demand-supply imbalance term (avoid division by 0)
        ratio = waiting / max(1, idle_drivers)
        # smooth surge multiplier
        mult = 1.0 + self.kappa * math.tanh(ratio - 1.0) + self.gamma_cong * math.tanh(congestion - 1.0)
        p = self.p0 * mult
        return float(max(self.pmin, min(self.pmax, p)))


def demand_acceptance(alpha: float, beta: float, price: float) -> float:
    """
    Linear demand function D(p)=alpha-beta*p; interpreted as acceptance probability clipping to [0,1].
    """
    val = alpha - beta * price
    return float(max(0.0, min(1.0, val)))