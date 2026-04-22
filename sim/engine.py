from dataclasses import dataclass
import numpy as np
import networkx as nx

from .network import neighbors
from .metrics import Metrics
from .policies import SurgePricing, FixedPricing, demand_acceptance


@dataclass
class SimConfig:
    T: int = 300                 # number of ticks
    dt: float = 1.0              # minutes per tick (conceptually)
    n_drivers: int = 120

    # demand: Poisson intensity per node per tick, modulated by time-of-day factor
    base_lambda: float = 0.25

    # acceptance D(p)=alpha-beta*p mapped to probability
    alpha: float = 1.4
    beta: float = 0.015

    # trip model
    mean_trip_steps: float = 4.0  # average hops
    min_trip_steps: int = 1
    max_trip_steps: int = 12

    # congestion model
    edge_capacity: float = 15.0   # higher => less congestion
    cong_power: float = 1.4       # BPR-like exponent

    # driver rebalancing incentive strength
    rebalance_strength: float = 0.25


@dataclass
class Passenger:
    origin: tuple
    t_arrive: int


@dataclass
class Driver:
    node: tuple
    busy_until: int = 0
    dest: tuple | None = None


def time_factor(t: int, T: int) -> float:
    """
    Two peaks: rush hour and evening.
    """
    x = t / max(1, T - 1)
    # peaks around 0.25 and 0.7
    return float(0.6 + 1.2 * np.exp(-((x - 0.25) / 0.09) ** 2) + 0.8 * np.exp(-((x - 0.7) / 0.11) ** 2))


def sample_trip_length(rng: np.random.Generator, cfg: SimConfig) -> int:
    k = int(rng.poisson(cfg.mean_trip_steps))
    return int(np.clip(k, cfg.min_trip_steps, cfg.max_trip_steps))


def choose_destination(rng: np.random.Generator, G: nx.DiGraph, origin: tuple, steps: int) -> tuple:
    node = origin
    for _ in range(steps):
        nbrs = neighbors(G, node)
        if not nbrs:
            break
        node = nbrs[int(rng.integers(0, len(nbrs)))]
    return node


def congestion_level(edge_load: float, t0: float, cfg: SimConfig) -> float:
    """
    Normalize congestion factor (>=1). Similar to BPR: t = t0 * (1 + (v/c)^p).
    Return factor only.
    """
    v_over_c = edge_load / max(1e-9, cfg.edge_capacity)
    return float(1.0 + (v_over_c ** cfg.cong_power))


def run_simulation(G: nx.DiGraph, cfg: SimConfig, pricing_policy, seed: int = 0):
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes)

    # per-node queues of waiting passengers
    queues: dict[tuple, list[Passenger]] = {n: [] for n in nodes}

    # initialize drivers uniformly
    drivers: list[Driver] = []
    for _ in range(cfg.n_drivers):
        drivers.append(Driver(node=nodes[int(rng.integers(0, len(nodes)))], busy_until=0))

    metrics = Metrics()
    # for visualization
    price_snapshots = []
    wait_snapshots = []
    driver_snapshots = []

    # approximate edge load each tick: count drivers that are busy (uniformly distribute over edges)
    for t in range(cfg.T):
        # 1) demand generation
        tf = time_factor(t, cfg.T)
        for n in nodes:
            lam = cfg.base_lambda * tf
            k = int(rng.poisson(lam))
            metrics.generated_passengers += k
            for _ in range(k):
                queues[n].append(Passenger(origin=n, t_arrive=t))

        # 2) compute idle drivers per node
        idle_by_node = {n: 0 for n in nodes}
        busy_count = 0
        for d in drivers:
            if d.busy_until <= t:
                idle_by_node[d.node] += 1
            else:
                busy_count += 1

        # 3) congestion proxy
        # edge_load ~ busy drivers spread; use scalar congestion per node for pricing (simple)
        # congestion factor increases with busy fraction
        busy_frac = busy_count / max(1, len(drivers))
        cong = 1.0 + (busy_frac * 2.0)  # simple monotone proxy in [1,3]

        # 4) pricing per node
        prices = {}
        for n in nodes:
            waiting = len(queues[n])
            idle = idle_by_node[n]
            if isinstance(pricing_policy, FixedPricing):
                p = pricing_policy.p0
            elif isinstance(pricing_policy, SurgePricing):
                p = pricing_policy.price(waiting=waiting, idle_drivers=idle, congestion=cong)
            else:
                p = float(pricing_policy(waiting, idle, cong))
            prices[n] = p

        # 5) matching: for each node, match min(waiting, idle) with acceptance
        for n in nodes:
            idle = idle_by_node[n]
            if idle <= 0:
                continue
            if not queues[n]:
                continue

            # list idle drivers at node
            idle_drivers = [d for d in drivers if d.node == n and d.busy_until <= t]
            to_match = min(len(queues[n]), len(idle_drivers))
            if to_match <= 0:
                continue

            p = prices[n]
            acc_prob = demand_acceptance(cfg.alpha, cfg.beta, p)

            # serve passengers in FIFO
            served = 0
            for i in range(to_match):
                if rng.random() > acc_prob:
                    # passenger balks (leaves system)
                    queues[n].pop(0)
                    continue

                passenger = queues[n].pop(0)
                driver = idle_drivers[i]

                steps = sample_trip_length(rng, cfg)
                dest = choose_destination(rng, G, n, steps)

                # travel time: t0 per hop, with congestion factor
                trip_time = int(np.ceil(steps * 3.0 * cong))  # 3 minutes per hop baseline

                driver.dest = dest
                driver.busy_until = t + max(1, trip_time)

                # after trip completion, driver relocates to dest
                driver.node = dest

                # metrics
                wait_time = (t - passenger.t_arrive) * cfg.dt
                metrics.total_wait_time += wait_time
                metrics.revenue += p
                metrics.trips += 1
                metrics.served_passengers += 1
                served += 1

        # 6) driver rebalancing (idle drivers can move to neighboring higher-price nodes)
        # This is the "incentive" channel: higher neighboring price increases move probability.
        for d in drivers:
            if d.busy_until > t:
                continue
            nbrs = neighbors(G, d.node)
            if not nbrs:
                continue
            cur_p = prices[d.node]
            best = max(nbrs, key=lambda x: prices[x])
            gain = prices[best] - cur_p
            if gain <= 0:
                continue
            move_prob = 1.0 - np.exp(-cfg.rebalance_strength * gain / max(1e-6, cur_p))
            if rng.random() < move_prob:
                d.node = best

        # 7) time accounting
        metrics.driver_total_time += len(drivers) * cfg.dt
        metrics.driver_busy_time += busy_count * cfg.dt
        metrics.waiting_hist.append(sum(len(queues[n]) for n in nodes))

        # 8) snapshots
        if t % max(1, cfg.T // 10) == 0 or t == cfg.T - 1:
            price_snapshots.append((t, dict(prices)))
            wait_snapshots.append((t, {n: len(queues[n]) for n in nodes}))
            driver_snapshots.append((t, dict(idle_by_node)))

    return metrics, {"prices": price_snapshots, "waits": wait_snapshots, "idle": driver_snapshots}