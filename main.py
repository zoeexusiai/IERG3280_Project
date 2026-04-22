import pandas as pd

from sim.network import make_grid_digraph
from sim.engine import run_simulation, SimConfig
from sim.policies import FixedPricing, SurgePricing
from sim.plotting import plot_snapshots
import matplotlib.pyplot as plt


def main():
    n, m = 8, 8
    G = make_grid_digraph(n, m, seed=1)

    cfg = SimConfig(
        T=360,
        n_drivers=140,
        base_lambda=0.22,
        alpha=1.35,
        beta=0.015,
        rebalance_strength=0.30,
    )

    fixed = FixedPricing(p0=20.0)
    surge = SurgePricing(p0=20.0, kappa=0.9, gamma_cong=0.5, pmin=10.0, pmax=80.0)

    m1, s1 = run_simulation(G, cfg, fixed, seed=42)
    m2, s2 = run_simulation(G, cfg, surge, seed=42)

    r1 = m1.finalize()
    r2 = m2.finalize()

    df = pd.DataFrame([{"policy": "fixed", **r1}, {"policy": "surge", **r2}])
    print(df.to_string(index=False))

    out_dir = "result"

    import os
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    plot_snapshots(n, m, s1["waits"], "Fixed: waiting", cmap="magma", out_dir=out_dir, file_prefix="fixed_wait", save=True)
    plot_snapshots(n, m, s2["waits"], "Surge: waiting", cmap="magma", out_dir=out_dir, file_prefix="surge_wait", save=True)
    plot_snapshots(n, m, s2["prices"], "Surge: price", cmap="viridis", out_dir=out_dir, file_prefix="surge_price", save=True)

    # 不再弹窗
    # plt.show()


if __name__ == "__main__":
    main()