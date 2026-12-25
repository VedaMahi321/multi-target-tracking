"""GNN vs JPDA on two close targets in clutter (known number of targets,
initialised at the truth). Prints the table in the README and saves
docs/gospa.png. Run from the repo root: python examples/compare_trackers.py"""
import numpy as np
from mtt import cv_model, run_known_targets


def scenario(dy, dv, seed, steps=40):
    rng = np.random.default_rng(seed)
    F, Q, _ = cv_model(1.0, 0.05)
    x = [np.array([-40, 2, -dy, dv]), np.array([-40, 2, dy, -dv])]
    out = []
    for _ in range(steps):
        out.append(np.array(x))
        x = [F @ xi + rng.multivariate_normal(np.zeros(4), Q) for xi in x]
    return out


def main(runs=40):
    rows, curves = [], {}
    for dy, dv, lam, Pd in [(5, 0.25, 2e-3, 0.9), (5, 0.25, 5e-3, 0.8), (3, 0.15, 5e-3, 0.8)]:
        for meth in ("gnn", "jpda"):
            G, lost = [], []
            for s in range(runs):
                g, _ = run_known_targets(scenario(dy, dv, s), meth, seed=100 + s, lam=lam, Pd=Pd)
                G.append(g)
                lost.append(g[-1] > 5)
            G = np.array(G)
            rows.append((dy, lam, Pd, meth, G.mean(), np.mean(lost)))
            if (dy, lam) == (5, 5e-3):
                curves[meth] = G.mean(axis=0)
    print("half gap  clutter/m^2  Pd   tracker  mean GOSPA [m]  runs ending off track")
    for dy, lam, Pd, meth, g, l in rows:
        print(f"{dy:6.0f} m  {lam:10.0e}  {Pd:.1f}  {meth:7s}  {g:13.2f}  {l:8.2f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 3.2))
        for meth, c in curves.items():
            plt.plot(c, label=meth.upper())
        plt.axvline(20, color="0.6", ls=":", lw=1)
        plt.xlabel("scan")
        plt.ylabel("mean GOSPA [m] (c = 10, p = 2)")
        plt.title("Two targets crossing near scan 20, clutter 5e-3 per m^2, Pd 0.8")
        plt.legend()
        plt.tight_layout()
        plt.savefig("docs/gospa.png", dpi=130)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
