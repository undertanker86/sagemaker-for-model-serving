"""Compare two load test runs of the same scenario: before and after auto scaling.

    python 04-monitoring/compare_scaling.py                                   # runs "before" and "after"
    python 04-monitoring/compare_scaling.py --runs before after after_fast

Prints P95 / throughput / errors / instances per minute side by side, a summary of the burst stage,
the instance cost of each run, and saves results/compare_scaling.png.
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from run_load_test import RESULTS, instances_at, load, stage_bounds, stats  # noqa: E402

PRICE_PER_HOUR = 0.23  # ml.m5.xlarge real-time, us-east-1, approximate


def instance_hours(inst, duration):
    """Integrate the sampled instance count over the run."""
    total, points = 0.0, inst + [(duration, inst[-1][1])]
    for (t0, n), (t1, _) in zip(points, points[1:]):
        total += n * max(0.0, min(t1, duration) - t0)
    return total / 3600


def per_minute(reqs, inst, n_minutes):
    rows = []
    for m in range(n_minutes):
        s = stats([r for r in reqs if m * 60 <= r["t"] < (m + 1) * 60], 60)
        rows.append((m, s["rps"], s["p95"], s["err_rate"], instances_at(inst, (m + 1) * 60)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["before", "after"])
    args = parser.parse_args()

    runs = {label: load(label) for label in args.runs}
    bounds = stage_bounds(runs[args.runs[0]][2]["stages"])
    n_min = int(bounds[-1][2] // 60)
    tables = {label: per_minute(reqs, inst, n_min) for label, (reqs, inst, _) in runs.items()}

    print("Per minute: " + " | ".join(args.runs) + "   (req/s, client P95 ms, error %, instances)")
    print(f"{'min':>3} {'users':>5}" + f" | {'req/s':>5} {'p95':>6} {'err%':>5} {'inst':>4}" * len(args.runs))
    for m in range(n_min):
        users = next(u for u, s, e in bounds if s <= m * 60 < e)
        print(f"{m:>3} {users:>5}" + "".join(
            f" | {r[1]:>5.1f} {r[2]:>6.0f} {r[3]:>5.1f} {r[4]:>4}" for r in (tables[lb][m] for lb in args.runs)))

    # Summary of the busiest stage, split in its first part (scaling in progress) and the rest.
    users, start, end = max(bounds, key=lambda x: x[0])
    split = start + 600
    print(f"\nBusiest stage: {users} users, minute {start // 60} to {end // 60}")
    print(f"{'run':<8} {'window':<14} {'req/s':>6} {'p50':>6} {'p95':>6} {'err %':>6}")
    for label, (reqs, inst, meta) in runs.items():
        for name, a, b in [("first 10 min", start, split), ("after 10 min", split, end)]:
            s = stats([r for r in reqs if a <= r["t"] < b], b - a)
            print(f"{label:<8} {name:<14} {s['rps']:>6.1f} {s['p50']:>6.0f} {s['p95']:>6.0f} {s['err_rate']:>6.1f}")

    print(f"\nCost of the run (instances x time x {PRICE_PER_HOUR} USD/h)")
    for label, (reqs, inst, meta) in runs.items():
        hours = instance_hours(inst, meta["end"] - meta["start"])
        print(f"{label:<8} {hours:5.2f} instance-hours  = {hours * PRICE_PER_HOUR:5.2f} USD, "
              f"max instances {max(n for _, n in inst)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for label, rows in tables.items():
        x = [r[0] for r in rows]
        ax1.plot(x, [r[2] for r in rows], marker=".", label=label)
        ax2.plot(x, [r[1] for r in rows], marker=".", label=label)
        ax3.step(x, [r[4] for r in rows], where="post", label=label)
    ax1.set_ylabel("client P95 (ms)")
    ax2.set_ylabel("successful req/s")
    ax3.set_ylabel("instances")
    ax3.set_xlabel("minute")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        for _, s, e in bounds[1:]:
            ax.axvline(s / 60, color="grey", lw=0.6, ls="--")
    fig.suptitle("Same load: " + ", ".join(args.runs))
    fig.tight_layout()
    png = RESULTS / ("compare_scaling.png" if len(args.runs) == 2 else "compare_scaling_" + "_".join(args.runs) + ".png")
    fig.savefig(png, dpi=110)
    print(f"\nplot: {png}")


if __name__ == "__main__":
    main()
