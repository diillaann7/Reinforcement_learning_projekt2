# scripts/plot_results.py
import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt


def ma(x, w):
    x = np.asarray(x, dtype=float)
    if w <= 1:
        return x.copy()
    if x.size < w:
        return np.full_like(x, x.mean(), dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="same")


def load_runs(log_dir):
    files = sorted(glob.glob(os.path.join(log_dir, "metrics_*_seed*.npy")))
    if not files:
        raise SystemExit(f"No metrics files found in: {log_dir}")

    runs = {}
    for path in files:
        name = os.path.basename(path)[len("metrics_"):-len(".npy")]
        method, seed = name.rsplit("_seed", 1)
        data = np.load(path, allow_pickle=True).item()
        rewards = np.asarray(data.get("rewards", []), dtype=float)
        if rewards.size == 0:
            continue
        runs.setdefault(method, []).append({"seed": int(seed), "rewards": rewards, "data": data})

    for m in runs:
        runs[m].sort(key=lambda r: r["seed"])
    return runs


def plot_learning(runs, out_dir, w, max_ep):
    plt.figure()
    for method in sorted(runs):
        rlist = runs[method]
        n = min(min(len(r["rewards"]) for r in rlist), max_ep)
        curves = np.stack([ma(r["rewards"][:n], w) for r in rlist], axis=0)
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)
        x = np.arange(n)
        plt.plot(x, mean, label=method)
        plt.fill_between(x, mean - std, mean + std, alpha=0.15)

    plt.xlabel("Episode")
    plt.ylabel(f"Reward (MA w={w})")
    plt.title("Learning Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot1_learning_curves.png"), dpi=200)
    plt.close()


def plot_bars(runs, out_dir, w, points):
    methods = sorted(runs)
    x = np.arange(len(methods))
    means = np.zeros((len(points), len(methods)))
    stds = np.zeros((len(points), len(methods)))

    for j, method in enumerate(methods):
        for i, ep in enumerate(points):
            vals = []
            for r in runs[method]:
                rewards = r["rewards"]
                if 0 <= ep < len(rewards):
                    vals.append(ma(rewards, w)[ep])
            vals = np.asarray(vals, dtype=float)
            means[i, j] = np.nan if vals.size == 0 else vals.mean()
            stds[i, j] = np.nan if vals.size == 0 else vals.std()

    plt.figure(figsize=(12, 5))
    width = 0.8 / len(points)
    for i, ep in enumerate(points):
        shift = (i - (len(points) - 1) / 2) * width
        plt.bar(x + shift, means[i], width=width, yerr=stds[i], capsize=3, label=f"ep={ep}")

    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel(f"Reward (MA w={w})")
    plt.title("Reward at selected episodes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot2_bar_rewards.png"), dpi=200)
    plt.close()


def first_ma_above(rewards, w, thr):
    m = ma(rewards, w)
    idx = np.where(m > thr)[0]
    return None if idx.size == 0 else int(idx[0])


def plot_convergence(runs, out_dir, w, thr):
    methods = sorted(runs)
    means, stds = [], []

    for method in methods:
        vals = []
        for r in runs[method]:
            ep = first_ma_above(r["rewards"], w, thr)
            vals.append(np.nan if ep is None else float(ep))
        arr = np.asarray(vals, dtype=float)
        ok = arr[np.isfinite(arr)]
        means.append(np.nan if ok.size == 0 else ok.mean())
        stds.append(np.nan if ok.size == 0 else ok.std())

    plt.figure(figsize=(12, 5))
    x = np.arange(len(methods))
    plt.bar(x, means, yerr=stds, capsize=3)
    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel(f"First ep where MA(reward) > {thr}")
    plt.title("Convergence speed")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot3_convergence.png"), dpi=200)
    plt.close()

def plot_coverage(runs, out_dir):
    methods = sorted(runs)
    means, stds = [], []
    
    for method in methods:
        vals = []
        for r in runs[method]:
            coverage_pct = r["data"].get("final_coverage_percentage", np.nan)
            vals.append(float(coverage_pct))
        arr = np.asarray(vals, dtype=float)
        means.append(np.nanmean(arr))
        stds.append(np.nanstd(arr))
    
    plt.figure(figsize=(12, 5))
    x = np.arange(len(methods))
    plt.bar(x, means, yerr=stds, capsize=3, color='green', alpha=0.7)
    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel("State Coverage (%)")
    plt.title("Final State Coverage per Method")
    plt.axhline(y=50, color='red', linestyle='--', alpha=0.3, label='50% baseline')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot4_state_coverage.png"), dpi=200)
    plt.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--threshold", type=float, default=250.0)
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))

    log_dir = args.log_dir or os.path.join(root, "logs")
    out_dir = args.out_dir or os.path.join(root, "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    runs = load_runs(log_dir)

    last_ep = args.episodes - 1
    points = [200, 500, last_ep]

    plot_learning(runs, out_dir, args.window, args.episodes)
    plot_bars(runs, out_dir, args.window, points)
    plot_convergence(runs, out_dir, args.window, args.threshold)
    plot_coverage(runs, out_dir)

    print(f"Saved plots to: {out_dir}")


main()
