import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import argparse

def load_runs(log_dir):
    files = sorted(glob.glob(os.path.join(log_dir, "metrics_*_seed*.npy")))
    if not files:
        raise SystemExit(f"No metrics files found in: {log_dir}")

    runs = {}
    for path in files:
        name = os.path.basename(path)[len("metrics_"):-len(".npy")]
        method, seed = name.rsplit("_seed", 1)
        data = np.load(path, allow_pickle=True).item()
        rewards = np.array(data.get("rewards", []))
        if rewards.size == 0:
            continue
        runs.setdefault(method, []).append(rewards)
    return runs

def plot_boxplots(runs, out_dir, last_n=50):
    os.makedirs(out_dir, exist_ok=True)

    box_data = []
    labels = []

    for method in sorted(runs):
        # Mittelwert der letzten N Episoden pro Seed
        seed_means = []
        for r in runs[method]:
            tail = r[-last_n:] if len(r) >= last_n else r
            seed_means.append(np.mean(tail))
        box_data.append(seed_means)
        labels.append(method)

    n_methods = len(labels)
    plt.figure(figsize=(max(12, n_methods * 1.2), 6))

    bplot = plt.boxplot(box_data, labels=labels, patch_artist=True)
    
    colors = plt.cm.tab20.colors
    for patch, color in zip(bplot['boxes'], colors * (len(box_data) // len(colors) + 1)):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    plt.ylabel(f"Average Reward (last {last_n} episodes per seed)")
    plt.title(f"Boxplot of Rewards per Method (last {last_n} episodes, all seeds)")
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    save_path = os.path.join(out_dir, f"boxplot_rewards_last{last_n}_per_seed.png")
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Boxplot saved to: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default=None, help="Directory with metrics files")
    parser.add_argument("--out_dir", default=None, help="Directory to save the boxplot")
    parser.add_argument("--last_n", type=int, default=50, help="Number of last episodes to average per seed")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))

    log_dir = args.log_dir or os.path.join(root, "logs")
    out_dir = args.out_dir or os.path.join(root, "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    runs = load_runs(log_dir)
    plot_boxplots(runs, out_dir, args.last_n)

if __name__ == "__main__":
    main()
