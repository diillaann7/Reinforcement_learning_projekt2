# scripts/final_comparison_table_plot_subplots.py
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_metrics(log_dir):
    files = sorted(glob.glob(os.path.join(log_dir, "metrics_*_seed*.npy")))
    if not files:
        raise SystemExit(f"No metrics files found in: {log_dir}")

    runs = {}
    for path in files:
        name = os.path.basename(path)[len("metrics_"):-len(".npy")]
        method, seed = name.rsplit("_seed", 1)
        data = np.load(path, allow_pickle=True).item()
        runs.setdefault(method, []).append({"seed": int(seed), "data": data})
    return runs

def build_comparison_table(runs, show_state_coverage=True):
    rows = []
    for method in sorted(runs):
        seeds = runs[method]
        final_avg_rewards = []
        max_rewards = []
        state_covs = []
        grid_covs = []
        negative_rewards = []

        for s in seeds:
            data = s["data"]
            rewards = np.array(data.get("rewards", []), dtype=float)
            final_avg_rewards.append(rewards.mean())
            max_rewards.append(rewards.max())
            state_covs.append(data.get("final_coverage_percentage", np.nan))
            grid_covs.append(data.get("final_grid_coverage_percentage", np.nan))
            negative_rewards.append(data.get("negative_rewards_count", np.nan))

        row = {
            "Method": method,
            "Avg Reward": np.mean(final_avg_rewards),
            "Max Reward": np.mean(max_rewards),
            "Grid Coverage (%)": np.mean(grid_covs),
            "Negative Rewards": np.mean(negative_rewards)
        }
        if show_state_coverage:
            row["State Coverage (%)"] = np.mean(state_covs)

        rows.append(row)
    df = pd.DataFrame(rows)
    return df

def plot_comparison_subplots(df, out_path, show_state_coverage=True):
    """
    Zeichnet jede Metrik in einem eigenen Subplot
    """
    metrics = ['Avg Reward', 'Max Reward', 'Grid Coverage (%)', 'Negative Rewards']
    if show_state_coverage and "State Coverage (%)" in df.columns:
        metrics.insert(2, "State Coverage (%)")  # nach Max Reward

    methods = df['Method']
    x = np.arange(len(methods))

    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 3*len(metrics)), constrained_layout=True)

    if len(metrics) == 1:
        axes = [axes]  # Sicherstellen, dass axes iterierbar ist

    width = 0.6
    for ax, metric in zip(axes, metrics):
        ax.bar(x, df[metric], width, color='skyblue')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha='right')
        ax.set_ylabel(metric)
        ax.set_title(metric)
        
        if metric =="Negative Rewards":
            ax.set_ylim(100000,170000)
       
    
    # Gesamttitel
    fig.suptitle("Final Comparison of RL Methods", fontsize=16)
    plt.savefig(out_path, dpi=200)
    print(f"Comparison plot saved to: {out_path}")
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--out_dir", default="evaluation")
    parser.add_argument("--show_state_coverage", type=int, default=1)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    runs = load_metrics(args.log_dir)
    df = build_comparison_table(runs, show_state_coverage=bool(args.show_state_coverage))

    # CSV speichern
    table_path = os.path.join(args.out_dir, "final_comparison_table.csv")
    df.to_csv(table_path, index=False)
    print(f"Final comparison table saved to: {table_path}")
    print("\n" + df.to_string(index=False))

    # PNG Plot speichern
    plot_path = os.path.join(args.out_dir, "final_comparison_table.png")
    plot_comparison_subplots(df, plot_path, show_state_coverage=bool(args.show_state_coverage))

if __name__ == "__main__":
    main()
