import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Moving Average
def ma(x, w):
    x = np.asarray(x, dtype=float)
    if w <= 1:
        return x.copy()
    if x.size < w:
        return np.full_like(x, x.mean(), dtype=float)
    
    result = np.convolve(x, np.ones(w) / w, mode='valid')
    
    # Padding
    pad_left = w // 2
    pad_right = w - pad_left - 1
    
    padded = np.concatenate([
        np.full(pad_left, result[0]),
        result,
        np.full(pad_right, result[-1])
    ])
    
    return padded

# Metrik-Dateien laden (nach ausgewählten Seeds)
def load_runs(log_dir, seed_min=0, seed_max=9):
    files = sorted(glob.glob(os.path.join(log_dir, "metrics_*_seed*.npy")))
    if not files:
        raise SystemExit(f"No metrics files found in: {log_dir}")

    runs = {}
    for path in files:
        name = os.path.basename(path)[len("metrics_"):-len(".npy")]
        method, seed_str = name.rsplit("_seed", 1)
        seed = int(seed_str)
        
        if seed < seed_min or seed > seed_max:
            continue
            
        data = np.load(path, allow_pickle=True).item()
        rewards = np.asarray(data.get("rewards", []), dtype=float)
        if rewards.size == 0:
            continue
        runs.setdefault(method, []).append({"seed": seed, "rewards": rewards, "data": data})

    for m in runs:
        runs[m].sort(key=lambda r: r["seed"])
    return runs

# Min/Max für konsistente Normalisierung 
def get_global_bounds(runs, w, max_ep):
    all_rewards = []
    for method in runs:
        for r in runs[method]:
            n = min(len(r["rewards"]), max_ep)
            all_rewards.extend(ma(r["rewards"][:n], w))
    return np.min(all_rewards), np.max(all_rewards)


# Plot 1: Learning Curves
def plot_learning(runs, out_dir, w, max_ep, suffix=""):
    plt.figure(figsize=(10, 6))
    global_min, global_max = get_global_bounds(runs, w, max_ep)
    scale = max(abs(global_min), abs(global_max))
    
    for method in sorted(runs):
        rlist = runs[method]
        n = min(min(len(r["rewards"]) for r in rlist), max_ep)
        curves = np.stack([ma(r["rewards"][:n], w) for r in rlist], axis=0)
        curves = curves / (scale + 1e-10)
        
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)
        plt.plot(np.arange(n), mean, label=method)
        plt.fill_between(np.arange(n), mean - std, mean + std, alpha=0.15)

    plt.xlabel("Episode")
    plt.ylabel(f"Normalized Reward (MA w={w})")
    plt.ylim(-1.05, 1.05)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.title(f"Learning Curves (Normalized){suffix}")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"plot1_learning_curves{suffix.replace(' ', '_')}.png"), dpi=200)
    plt.close()

# Plot 2: Bar Chart, sortiert nach finalem Reward
def plot_bars(runs, out_dir, w, points, suffix=""):
    methods = sorted(runs)
    means = np.zeros((len(points), len(methods)))
    stds = np.zeros((len(points), len(methods)))
    all_vals = []
    
    # Lokaler Durchschnitt um jeden Punkt, w/2 Episoden 
    half_w = w // 2

    for j, method in enumerate(methods):
        for i, ep in enumerate(points):
            vals = []
            for r in runs[method]:
                rewards = np.array(r["rewards"])
                n = len(rewards)
                
                if ep >= n:
                    continue
                
                start = max(0, ep - half_w)
                end = min(n, ep + half_w + 1)
                local_avg = np.mean(rewards[start:end])
                vals.append(local_avg)
                
            vals = np.asarray(vals, dtype=float)
            all_vals.extend(vals)
            means[i, j] = np.nan if vals.size == 0 else vals.mean()
            stds[i, j] = np.nan if vals.size == 0 else vals.std()

    # Nach letztem Zeitpunkt sortieren also die finale Performance
    sort_idx = np.argsort(means[-1])
    methods = [methods[i] for i in sort_idx]
    means = means[:, sort_idx]
    stds = stds[:, sort_idx]

    # Normalisierung
    scale = max(abs(np.nanmin(all_vals)), abs(np.nanmax(all_vals)))
    means = means / (scale + 1e-10)
    stds = stds / (scale + 1e-10)

    plt.figure(figsize=(12, 5))
    x = np.arange(len(methods))
    width = 0.8 / len(points)
    for i, ep in enumerate(points):
        shift = (i - (len(points) - 1) / 2) * width
        plt.bar(x + shift, means[i], width=width, yerr=stds[i], capsize=3, label=f"ep={ep}")

    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel(f"Normalized Reward (MA w={w})")
    plt.ylim(-1.15, 1.15)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.title(f"Reward at Selected Episodes (Normalized){suffix}")
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"plot2_bar_rewards{suffix.replace(' ', '_')}.png"), dpi=200)
    plt.close()

# Plot 3: Convergence Speed, aufsteigend sortiert
def plot_convergence(runs, out_dir, w, thr, suffix=""):
    methods = sorted(runs)
    means, stds = [], []

    for method in methods:
        vals = []
        for r in runs[method]:
            m = ma(r["rewards"], w)
            idx = np.where(m > thr)[0]
            vals.append(np.nan if idx.size == 0 else float(idx[0]))
        arr = np.asarray(vals, dtype=float)
        ok = arr[np.isfinite(arr)]
        means.append(np.nan if ok.size == 0 else ok.mean())
        stds.append(np.nan if ok.size == 0 else ok.std())

    means = np.array(means)
    stds = np.array(stds)
    sort_idx = np.argsort(np.nan_to_num(means, nan=9999))
    methods = [methods[i] for i in sort_idx]
    means = means[sort_idx]
    stds = stds[sort_idx]

    plt.figure(figsize=(12, 5))
    x = np.arange(len(methods))
    plt.bar(x, means, yerr=stds, capsize=3)
    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel(f"Episodes until MA(reward) > {thr}")
    plt.title(f"Convergence Speed (lower = better){suffix}")
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"plot3_convergence{suffix.replace(' ', '_')}.png"), dpi=200)
    plt.close()

# Plot 4: Grid Coverage, aufsteigend sortiert
def plot_coverage(runs, out_dir, suffix=""):
    methods = sorted(runs)
    means, stds = [], []
    
    for method in methods:
        vals = [r["data"].get("final_grid_coverage_percentage", np.nan) for r in runs[method]]
        arr = np.asarray(vals, dtype=float) / 100.0
        means.append(np.nanmean(arr))
        stds.append(np.nanstd(arr))

    means = np.array(means)
    stds = np.array(stds)
    sort_idx = np.argsort(means)
    methods = [methods[i] for i in sort_idx]
    means = means[sort_idx]
    stds = stds[sort_idx]

    plt.figure(figsize=(12, 5))
    x = np.arange(len(methods))
    plt.bar(x, means, yerr=stds, capsize=3, color='steelblue', alpha=0.8)
    plt.xticks(x, methods, rotation=30, ha="right")
    plt.ylabel("Grid Coverage")
    plt.ylim(0, 1.05)
    plt.title(f"Grid Coverage (visited positions / 169){suffix}")
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"plot4_coverage{suffix.replace(' ', '_')}.png"), dpi=200)
    plt.close()


# Box Plot für Final Rewards (letzte N Episoden pro Seed)
def plot_boxplot_rewards(runs, out_dir, last_n=100, suffix=""):
    box_data = []
    labels = []
    medians = []
    
    for method in sorted(runs):
        seed_means = []
        for r in runs[method]:
            rewards = r["rewards"]
            tail = rewards[-last_n:] if len(rewards) >= last_n else rewards
            seed_means.append(np.mean(tail))
        box_data.append(seed_means)
        labels.append(method)
        medians.append(np.median(seed_means))
    
    # Sortiere nach Median (Beste links)
    sort_idx = np.argsort(medians)[::-1]
    box_data = [box_data[i] for i in sort_idx]
    labels = [labels[i] for i in sort_idx]
    
    plt.figure(figsize=(max(10, len(labels) * 1.2), 6))
    bplot = plt.boxplot(box_data, labels=labels, patch_artist=True)
    
    colors = plt.cm.tab10.colors
    for i, patch in enumerate(bplot['boxes']):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.7)
    
    plt.ylabel(f"Average Reward (last {last_n} episodes)")
    plt.title(f"Final Reward Distribution per Method{suffix}")
    plt.xticks(rotation=30, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    save_path = os.path.join(out_dir, f"boxplot_final_reward{suffix.replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"  -> {save_path}")


# Box Plot für Convergence Speed
def plot_boxplot_convergence(runs, out_dir, window=50, threshold=200.0, suffix=""):
    box_data = []
    labels = []
    medians = []
    
    for method in sorted(runs):
        conv_episodes = []
        for r in runs[method]:
            rewards = r["rewards"]
            smoothed = ma(rewards, window)
            idx = np.where(smoothed > threshold)[0]
            if len(idx) > 0:
                conv_episodes.append(idx[0])
        
        if conv_episodes:
            box_data.append(conv_episodes)
            labels.append(method)
            medians.append(np.median(conv_episodes))
    
    if not box_data:
        return
    
    sort_idx = np.argsort(medians)
    box_data = [box_data[i] for i in sort_idx]
    labels = [labels[i] for i in sort_idx]
    
    plt.figure(figsize=(max(10, len(labels) * 1.2), 6))
    bplot = plt.boxplot(box_data, labels=labels, patch_artist=True)
    
    colors = plt.cm.tab10.colors
    for i, patch in enumerate(bplot['boxes']):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.7)
    
    plt.ylabel(f"Episodes until MA(reward) > {threshold}")
    plt.title(f"Convergence Speed Distribution{suffix}\n(lower = faster)")
    plt.xticks(rotation=30, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    save_path = os.path.join(out_dir, f"boxplot_convergence{suffix.replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"  -> {save_path}")

# Vergleichstabelle mit allen wichtigen Metriken
def build_comparison_table(runs, window=50, threshold=200.0, last_n=100):
    rows = []
    
    for method in sorted(runs):
        seeds = runs[method]
        
        final_rewards = []
        best_rewards = []
        convergence_eps = []
        grid_covs = []
        negative_rewards = []
        
        for s in seeds:
            data = s["data"]
            rewards = np.array(s["rewards"], dtype=float)
            
            # Bugfix: Letzte N Episoden, statt alle
            tail = rewards[-last_n:] if len(rewards) >= last_n else rewards
            final_rewards.append(np.mean(tail))
            best_rewards.append(np.max(rewards))
            
            # Convergence Speed
            smoothed = ma(rewards, window)
            idx = np.where(smoothed > threshold)[0]
            if len(idx) > 0:
                convergence_eps.append(idx[0])
            else:
                convergence_eps.append(np.nan)
            
            grid_covs.append(data.get("final_grid_coverage_percentage", np.nan))
            negative_rewards.append(data.get("negative_rewards_count", np.nan))
        
        # Berechne Mean +- Std
        final_rewards = np.array(final_rewards)
        best_rewards = np.array(best_rewards)
        convergence_eps = np.array(convergence_eps)
        grid_covs = np.array(grid_covs)
        negative_rewards = np.array(negative_rewards)
        
        conv_valid = convergence_eps[np.isfinite(convergence_eps)]
        
        row = {
            "Method": method,
            "Final Reward": f"{np.mean(final_rewards):.1f} ± {np.std(final_rewards):.1f}",
            "Best Reward": f"{np.mean(best_rewards):.1f} ± {np.std(best_rewards):.1f}",
            "Convergence (ep)": f"{np.mean(conv_valid):.0f} ± {np.std(conv_valid):.0f}" if len(conv_valid) > 0 else "N/A",
            "Grid Cov (%)": f"{np.mean(grid_covs):.1f} ± {np.std(grid_covs):.1f}",
            "Neg. Rewards": f"{np.mean(negative_rewards):.0f} ± {np.std(negative_rewards):.0f}",
            "_final_reward_mean": np.mean(final_rewards),
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.sort_values("_final_reward_mean", ascending=False)
    df["Rank"] = range(1, len(df) + 1)
    df = df.drop(columns=["_final_reward_mean"])
    
    cols = ["Rank", "Method", "Final Reward", "Best Reward", "Convergence (ep)", "Grid Cov (%)", "Neg. Rewards"]
    df = df[cols]
    
    return df

# Erstellt visuellen Plot der Tabelle
def plot_comparison_table(df, out_path, suffix=""):
    def extract_mean(val):
        if isinstance(val, str):
            if "±" in val:
                return float(val.split("±")[0].strip())
            elif val == "N/A":
                return np.nan
        return float(val)
    
    methods = df["Method"].tolist()
    final_rewards = [extract_mean(v) for v in df["Final Reward"]]
    convergence = [extract_mean(v) for v in df["Convergence (ep)"]]
    grid_cov = [extract_mean(v) for v in df["Grid Cov (%)"]]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(methods))
    
    # Plot 1: Final Reward
    colors1 = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(methods)))
    axes[0].barh(x, final_rewards, color=colors1)
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(methods)
    axes[0].set_xlabel("Final Reward")
    axes[0].set_title("Final Reward (higher = better)")
    axes[0].invert_yaxis()
    
    # Plot 2: Convergence Speed
    colors2 = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(methods)))
    conv_sorted_idx = np.argsort(convergence)
    conv_sorted = [convergence[i] for i in conv_sorted_idx]
    methods_sorted = [methods[i] for i in conv_sorted_idx]
    axes[1].barh(range(len(methods)), conv_sorted, color=colors2)
    axes[1].set_yticks(range(len(methods)))
    axes[1].set_yticklabels(methods_sorted)
    axes[1].set_xlabel("Episodes to Convergence")
    axes[1].set_title("Convergence Speed (lower = better)")
    axes[1].invert_yaxis()
    
    # Plot 3: Grid Coverage
    axes[2].barh(x, grid_cov, color='steelblue', alpha=0.8)
    axes[2].set_yticks(x)
    axes[2].set_yticklabels(methods)
    axes[2].set_xlabel("Grid Coverage (%)")
    axes[2].set_title("Grid Coverage")
    axes[2].set_xlim(0, 100)
    axes[2].invert_yaxis()
    
    plt.suptitle(f"Final Comparison of Exploration Methods{suffix}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

# Generiert die 4 Plots
def generate_standard_plots(runs, out_dir, episodes, window, threshold, suffix=""):
    points = [200, 500, episodes - 1]
    
    plot_learning(runs, out_dir, window, episodes, suffix)
    plot_bars(runs, out_dir, window, points, suffix)
    plot_convergence(runs, out_dir, window, threshold, suffix)
    plot_coverage(runs, out_dir, suffix)

# Generiert Box Plots
def generate_box_plots(runs, out_dir, last_n, window, threshold, suffix=""):
    plot_boxplot_rewards(runs, out_dir, last_n, suffix)
    plot_boxplot_convergence(runs, out_dir, window, threshold, suffix)

# Generiert Comparison Table (CSV + PNG)
def generate_comparison(runs, out_dir, window, threshold, last_n, suffix=""):
    df = build_comparison_table(runs, window, threshold, last_n)
    
    csv_name = f"final_comparison{suffix.replace(' ', '_')}.csv"
    csv_path = os.path.join(out_dir, csv_name)
    df.to_csv(csv_path, index=False)
    print(f"  -> {csv_path}")
    
    print("\n" + df.to_string(index=False) + "\n")
    
    png_name = f"final_comparison{suffix.replace(' ', '_')}.png"
    png_path = os.path.join(out_dir, png_name)
    plot_comparison_table(df, png_path, suffix)

# Generiert Plot über bestimmten Seed-Range
def generate_all_plots(log_dir, out_dir, episodes, window, threshold, last_n, 
                       seed_min, seed_max, suffix="", include_box=True, include_comparison=True):
    runs = load_runs(log_dir, seed_min, seed_max)
    
    if not runs:
        return
    
    generate_standard_plots(runs, out_dir, episodes, window, threshold, suffix)
    
    if include_box:
        generate_box_plots(runs, out_dir, last_n, window, threshold, suffix)
    
    if include_comparison:
        generate_comparison(runs, out_dir, window, threshold, last_n, suffix)



# MAIN

def main():
    p = argparse.ArgumentParser(description="Erstellt alle Plots für RL Experimente")
    
    # Pfade
    p.add_argument("--log_dir", default=None)
    p.add_argument("--out_dir", default=None)
    
    # Parameter
    p.add_argument("--window", type=int, default=50, help="Moving Average Fenster")
    p.add_argument("--threshold", type=float, default=200.0, help="Convergence Threshold")
    p.add_argument("--last_n", type=int, default=100, help="Letzte N Episoden für Final Reward")
    p.add_argument("--episodes", type=int, default=1500, help="Anzahl Episoden")
    
    # Seed-Bereich
    p.add_argument("--seed_min", type=int, default=0)
    p.add_argument("--seed_max", type=int, default=9)
    
    # Plot-Auswahl
    p.add_argument("--no_box", action="store_true", help="Keine Box Plots erstellen")
    p.add_argument("--no_comparison", action="store_true", help="Keine Comparison Table erstellen")
    
    # --both, plottet einmal Experiment 1 (seed 0-9), und einmal Expirement 2 (seed 10-19)
    p.add_argument("--both", action="store_true", 
                   help="Erstellt Plots für beide Experimente (Seeds 0-9 und 10-19)")
    p.add_argument("--episodes1", type=int, default=1500, help="Episoden für Exp1")
    p.add_argument("--episodes2", type=int, default=800, help="Episoden für Exp2")
    
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))

    log_dir = args.log_dir or os.path.join(root, "logs")
    out_dir = args.out_dir or os.path.join(root, "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    include_box = not args.no_box
    include_comparison = not args.no_comparison

    if args.both:
        # Experiment 1: Easy (Seeds 0-9)
        print("EXPERIMENT 1: Easy (7 Items, 1500 Episoden, Seeds 0-9)")
        generate_all_plots(
            log_dir, out_dir,
            episodes=args.episodes1,
            window=args.window,
            threshold=args.threshold,
            last_n=args.last_n,
            seed_min=0, seed_max=9,
            suffix=" [Exp1 - Easy]",
            include_box=include_box,
            include_comparison=include_comparison
        )
        
        # Experiment 2: Hard (Seeds 10-19)
        print("EXPERIMENT 2: Hard (10 Items, 800 Episoden, Seeds 10-19)")
        generate_all_plots(
            log_dir, out_dir,
            episodes=args.episodes2,
            window=args.window,
            threshold=args.threshold,
            last_n=args.last_n,
            seed_min=10, seed_max=19,
            suffix=" [Exp2 - Hard]",
            include_box=include_box,
            include_comparison=include_comparison
        )
    else:
        # Einzelner Seed-Bereich
        suffix = f" [Seeds {args.seed_min}-{args.seed_max}]" if args.seed_min != 0 or args.seed_max != 9 else ""
        generate_all_plots(
            log_dir, out_dir,
            episodes=args.episodes,
            window=args.window,
            threshold=args.threshold,
            last_n=args.last_n,
            seed_min=args.seed_min,
            seed_max=args.seed_max,
            suffix=suffix,
            include_box=include_box,
            include_comparison=include_comparison
        )

    print(f"\nAlle Plots gespeichert in: {out_dir}")


if __name__ == "__main__":
    main()