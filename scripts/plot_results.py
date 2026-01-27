import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt


# Moving Average
def ma(x, w):
    """Moving Average mit korrekter Randbehandlung."""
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

    #  nach letztem Zeitpunkt sortieren also die finale Performance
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

    # Sortiere nach Größe (aufsteigend)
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

# Plot-Generator (mit Seed-Range Auswahl)
def generate_plots(log_dir, out_dir, episodes, window, threshold, seed_min, seed_max, suffix=""):
    runs = load_runs(log_dir, seed_min, seed_max)
    
    if not runs:
        print(f"Keine Daten für Seeds {seed_min}-{seed_max} gefunden!")
        return
    
    print(f"Gefundene Methoden (Seeds {seed_min}-{seed_max}): {list(runs.keys())}")
    print(f"Runs pro Methode: {[len(runs[m]) for m in runs]}")
    
    points = [200, 500, episodes - 1]
    
    plot_learning(runs, out_dir, window, episodes, suffix)
    plot_bars(runs, out_dir, window, points, suffix)
    plot_convergence(runs, out_dir, window, threshold, suffix)
    plot_coverage(runs, out_dir, suffix)
    
    print(f"Plots gespeichert mit Suffix: '{suffix}'")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--threshold", type=float, default=200.0)
    p.add_argument("--episodes", type=int, default=1500,
                   help="Anzahl Episoden für die Plots")
    
    p.add_argument("--seed_min", type=int, default=0,
                   help="Minimaler Seed (default: 0)")
    p.add_argument("--seed_max", type=int, default=9,
                   help="Maximaler Seed (default: 9)")
    
    # --both, plottet einmal seed 0-9, und einmal seed 10-19
    p.add_argument("--both", action="store_true", 
                   help="Erstellt Plots für beide Experimente (Seeds 0-9 und 10-19)")
    p.add_argument("--episodes1", type=int, default=1500, 
                   help="Episoden für Experiment 1 (Seeds 0-9)")
    p.add_argument("--episodes2", type=int, default=800,
                   help="Episoden für Experiment 2 (Seeds 10-19)")
    
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))

    log_dir = args.log_dir or os.path.join(root, "logs")
    out_dir = args.out_dir or os.path.join(root, "evaluation")
    os.makedirs(out_dir, exist_ok=True)

    if args.both:
        # Experiment 1: Aktuelles Setup (Seeds 0-9)
        print("EXPERIMENT 1: Aktuelles Setup (7 Items, 1500 Episoden)")
        print("Seeds: 0-9")
        generate_plots(
            log_dir, out_dir, 
            episodes=args.episodes1, 
            window=args.window, 
            threshold=args.threshold,
            seed_min=0, seed_max=9,
            suffix=" [Exp1 - Easy]"
        )
        
        # Experiment 2: Schwieriges Setup (Seeds 10-19)
        print("EXPERIMENT 2: Schwieriges Setup (10 Items, 800 Episoden)")
        print("Seeds: 10-19")
        generate_plots(
            log_dir, out_dir,
            episodes=args.episodes2,
            window=args.window,
            threshold=args.threshold,
            seed_min=10, seed_max=19,
            suffix=" [Exp2 - Hard]"
        )
    else:
        suffix = f" [Seeds {args.seed_min}-{args.seed_max}]" if args.seed_min != 0 or args.seed_max != 9 else ""
        print(f"Erstelle Plots für Seeds {args.seed_min}-{args.seed_max}")
        generate_plots(
            log_dir, out_dir,
            episodes=args.episodes,
            window=args.window,
            threshold=args.threshold,
            seed_min=args.seed_min,
            seed_max=args.seed_max,
            suffix=suffix
        )

    print(f"\nAlle Plots gespeichert in: {out_dir}")


if __name__ == "__main__":
    main()