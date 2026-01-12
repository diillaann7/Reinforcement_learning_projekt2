# scripts/analyze_results.py
import os
import glob
import argparse
import numpy as np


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


def first_ma_above(rewards, w, thr):
    m = ma(rewards, w)
    idx = np.where(m > thr)[0]
    return None if idx.size == 0 else int(idx[0])


def write_csv(runs, out_dir, w, thr, last_n):
    os.makedirs(out_dir, exist_ok=True)

    lines = ["method,seed,convergence_episode\n"]
    for method in sorted(runs):
        for r in runs[method]:
            ep = first_ma_above(r["rewards"], w, thr)
            lines.append(f"{method},{r['seed']},{'' if ep is None else ep}\n")
    with open(os.path.join(out_dir, "convergence_per_seed.csv"), "w", encoding="utf-8") as f:
        f.writelines(lines)

    with open(os.path.join(out_dir, "summary_per_run.csv"), "w", encoding="utf-8") as f:
        f.write(
            "method,seed,final_avg_last_raw,final_avg_last_ma,best_reward,"
            "state_coverage,final_coverage_pct,grid_coverage,final_grid_coverage_pct,negative_rewards_count\n"
        )
        for method in sorted(runs):
            for r in runs[method]:
                rewards = r["rewards"]
                data = r["data"]
                tail = rewards[-last_n:] if len(rewards) >= last_n else rewards
                final_raw = float(np.mean(tail))
                final_ma = float(np.mean(ma(rewards, w)[-min(last_n, len(rewards)):]))

                f.write(
                    f"{method},{r['seed']},{final_raw:.4f},{final_ma:.4f},{float(np.max(rewards)):.4f},"
                    f"{data.get('state_coverage','')},{data.get('final_coverage_percentage','')},"
                    f"{data.get('grid_coverage','')},{data.get('final_grid_coverage_percentage','')},"
                    f"{data.get('negative_rewards_count','')}\n"
                )

    with open(os.path.join(out_dir, "summary_per_method.csv"), "w", encoding="utf-8") as f:
        f.write(
            "method,final_avg_last_raw_mean,final_avg_last_raw_std,"
            "final_avg_last_ma_mean,final_avg_last_ma_std,best_reward_mean,best_reward_std\n"
        )
        for method in sorted(runs):
            finals_raw, finals_ma, bests = [], [], []
            for r in runs[method]:
                rewards = r["rewards"]
                tail = rewards[-last_n:] if len(rewards) >= last_n else rewards
                finals_raw.append(float(np.mean(tail)))
                finals_ma.append(float(np.mean(ma(rewards, w)[-min(last_n, len(rewards)):])))
                bests.append(float(np.max(rewards)))

            finals_raw = np.asarray(finals_raw, dtype=float)
            finals_ma = np.asarray(finals_ma, dtype=float)
            bests = np.asarray(bests, dtype=float)

            f.write(
                f"{method},{finals_raw.mean():.4f},{finals_raw.std():.4f},"
                f"{finals_ma.mean():.4f},{finals_ma.std():.4f},"
                f"{bests.mean():.4f},{bests.std():.4f}\n"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--threshold", type=float, default=250.0)
    p.add_argument("--last_n", type=int, default=100)
    args = p.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))

    log_dir = args.log_dir or os.path.join(root, "logs")
    out_dir = args.out_dir or os.path.join(root, "evaluation")

    runs = load_runs(log_dir)
    write_csv(runs, out_dir, args.window, args.threshold, args.last_n)
    print(f"Saved CSVs to: {out_dir}")


main()
