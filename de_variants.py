import argparse
import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from de_algorithm import DEResult, de_rand_1_bin
from de_tuning import calc_std, make_stagnation_stopper, pad_history, save_compare_npz
from f1_track import build_f1_track
from f1_simulation import F1LapEvaluator

RESULTS_DIR = "results"
DEFAULT_SEEDS = [7, 19, 31, 42, 64]

VARIANT_COLORS = ["#00e676", "#4fc3f7", "#ffca28", "#ff7043"]


def crossover_exp(target, mutant, cr, rng):
    """Incrucisare exponentiala (crossoverExp): copiaza un bloc circular contiguu"""

    dim = len(target)
    trial = target.copy()
    start_idx = int(rng.integers(dim))
    trial[start_idx] = mutant[start_idx]

    length = 1
    while length < dim and rng.random() < cr:
        pos = (start_idx + length) % dim
        trial[pos] = mutant[pos]
        length += 1

    return trial


def de_variant(
    fitness_fn,
    bounds,
    mutation="rand/1",
    crossover="bin",
    pop_size=40,
    f_weight=0.5,
    cr=0.9,
    generations=250,
    seed=42,
    on_generation=None,
    stop_fn=None,
):
    """Evolutie diferentiala cu mutatie rand/1 sau best/1 si incrucisare bin sau exp"""

    if mutation not in ("rand/1", "best/1"):
        raise ValueError("mutation trebuie sa fie 'rand/1' sau 'best/1'")
    if crossover not in ("bin", "exp"):
        raise ValueError("crossover trebuie sa fie 'bin' sau 'exp'")
    if pop_size < 4:
        raise ValueError("pop_size trebuie sa fie >= 4")
    if not (0.0 < f_weight <= 2.0):
        raise ValueError("f_weight (F) trebuie sa fie in (0, 2]")
    if not (0.0 <= cr <= 1.0):
        raise ValueError("cr (CR) trebuie sa fie in [0, 1]")
    if generations < 0:
        raise ValueError("generations trebuie sa fie >= 0")
    if len(bounds) == 0:
        raise ValueError("bounds nu poate fi gol")

    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)
    if np.any(low >= high):
        raise ValueError("fiecare limita trebuie sa respecte low < high")

    rng = np.random.default_rng(seed)
    dim = len(bounds)

    # aceeasi initializare ca in de_rand_1_bin pentru comparatie corecta pe seed
    pop = rng.uniform(low, high, size=(pop_size, dim))
    scores = np.array([float(fitness_fn(ind)) for ind in pop], dtype=float)

    best_idx = int(np.argmin(scores))
    best_x = pop[best_idx].copy()
    best_score = float(scores[best_idx])

    best_history = [best_score]
    mean_history = [float(np.mean(scores))]
    generations_run = 0

    for gen in range(1, generations + 1):
        new_pop = pop.copy()
        new_scores = scores.copy()
        gen_best_idx = int(np.argmin(scores))

        for i in range(pop_size):
            if mutation == "rand/1":
                pool = [idx for idx in range(pop_size) if idx != i]
                r1, r2, r3 = rng.choice(pool, size=3, replace=False)
                mutant = pop[r1] + f_weight * (pop[r2] - pop[r3])
            else:
                pool = [idx for idx in range(pop_size) if idx != i and idx != gen_best_idx]
                r1, r2 = rng.choice(pool, size=2, replace=False)
                mutant = pop[gen_best_idx] + f_weight * (pop[r1] - pop[r2])

            mutant = np.clip(mutant, low, high)

            if crossover == "bin":
                cross_mask = rng.random(dim) < cr
                k = int(rng.integers(dim))
                cross_mask[k] = True
                trial = np.where(cross_mask, mutant, pop[i])
            else:
                trial = crossover_exp(pop[i], mutant, cr, rng)

            trial_score = float(fitness_fn(trial))
            if trial_score <= scores[i]:
                new_pop[i] = trial
                new_scores[i] = trial_score

        pop = new_pop
        scores = new_scores
        generations_run = gen

        cur_best_idx = int(np.argmin(scores))
        if scores[cur_best_idx] < best_score:
            best_score = float(scores[cur_best_idx])
            best_x = pop[cur_best_idx].copy()

        mean_score = float(np.mean(scores))
        best_history.append(best_score)
        mean_history.append(mean_score)

        if on_generation is not None:
            on_generation(gen, best_score, mean_score)

        if stop_fn is not None and stop_fn(best_history, mean_history):
            break

    return DEResult(
        best_x=best_x,
        best_score=best_score,
        best_history=best_history,
        mean_history=mean_history,
        generations_run=generations_run,
    )


def build_variants():
    """Lista variantelor comparate; varianta standard apeleaza de_rand_1_bin"""

    return [
        {"name": "DE/rand/1/bin", "standard": True, "mutation": "rand/1", "crossover": "bin"},
        {"name": "DE/best/1/bin", "standard": False, "mutation": "best/1", "crossover": "bin"},
        {"name": "DE/rand/1/exp", "standard": False, "mutation": "rand/1", "crossover": "exp"},
        {"name": "DE/best/1/exp", "standard": False, "mutation": "best/1", "crossover": "exp"},
    ]


def run_variant_benchmark(
    evaluator,
    variants,
    seeds,
    pop_size=40,
    f_weight=0.5,
    cr=0.9,
    generations=250,
    stop_fn=None,
):
    """Ruleaza toate variantele pe aceleasi seed-uri si agregheaza statisticile"""

    summaries = []
    target_len = generations + 1

    for var in variants:
        print(f"\nVarianta {var['name']}:")
        runs = []
        for seed in seeds:
            t0 = time.perf_counter()
            if var["standard"]:
                res = de_rand_1_bin(
                    fitness_fn=evaluator.fitness,
                    bounds=evaluator.get_bounds(),
                    pop_size=pop_size,
                    f_weight=f_weight,
                    cr=cr,
                    generations=generations,
                    seed=seed,
                    stop_fn=stop_fn,
                )
            else:
                res = de_variant(
                    fitness_fn=evaluator.fitness,
                    bounds=evaluator.get_bounds(),
                    mutation=var["mutation"],
                    crossover=var["crossover"],
                    pop_size=pop_size,
                    f_weight=f_weight,
                    cr=cr,
                    generations=generations,
                    seed=seed,
                    stop_fn=stop_fn,
                )
            elapsed = time.perf_counter() - t0
            sim_res = evaluator.simulate(res.best_x)
            run = {
                "variant": var["name"],
                "seed": seed,
                "best_score": float(res.best_score),
                "lap_time": float(sim_res.lap_time),
                "penalty": float(sim_res.penalty),
                "num_violations": int(sim_res.num_violations),
                "gates_ok": bool(sim_res.gates_ok),
                "valid": bool(sim_res.num_violations == 0 and sim_res.gates_ok),
                "generations_run": res.generations_run,
                "elapsed_s": elapsed,
                "best_history": res.best_history,
                "sim_res": sim_res,
            }
            runs.append(run)
            print(
                f"    seed {seed:3d}: scor={run['best_score']:.3f}, tur={run['lap_time']:.3f}s, "
                f"viol={run['num_violations']}, gen={run['generations_run']}/{generations}, t={elapsed:.1f}s"
            )

        scores = np.array([r["best_score"] for r in runs], dtype=float)
        laps = np.array([r["lap_time"] for r in runs], dtype=float)
        gens = np.array([r["generations_run"] for r in runs], dtype=float)
        times = np.array([r["elapsed_s"] for r in runs], dtype=float)
        hist_mat = np.vstack([pad_history(r["best_history"], target_len) for r in runs])
        best_run = min(runs, key=lambda r: r["best_score"])

        cfg = {
            "short": var["name"],
            "label": f"{var['name']} (NP={pop_size}, F={f_weight}, CR={cr}, {generations}g)",
            "generations": generations,
            "visible_default": True,
        }

        item = {
            "name": var["name"],
            "cfg": cfg,
            "runs": runs,
            "best_run": best_run,
            "n_runs": len(runs),
            "scores": scores,
            "score_mean": float(np.mean(scores)),
            "score_std": calc_std(scores),
            "score_median": float(np.median(scores)),
            "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)),
            "lap_mean": float(np.mean(laps)),
            "gen_mean": float(np.mean(gens)),
            "time_mean": float(np.mean(times)),
            "valid_count": int(sum(1 for r in runs if r["valid"])),
            "hist_mean": np.mean(hist_mat, axis=0),
            "hist_std": np.std(hist_mat, axis=0, ddof=1) if len(runs) > 1 else np.zeros(target_len),
            "best_hist_padded": pad_history(best_run["best_history"], target_len),
            "hist_len": target_len,
        }
        summaries.append(item)

        print(
            f"  -> medie={item['score_mean']:.3f} +/- {item['score_std']:.3f}, "
            f"min={item['score_min']:.3f}, valid={item['valid_count']}/{len(runs)}, "
            f"gen={item['gen_mean']:.1f}, t={item['time_mean']:.2f}s"
        )

    return summaries


def save_summary_csv(summaries, out_path):
    """Salveaza statisticile variantelor in CSV"""

    fields = [
        "variant",
        "n_runs",
        "score_mean",
        "score_std",
        "score_median",
        "score_min",
        "score_max",
        "lap_mean",
        "gen_mean",
        "time_mean",
        "valid_count",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            writer.writerow(
                {
                    "variant": item["name"],
                    "n_runs": item["n_runs"],
                    "score_mean": f"{item['score_mean']:.4f}",
                    "score_std": f"{item['score_std']:.4f}",
                    "score_median": f"{item['score_median']:.4f}",
                    "score_min": f"{item['score_min']:.4f}",
                    "score_max": f"{item['score_max']:.4f}",
                    "lap_mean": f"{item['lap_mean']:.4f}",
                    "gen_mean": f"{item['gen_mean']:.2f}",
                    "time_mean": f"{item['time_mean']:.3f}",
                    "valid_count": item["valid_count"],
                }
            )


def save_runs_csv(summaries, out_path):
    """Salveaza fiecare rulare individuala pentru variante"""

    fields = [
        "variant",
        "seed",
        "best_score",
        "lap_time",
        "penalty",
        "num_violations",
        "gates_ok",
        "valid",
        "generations_run",
        "elapsed_s",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            for r in item["runs"]:
                writer.writerow(
                    {
                        "variant": r["variant"],
                        "seed": r["seed"],
                        "best_score": f"{r['best_score']:.4f}",
                        "lap_time": f"{r['lap_time']:.4f}",
                        "penalty": f"{r['penalty']:.4f}",
                        "num_violations": r["num_violations"],
                        "gates_ok": r["gates_ok"],
                        "valid": r["valid"],
                        "generations_run": r["generations_run"],
                        "elapsed_s": f"{r['elapsed_s']:.4f}",
                    }
                )


def plot_convergence(summaries, generations, rule_label, out_path):
    """Salveaza graficul de convergenta complet si zona finala marita"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    gens = np.arange(generations + 1)
    zoom_start = min(max(generations - 1, 0), max(1, generations // 3))

    full_vals = []
    tail_vals = []
    for idx, item in enumerate(summaries):
        mean_c = item["hist_mean"]
        std_c = item["hist_std"]
        color = VARIANT_COLORS[idx % len(VARIANT_COLORS)]
        ax1.plot(gens, mean_c, linewidth=2.0, color=color, label=item["name"])
        ax1.fill_between(gens, mean_c - std_c, mean_c + std_c, color=color, alpha=0.14)
        full_vals.append(mean_c)

        ax2.plot(gens[zoom_start:], mean_c[zoom_start:], linewidth=2.0, color=color, label=item["name"])
        ax2.fill_between(
            gens[zoom_start:],
            mean_c[zoom_start:] - std_c[zoom_start:],
            mean_c[zoom_start:] + std_c[zoom_start:],
            color=color,
            alpha=0.14,
        )
        tail_vals.append(mean_c[zoom_start:])

    all_full = np.concatenate(full_vals)
    y_low = max(18.0, float(np.min(all_full)) - 0.5)
    y_high = min(55.0, max(y_low + 6.0, float(np.percentile(all_full, 90)) + 2.0))
    ax1.set_ylim(y_low, y_high)
    ax1.set_title("Evolutia completa")
    ax1.set_xlabel("generatie")
    ax1.set_ylabel("scor fitness (medie +/- 1 std)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    all_tail = np.concatenate(tail_vals)
    t_low = float(np.min(all_tail)) - 0.25
    t_high = float(np.percentile(all_tail, 95)) + 0.35
    if t_high <= t_low:
        t_high = t_low + 1.0
    ax2.set_ylim(t_low, t_high)
    ax2.set_title(f"Zoom (generatiile {zoom_start}-{generations})")
    ax2.set_xlabel("generatie")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(f"Comparatie variante DE ({rule_label})")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def plot_distribution(summaries, rule_label, out_path):
    """Boxplot cu distributia scorurilor finale obtinute pe toate seed-urile"""

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    score_lists = [s["scores"] for s in summaries]
    labels = [s["name"] for s in summaries]
    positions = np.arange(1, len(summaries) + 1)

    ax.boxplot(score_lists, positions=positions, widths=0.45, showmeans=True)

    rng = np.random.default_rng(0)
    for idx, (pos, scores) in enumerate(zip(positions, score_lists)):
        jitter = rng.uniform(-0.1, 0.1, size=len(scores))
        color = VARIANT_COLORS[idx % len(VARIANT_COLORS)]
        ax.scatter(np.full(len(scores), pos) + jitter, scores, color=color, edgecolors="#263238", s=34, zorder=4)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("scor fitness final")
    ax.set_title(f"Distributia scorului final pe seed-uri ({rule_label})")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def plot_paths_overlay(track, summaries, rule_label, out_path):
    """Deseneaza pe circuit cele mai bune trasee ale variantelor si zona de diferenta maxima"""

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.patch.set_facecolor("#2b2d30")
    ax.set_facecolor("#2b2d30")

    left = np.vstack([track.left_border, track.left_border[0]])
    right = np.vstack([track.right_border, track.right_border[0]])
    ax.fill(right[:, 0], right[:, 1], color="#4a4e54", edgecolor="none", zorder=1)
    ax.fill(left[:, 0], left[:, 1], color="#2b2d30", edgecolor="none", zorder=1)
    ax.plot(left[:, 0], left[:, 1], color="white", linewidth=1.4, zorder=2)
    ax.plot(right[:, 0], right[:, 1], color="white", linewidth=1.4, zorder=2)

    ref_time = summaries[0]["best_run"]["lap_time"]
    styles = ["-", "--", "-.", ":"]

    for idx, item in enumerate(summaries):
        sim = item["best_run"]["sim_res"]
        line = np.vstack([sim.path, sim.path[0]])
        diff = sim.lap_time - ref_time
        diff_txt = "ref" if idx == 0 else f"{diff:+.2f} s"
        ax.plot(
            line[:, 0],
            line[:, 1],
            color=VARIANT_COLORS[idx % len(VARIANT_COLORS)],
            linestyle=styles[idx % len(styles)],
            linewidth=2.2 if idx == 0 else 1.7,
            zorder=3 + idx,
            label=f"{item['name']} ({sim.lap_time:.2f} s, {diff_txt})",
        )

    ax.set_aspect("equal")
    ax.set_ylim(-95, 128)
    ax.set_title(f"Comparatie trasee optime pe variante DE ({rule_label})", color="white")
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")
    ax.tick_params(colors="white")
    ax.legend(loc="upper center", ncol=2, facecolor="#36393f", edgecolor="#555a60", labelcolor="white", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Comparatie DE/rand/1/bin cu best/1 si crossoverExp")
    parser.add_argument("--strict", action="store_true", help="Foloseste regula stricta (1 roata afara)")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, help="Lista de seed-uri")
    parser.add_argument("--pop-size", type=int, default=40, help="Dimensiunea populatiei (NP)")
    parser.add_argument("--f-weight", type=float, default=0.5, help="Factorul de mutatie (F)")
    parser.add_argument("--cr", type=float, default=0.9, help="Rata de incrucisare (CR)")
    parser.add_argument("--generations", type=int, default=250, help="Numarul maxim de generatii")
    parser.add_argument("--use-stop", action="store_true", help="Activeaza criteriul de oprire pe stagnare")
    parser.add_argument("--patience", type=int, default=40, help="Generatii fara progres pentru stop_fn")
    parser.add_argument("--out-dir", type=str, default=RESULTS_DIR, help="Folderul de iesire")
    parser.add_argument("--no-show", action="store_true", help="Salveaza graficele fara sa deschida ferestre")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    track = build_f1_track()
    evaluator = F1LapEvaluator(track, num_nodes=20, strict_all_inside=args.strict)
    center_sim = evaluator.simulate(np.zeros(20))
    rule_label = "strict" if args.strict else "regula F1"
    suffix = "_strict" if args.strict else ""

    stop_fn = None
    if args.use_stop:
        min_gens = min(60, max(1, args.generations // 2))
        stop_fn = make_stagnation_stopper(patience=args.patience, min_generations=min_gens)

    variants = build_variants()
    print(
        f"Comparatie variante ({rule_label}): NP={args.pop_size}, F={args.f_weight}, "
        f"CR={args.cr}, gen={args.generations}, seeds={args.seeds}"
    )

    t0 = time.perf_counter()
    summaries = run_variant_benchmark(
        evaluator=evaluator,
        variants=variants,
        seeds=args.seeds,
        pop_size=args.pop_size,
        f_weight=args.f_weight,
        cr=args.cr,
        generations=args.generations,
        stop_fn=stop_fn,
    )
    elapsed_total = time.perf_counter() - t0

    csv_path = os.path.join(args.out_dir, f"de_variants_summary{suffix}.csv")
    runs_csv = os.path.join(args.out_dir, f"de_variants_runs{suffix}.csv")
    conv_path = os.path.join(args.out_dir, f"de_variants_convergence{suffix}.png")
    dist_path = os.path.join(args.out_dir, f"de_variants_distribution{suffix}.png")
    paths_path = os.path.join(args.out_dir, f"de_variants_paths{suffix}.png")
    compare_npz = os.path.join(args.out_dir, f"f1_variants_compare{suffix}.npz")

    params_info = f"NP={args.pop_size}, F={args.f_weight}, CR={args.cr}, {args.generations}g, {len(args.seeds)} seed-uri"
    save_summary_csv(summaries, csv_path)
    save_runs_csv(summaries, runs_csv)
    save_compare_npz(
        summaries=summaries,
        mode_title="Comparatie variante DE",
        rule_label=rule_label,
        params_info=params_info,
        center_lap_time=center_sim.lap_time,
        out_path=compare_npz,
        ref_index=0,
    )
    plot_convergence(summaries, args.generations, rule_label, conv_path)
    plot_distribution(summaries, rule_label, dist_path)
    plot_paths_overlay(track, summaries, rule_label, paths_path)

    print(f"\nGata in {elapsed_total:.1f} s. Fisiere salvate in {args.out_dir}/:")
    for path in (csv_path, runs_csv, compare_npz, conv_path, dist_path, paths_path):
        print(f"  - {path}")

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
