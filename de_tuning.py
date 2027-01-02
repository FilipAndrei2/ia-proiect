import argparse
import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from de_algorithm import de_rand_1_bin
from f1_track import build_f1_track
from f1_simulation import F1LapEvaluator

RESULTS_DIR = "results"
DEFAULT_SEEDS = [7, 19, 31, 42, 64]


def build_default_configs(generations_override=None):
    """Defineste configuratiile de test pentru NP, F si CR"""

    def pick_gen(default_val):
        return default_val if generations_override is None else generations_override

    g_def = pick_gen(200)
    g_std = pick_gen(250)

    return [
        {
            "label": f"default (NP=40, F=0.8, CR=0.9, {g_def}g)",
            "short": f"default F=0.8 ({g_def}g)",
            "pop_size": 40,
            "f_weight": 0.8,
            "cr": 0.9,
            "generations": g_def,
            "groups": ["F"],
            "is_default": True,
            "visible_default": True,
        },
        {
            "label": f"NP=40, F=0.8, CR=0.9 ({g_std}g)",
            "short": f"F=0.8 ({g_std}g)",
            "pop_size": 40,
            "f_weight": 0.8,
            "cr": 0.9,
            "generations": g_std,
            "groups": ["F"],
            "visible_default": False,
        },
        {
            "label": f"NP=40, F=0.5, CR=0.9 ({g_std}g)",
            "short": f"F=0.5, CR=0.9 ({g_std}g)",
            "pop_size": 40,
            "f_weight": 0.5,
            "cr": 0.9,
            "generations": g_std,
            "groups": ["F", "CR", "NP"],
            "visible_default": True,
        },
        {
            "label": f"NP=40, F=0.3, CR=0.9 ({g_std}g)",
            "short": f"F=0.3 ({g_std}g)",
            "pop_size": 40,
            "f_weight": 0.3,
            "cr": 0.9,
            "generations": g_std,
            "groups": ["F"],
            "visible_default": False,
        },
        {
            "label": f"NP=40, F=0.5, CR=0.5 ({g_std}g)",
            "short": f"CR=0.5 ({g_std}g)",
            "pop_size": 40,
            "f_weight": 0.5,
            "cr": 0.5,
            "generations": g_std,
            "groups": ["CR"],
            "visible_default": False,
        },
        {
            "label": f"NP=40, F=0.5, CR=0.2 ({g_std}g)",
            "short": f"CR=0.2 ({g_std}g)",
            "pop_size": 40,
            "f_weight": 0.5,
            "cr": 0.2,
            "generations": g_std,
            "groups": ["CR"],
            "visible_default": True,
        },
        {
            "label": f"NP=25, F=0.5, CR=0.9 ({g_std}g)",
            "short": f"NP=25 ({g_std}g)",
            "pop_size": 25,
            "f_weight": 0.5,
            "cr": 0.9,
            "generations": g_std,
            "groups": ["NP"],
            "visible_default": False,
        },
        {
            "label": f"NP=60, F=0.5, CR=0.9 ({g_std}g)",
            "short": f"NP=60 ({g_std}g)",
            "pop_size": 60,
            "f_weight": 0.5,
            "cr": 0.9,
            "generations": g_std,
            "groups": ["NP"],
            "visible_default": True,
        },
    ]


def make_stagnation_stopper(patience=40, min_delta=1e-3, min_generations=60, mean_gap_tol=1e-3):
    """Creeaza functia stop_fn(best_history, mean_history) pentru oprire pe stagnare"""

    if patience < 1:
        raise ValueError("patience trebuie sa fie >= 1")
    if min_delta < 0.0:
        raise ValueError("min_delta trebuie sa fie >= 0")
    if min_generations < 0:
        raise ValueError("min_generations trebuie sa fie >= 0")

    def stop_fn(best_history, mean_history):
        gen = len(best_history) - 1
        if gen < min_generations:
            return False

        # oprim daca populatia a colapsat in jurul aceluiasi scor
        if mean_gap_tol is not None and abs(mean_history[-1] - best_history[-1]) <= mean_gap_tol:
            return True

        if len(best_history) <= patience:
            return False

        improvement = best_history[-1 - patience] - best_history[-1]
        return improvement < min_delta

    return stop_fn


def calc_std(values):
    """Deviatia standard de esantion, cu 0.0 pentru un singur element"""

    arr = np.asarray(values, dtype=float)
    if len(arr) <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def pad_history(history, target_len):
    """Extinde istoricul cu ultima valoare cand rularea s-a oprit mai devreme"""

    arr = np.asarray(history, dtype=float)
    if len(arr) >= target_len:
        return arr[:target_len]
    tail = np.full(target_len - len(arr), arr[-1], dtype=float)
    return np.concatenate([arr, tail])


def run_single(evaluator, cfg, seed, stop_fn=None):
    """Executa o singura rulare DE si pastreaza metricile si traseul obtinut"""

    t0 = time.perf_counter()
    de_res = de_rand_1_bin(
        fitness_fn=evaluator.fitness,
        bounds=evaluator.get_bounds(),
        pop_size=cfg["pop_size"],
        f_weight=cfg["f_weight"],
        cr=cfg["cr"],
        generations=cfg["generations"],
        seed=seed,
        stop_fn=stop_fn,
    )
    elapsed = time.perf_counter() - t0
    sim_res = evaluator.simulate(de_res.best_x)

    return {
        "label": cfg["label"],
        "seed": seed,
        "pop_size": cfg["pop_size"],
        "f_weight": cfg["f_weight"],
        "cr": cfg["cr"],
        "max_generations": cfg["generations"],
        "generations_run": de_res.generations_run,
        "stopped_early": de_res.generations_run < cfg["generations"],
        "evals": cfg["pop_size"] * (de_res.generations_run + 1),
        "elapsed_s": elapsed,
        "best_x": de_res.best_x,
        "best_score": float(de_res.best_score),
        "lap_time": float(sim_res.lap_time),
        "penalty": float(sim_res.penalty),
        "num_violations": int(sim_res.num_violations),
        "gates_ok": bool(sim_res.gates_ok),
        "valid": bool(sim_res.num_violations == 0 and sim_res.gates_ok),
        "best_history": de_res.best_history,
        "mean_history": de_res.mean_history,
        "sim_res": sim_res,
    }


def summarize_runs(cfg, runs):
    """Calculeaza statisticile si alege cel mai bun run pentru vizualizare"""

    scores = np.array([r["best_score"] for r in runs], dtype=float)
    lap_times = np.array([r["lap_time"] for r in runs], dtype=float)
    gens = np.array([r["generations_run"] for r in runs], dtype=float)
    evals = np.array([r["evals"] for r in runs], dtype=float)
    times = np.array([r["elapsed_s"] for r in runs], dtype=float)

    target_len = cfg["generations"] + 1
    hist_matrix = np.vstack([pad_history(r["best_history"], target_len) for r in runs])
    best_run = min(runs, key=lambda r: r["best_score"])

    return {
        "cfg": cfg,
        "runs": runs,
        "best_run": best_run,
        "n_runs": len(runs),
        "score_mean": float(np.mean(scores)),
        "score_std": calc_std(scores),
        "score_median": float(np.median(scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "lap_mean": float(np.mean(lap_times)),
        "lap_std": calc_std(lap_times),
        "gen_mean": float(np.mean(gens)),
        "gen_std": calc_std(gens),
        "evals_mean": float(np.mean(evals)),
        "evals_std": calc_std(evals),
        "time_mean": float(np.mean(times)),
        "time_std": calc_std(times),
        "valid_count": int(sum(1 for r in runs if r["valid"])),
        "stopped_early_count": int(sum(1 for r in runs if r["stopped_early"])),
        "hist_mean": np.mean(hist_matrix, axis=0),
        "hist_std": np.std(hist_matrix, axis=0, ddof=1) if len(runs) > 1 else np.zeros(target_len),
        "best_hist_padded": pad_history(best_run["best_history"], target_len),
        "hist_len": target_len,
    }


def save_compare_npz(summaries, mode_title, rule_label, params_info, center_lap_time, out_path, ref_index=0):
    """Salveaza traseele si statisticile intr-un format comun citit de f1_viewer.py"""

    max_len = max(item["hist_len"] for item in summaries)
    labels = np.array([item["cfg"]["short"] for item in summaries])
    full_labels = np.array([item["cfg"]["label"] for item in summaries])
    visible_default = np.array([bool(item["cfg"].get("visible_default", True)) for item in summaries], dtype=bool)

    best_histories = np.vstack([pad_history(item["best_hist_padded"], max_len) for item in summaries])
    hist_means = np.vstack([pad_history(item["hist_mean"], max_len) for item in summaries])
    hist_lengths = np.array([item["hist_len"] for item in summaries], dtype=int)

    np.savez(
        out_path,
        mode_title=np.array(mode_title),
        rule_label=np.array(rule_label),
        params_info=np.array(params_info),
        labels=labels,
        full_labels=full_labels,
        visible_default=visible_default,
        ref_index=np.array(int(ref_index)),
        center_lap_time=np.array(float(center_lap_time)),
        paths=np.stack([item["best_run"]["sim_res"].path for item in summaries], axis=0),
        offsets=np.stack([item["best_run"]["sim_res"].offsets for item in summaries], axis=0),
        headings=np.stack([item["best_run"]["sim_res"].headings for item in summaries], axis=0),
        speeds=np.stack([item["best_run"]["sim_res"].speeds for item in summaries], axis=0),
        wheels=np.stack([item["best_run"]["sim_res"].wheels for item in summaries], axis=0),
        wheel_outside=np.stack([item["best_run"]["sim_res"].wheel_outside for item in summaries], axis=0),
        outside_count=np.stack([item["best_run"]["sim_res"].outside_count for item in summaries], axis=0),
        lap_times=np.array([item["best_run"]["lap_time"] for item in summaries], dtype=float),
        best_scores=np.array([item["best_run"]["best_score"] for item in summaries], dtype=float),
        penalties=np.array([item["best_run"]["penalty"] for item in summaries], dtype=float),
        violations=np.array([item["best_run"]["num_violations"] for item in summaries], dtype=int),
        gates_ok=np.array([item["best_run"]["gates_ok"] for item in summaries], dtype=bool),
        best_seeds=np.array([item["best_run"]["seed"] for item in summaries], dtype=int),
        score_means=np.array([item["score_mean"] for item in summaries], dtype=float),
        score_stds=np.array([item["score_std"] for item in summaries], dtype=float),
        lap_means=np.array([item["lap_mean"] for item in summaries], dtype=float),
        gen_means=np.array([item["gen_mean"] for item in summaries], dtype=float),
        max_gens=np.array([item["cfg"]["generations"] for item in summaries], dtype=int),
        valid_counts=np.array([item["valid_count"] for item in summaries], dtype=int),
        n_runs=np.array(int(summaries[0]["n_runs"])),
        best_histories=best_histories,
        hist_means=hist_means,
        hist_lengths=hist_lengths,
    )


def save_summary_csv(summaries, out_path):
    """Salveaza tabelul rezumativ cu statistici per configuratie"""

    fields = [
        "label",
        "pop_size",
        "f_weight",
        "cr",
        "max_generations",
        "n_runs",
        "score_mean",
        "score_std",
        "score_median",
        "score_min",
        "score_max",
        "lap_mean",
        "lap_std",
        "gen_mean",
        "gen_std",
        "evals_mean",
        "time_mean",
        "valid_count",
        "stopped_early_count",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            cfg = item["cfg"]
            writer.writerow(
                {
                    "label": cfg["label"],
                    "pop_size": cfg["pop_size"],
                    "f_weight": cfg["f_weight"],
                    "cr": cfg["cr"],
                    "max_generations": cfg["generations"],
                    "n_runs": item["n_runs"],
                    "score_mean": f"{item['score_mean']:.4f}",
                    "score_std": f"{item['score_std']:.4f}",
                    "score_median": f"{item['score_median']:.4f}",
                    "score_min": f"{item['score_min']:.4f}",
                    "score_max": f"{item['score_max']:.4f}",
                    "lap_mean": f"{item['lap_mean']:.4f}",
                    "lap_std": f"{item['lap_std']:.4f}",
                    "gen_mean": f"{item['gen_mean']:.2f}",
                    "gen_std": f"{item['gen_std']:.2f}",
                    "evals_mean": f"{item['evals_mean']:.1f}",
                    "time_mean": f"{item['time_mean']:.3f}",
                    "valid_count": item["valid_count"],
                    "stopped_early_count": item["stopped_early_count"],
                }
            )


def save_runs_csv(summaries, out_path):
    """Salveaza fiecare rulare individuala pentru analiza ulterioara"""

    fields = [
        "label",
        "seed",
        "pop_size",
        "f_weight",
        "cr",
        "max_generations",
        "generations_run",
        "stopped_early",
        "evals",
        "elapsed_s",
        "best_score",
        "lap_time",
        "penalty",
        "num_violations",
        "gates_ok",
        "valid",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in summaries:
            for r in item["runs"]:
                writer.writerow(
                    {
                        "label": r["label"],
                        "seed": r["seed"],
                        "pop_size": r["pop_size"],
                        "f_weight": r["f_weight"],
                        "cr": r["cr"],
                        "max_generations": r["max_generations"],
                        "generations_run": r["generations_run"],
                        "stopped_early": r["stopped_early"],
                        "evals": r["evals"],
                        "elapsed_s": f"{r['elapsed_s']:.4f}",
                        "best_score": f"{r['best_score']:.4f}",
                        "lap_time": f"{r['lap_time']:.4f}",
                        "penalty": f"{r['penalty']:.4f}",
                        "num_violations": r["num_violations"],
                        "gates_ok": r["gates_ok"],
                        "valid": r["valid"],
                    }
                )


def _plot_group(ax, items, title, show_ylabel=False):
    all_vals = []
    for item in items:
        gens = np.arange(len(item["hist_mean"]))
        mean_curve = item["hist_mean"]
        std_curve = item["hist_std"]
        ls = "--" if item["cfg"].get("is_default", False) else "-"

        line, = ax.plot(gens, mean_curve, linestyle=ls, linewidth=1.9, label=item["cfg"]["short"])
        color = line.get_color()
        ax.fill_between(gens, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.14)
        all_vals.append(mean_curve)

        if item["gen_mean"] < item["cfg"]["generations"] - 0.5:
            stop_g = min(int(round(item["gen_mean"])), len(mean_curve) - 1)
            ax.scatter([stop_g], [mean_curve[stop_g]], color=color, s=28, zorder=5)

    concat = np.concatenate(all_vals)
    y_low = max(18.0, float(np.min(concat)) - 0.5)
    y_high = min(48.0, max(y_low + 6.0, float(np.percentile(concat, 88)) + 1.5))
    ax.set_ylim(y_low, y_high)
    ax.set_title(title)
    ax.set_xlabel("generatie")
    if show_ylabel:
        ax.set_ylabel("scor fitness (timp + penalizare)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def plot_convergence_groups(summaries, rule_label, out_path):
    """Genereaza graficul de convergenta impartit pe efectul lui F, CR si NP"""

    f_items = [s for s in summaries if "F" in s["cfg"]["groups"]]
    cr_items = [s for s in summaries if "CR" in s["cfg"]["groups"]]
    np_items = [s for s in summaries if "NP" in s["cfg"]["groups"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    _plot_group(axes[0], f_items, "Efectul lui F (NP=40, CR=0.9)", show_ylabel=True)
    _plot_group(axes[1], cr_items, "Efectul lui CR (NP=40, F=0.5)")
    _plot_group(axes[2], np_items, "Efectul lui NP (F=0.5, CR=0.9)")

    fig.suptitle(f"Tuning DE/rand/1/bin ({rule_label}) - medie si +-1 std pe seed-uri")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def plot_comparison(summaries, rule_label, out_path):
    """Grafic comparativ cu scorul final (medie +/- std) si costul in evaluari"""

    ordered = sorted(summaries, key=lambda s: s["score_mean"])
    labels = [s["cfg"]["label"] for s in ordered]
    y_pos = np.arange(len(ordered))

    score_means = np.array([s["score_mean"] for s in ordered])
    score_stds = np.array([s["score_std"] for s in ordered])
    evals_k = np.array([s["evals_mean"] / 1000.0 for s in ordered])
    gens_mean = np.array([s["gen_mean"] for s in ordered])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    ax1.errorbar(
        score_means,
        y_pos,
        xerr=score_stds,
        fmt="o",
        color="#1e88e5",
        ecolor="#64b5f6",
        elinewidth=2.0,
        capsize=4,
    )
    for y, m, sd in zip(y_pos, score_means, score_stds):
        ax1.text(m + sd + 0.08, y, f"{m:.2f} +/- {sd:.2f}", va="center", fontsize=8)
    x_right = float(np.max(score_means + score_stds))
    x_left = float(np.min(score_means - score_stds))
    span = max(0.8, x_right - x_left)
    ax1.set_xlim(x_left - 0.15 * span, x_right + 0.45 * span)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("scor fitness final (medie +/- std)")
    ax1.set_title("Calitatea solutiei (mai mic e mai bun)")
    ax1.grid(True, axis="x", alpha=0.3)

    bars = ax2.barh(y_pos, evals_k, color="#26a69a", alpha=0.88)
    for bar, ev_k, g_m in zip(bars, evals_k, gens_mean):
        ax2.text(
            ev_k + max(0.15, float(np.max(evals_k)) * 0.02),
            bar.get_y() + bar.get_height() * 0.5,
            f"{ev_k:.1f}k ({g_m:.0f}g)",
            va="center",
            fontsize=8,
        )
    ax2.set_xlim(0.0, float(np.max(evals_k)) * 1.32)
    ax2.set_xlabel("evaluari fitness medii (mii)")
    ax2.set_title("Cost de calcul (generatii rulate)")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.suptitle(f"Comparatie configuratii DE ({rule_label})")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def plot_stop_comparison(stop_summaries, rule_label, out_path):
    """Compara rularea fara oprire timpurie cu stop_fn pe stagnare"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    all_vals = []
    for item in stop_summaries:
        gens = np.arange(len(item["hist_mean"]))
        mean_curve = item["hist_mean"]
        std_curve = item["hist_std"]
        line, = ax1.plot(gens, mean_curve, linewidth=2.0, label=item["cfg"]["short"])
        color = line.get_color()
        ax1.fill_between(gens, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.14)
        all_vals.append(mean_curve)

        if item["gen_mean"] < item["cfg"]["generations"] - 0.5:
            stop_g = min(int(round(item["gen_mean"])), len(mean_curve) - 1)
            ax1.scatter([stop_g], [mean_curve[stop_g]], color=color, s=42, zorder=5)

    concat = np.concatenate(all_vals)
    y_low = max(18.0, float(np.min(concat)) - 0.4)
    y_high = min(45.0, max(y_low + 4.0, float(np.percentile(concat, 85)) + 1.0))
    ax1.set_ylim(y_low, y_high)
    ax1.set_xlabel("generatie")
    ax1.set_ylabel("scor fitness")
    ax1.set_title("Convergenta (punct = oprire medie)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    labels = [s["cfg"]["short"] for s in stop_summaries]
    gen_means = [s["gen_mean"] for s in stop_summaries]
    gen_stds = [s["gen_std"] for s in stop_summaries]
    x_pos = np.arange(len(stop_summaries))

    bars = ax2.bar(x_pos, gen_means, yerr=gen_stds, capsize=4, color=["#5c6bc0", "#ffa726", "#26a69a"])
    top_gen = max(s["cfg"]["generations"] for s in stop_summaries)
    for bar, item in zip(bars, stop_summaries):
        txt = f"{item['gen_mean']:.0f} gen\n{item['score_mean']:.2f} s\n({item['time_mean']:.1f}s CPU)"
        ax2.text(
            bar.get_x() + bar.get_width() * 0.5,
            item["gen_mean"] + item["gen_std"] + top_gen * 0.03,
            txt,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0.0, top_gen * 1.32)
    ax2.set_ylabel("generatii rulate (medie +/- std)")
    ax2.set_title("Generatii economisite cu stop_fn")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Criteriu oprire pe stagnare ({rule_label}, NP=40, F=0.5, CR=0.9)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def print_summary_table(summaries, title):
    """Afiseaza in consola un tabel compact cu rezultatele"""

    print(f"\n{title}")
    header = f"{'Configuratie':<36} {'scor (med+/-std)':>18} {'min':>7} {'tur(s)':>7} {'gen':>8} {'valid':>6} {'t(s)':>6}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        label = s["cfg"]["label"]
        sc_txt = f"{s['score_mean']:.3f}+/-{s['score_std']:.3f}"
        gen_txt = f"{s['gen_mean']:.1f}"
        val_txt = f"{s['valid_count']}/{s['n_runs']}"
        print(
            f"{label:<36} {sc_txt:>18} {s['score_min']:>7.3f} {s['lap_mean']:>7.3f} "
            f"{gen_txt:>8} {val_txt:>6} {s['time_mean']:>6.2f}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Tuning parametri DE si oprire pe stagnare")
    parser.add_argument("--strict", action="store_true", help="Foloseste regula stricta (1 roata afara)")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS, help="Lista de seed-uri")
    parser.add_argument("--generations", type=int, default=None, help="Suprascrie numarul maxim de generatii")
    parser.add_argument("--use-stop", action="store_true", help="Activeaza stop_fn si in sweep-ul NP/F/CR")
    parser.add_argument("--patience", type=int, default=40, help="Generatii fara progres pentru stagnare")
    parser.add_argument("--min-delta", type=float, default=1e-3, help="Imbunatatire minima pentru a continua")
    parser.add_argument("--min-gens", type=int, default=60, help="Generatii minime inainte de verificare stagnare")
    parser.add_argument("--mean-gap", type=float, default=1e-3, help="Diferenta minima medie-best (colaps populatie)")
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

    configs = build_default_configs(generations_override=args.generations)
    seeds = args.seeds

    cache = {}
    summaries = []

    print(f"Tuning DE ({rule_label}), {len(configs)} configuratii x {len(seeds)} seed-uri {seeds}")
    t_total = time.perf_counter()

    for idx_cfg, cfg in enumerate(configs, start=1):
        min_gens = min(args.min_gens, max(1, cfg["generations"] // 2))
        stop_cfg = None
        stop_fn = None
        if args.use_stop:
            stop_cfg = (args.patience, args.min_delta, min_gens, args.mean_gap)
            stop_fn = make_stagnation_stopper(
                patience=args.patience,
                min_delta=args.min_delta,
                min_generations=min_gens,
                mean_gap_tol=args.mean_gap,
            )

        print(f"\n[{idx_cfg}/{len(configs)}] {cfg['label']}")
        runs = []
        for seed in seeds:
            run = run_single(evaluator, cfg, seed, stop_fn=stop_fn)
            runs.append(run)
            flag = " [stop]" if run["stopped_early"] else ""
            print(
                f"    seed {seed:3d}: scor={run['best_score']:.3f}, tur={run['lap_time']:.3f}s, "
                f"gen={run['generations_run']}/{cfg['generations']}{flag}, t={run['elapsed_s']:.1f}s"
            )

        item = summarize_runs(cfg, runs)
        summaries.append(item)

        key = (cfg["pop_size"], cfg["f_weight"], cfg["cr"], cfg["generations"], stop_cfg)
        cache[key] = runs

        print(
            f"  -> medie={item['score_mean']:.3f} +/- {item['score_std']:.3f}, "
            f"min={item['score_min']:.3f}, gen={item['gen_mean']:.1f}, valid={item['valid_count']}/{item['n_runs']}"
        )

    print_summary_table(summaries, f"Rezumat tuning ({rule_label})")

    # comparatie dedicata pentru criteriul de oprire pe stagnare
    g_ref = 250 if args.generations is None else args.generations
    min_gens_ref = min(args.min_gens, max(1, g_ref // 2))
    stop_modes = [
        ("fara stop_fn", "fara oprire", None),
        (
            f"stop_fn (patience=25, d={args.min_delta})",
            "patience=25",
            (25, args.min_delta, min_gens_ref, args.mean_gap),
        ),
        (
            f"stop_fn (patience={args.patience}, d={args.min_delta})",
            f"patience={args.patience}",
            (args.patience, args.min_delta, min_gens_ref, args.mean_gap),
        ),
    ]

    stop_summaries = []
    print("\nEvaluare oprire pe stagnare (NP=40, F=0.5, CR=0.9):")
    for label, short, sc in stop_modes:
        cfg_s = {
            "label": label,
            "short": short,
            "pop_size": 40,
            "f_weight": 0.5,
            "cr": 0.9,
            "generations": g_ref,
        }
        key = (40, 0.5, 0.9, g_ref, sc)
        if key in cache:
            runs = cache[key]
        else:
            s_fn = None if sc is None else make_stagnation_stopper(*sc)
            runs = []
            for seed in seeds:
                run = run_single(evaluator, cfg_s, seed, stop_fn=s_fn)
                runs.append(run)
            cache[key] = runs

        item = summarize_runs(cfg_s, runs)
        stop_summaries.append(item)
        saved_pct = 100.0 * (1.0 - item["gen_mean"] / max(g_ref, 1))
        print(
            f"  {short:<16} -> medie={item['score_mean']:.3f}, "
            f"gen={item['gen_mean']:.1f}/{g_ref} (economie {saved_pct:.1f}%), "
            f"opriri_timpurii={item['stopped_early_count']}/{len(seeds)}, "
            f"timp={item['time_mean']:.2f}s"
        )

    summary_csv = os.path.join(args.out_dir, f"de_tuning_summary{suffix}.csv")
    runs_csv = os.path.join(args.out_dir, f"de_tuning_runs{suffix}.csv")
    conv_png = os.path.join(args.out_dir, f"de_tuning_convergence{suffix}.png")
    comp_png = os.path.join(args.out_dir, f"de_tuning_comparison{suffix}.png")
    stop_png = os.path.join(args.out_dir, f"de_tuning_stop_demo{suffix}.png")
    compare_npz = os.path.join(args.out_dir, f"f1_tuning_compare{suffix}.npz")

    params_info = f"{len(seeds)} seed-uri {seeds}, stop_fn={f'p={args.patience}' if args.use_stop else 'nu'}"
    save_summary_csv(summaries, summary_csv)
    save_runs_csv(summaries, runs_csv)
    save_compare_npz(
        summaries=summaries,
        mode_title="Comparatie tuning DE",
        rule_label=rule_label,
        params_info=params_info,
        center_lap_time=center_sim.lap_time,
        out_path=compare_npz,
        ref_index=0,
    )
    plot_convergence_groups(summaries, rule_label, conv_png)
    plot_comparison(summaries, rule_label, comp_png)
    plot_stop_comparison(stop_summaries, rule_label, stop_png)

    elapsed_total = time.perf_counter() - t_total
    print(f"\nGata in {elapsed_total:.1f} s. Fisiere salvate in {args.out_dir}/:")
    for path in (summary_csv, runs_csv, compare_npz, conv_png, comp_png, stop_png):
        print(f"  - {path}")

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
