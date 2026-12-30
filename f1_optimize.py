import os
import time
import numpy as np
import matplotlib.pyplot as plt

from de_algorithm import de_rand_1_bin
from f1_track import build_f1_track
from f1_simulation import F1LapEvaluator

RESULTS_DIR = "results"
BEST_LAP_FILE = os.path.join(RESULTS_DIR, "f1_best_lap.npz")


def run_optimization(
    track,
    strict_all_inside=False,
    num_nodes=20,
    pop_size=40,
    f_weight=0.5,
    cr=0.9,
    generations=250,
    seed=42,
    verbose=True,
):
    """Ruleaza evolutia diferentiala pe circuit si returneaza rezultatul complet"""

    evaluator = F1LapEvaluator(
        track,
        num_nodes=num_nodes,
        strict_all_inside=strict_all_inside,
    )

    label = "strict" if strict_all_inside else "regula F1"

    def log_progress(gen, best_score, mean_score):
        if verbose and (gen % 50 == 0 or gen == generations):
            print(f"  [{label}] gen {gen:3d}: best={best_score:.3f}, mean={mean_score:.3f}")

    de_res = de_rand_1_bin(
        fitness_fn=evaluator.fitness,
        bounds=evaluator.get_bounds(),
        pop_size=pop_size,
        f_weight=f_weight,
        cr=cr,
        generations=generations,
        seed=seed,
        on_generation=log_progress,
    )

    sim_res = evaluator.simulate(de_res.best_x)
    return de_res, sim_res


def save_convergence_plot(de_f1, de_strict, out_path):
    """Salveaza graficul de convergenta cu cel mai bun scor si media populatiei"""

    gens_f1 = np.arange(len(de_f1.best_history))
    gens_st = np.arange(len(de_strict.best_history))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    ax1.plot(gens_f1, de_f1.best_history, color="#00c853", linewidth=2.0, label="cel mai bun")
    ax1.plot(gens_f1, de_f1.mean_history, color="#ffab00", linewidth=1.3, alpha=0.85, label="media populatiei")
    ax1.set_title("Regula reala F1 (4 roti afara)")
    ax1.set_xlabel("generatie")
    ax1.set_ylabel("scor fitness (timp + penalizare)")
    ax1.set_ylim(22.0, 60.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(gens_st, de_strict.best_history, color="#2979ff", linewidth=2.0, label="cel mai bun")
    ax2.plot(gens_st, de_strict.mean_history, color="#ffab00", linewidth=1.3, alpha=0.85, label="media populatiei")
    ax2.set_title("Regula stricta (1 roata afara)")
    ax2.set_xlabel("generatie")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Convergenta algoritmului de evolutie diferentiala")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def save_racing_line_plot(track, sim_f1, sim_strict, out_path):
    """Salveaza harta cu traseul optim pe regula F1 fata de regula stricta"""

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#2b2d30")
    ax.set_facecolor("#2b2d30")

    left = np.vstack([track.left_border, track.left_border[0]])
    right = np.vstack([track.right_border, track.right_border[0]])
    f1_line = np.vstack([sim_f1.path, sim_f1.path[0]])
    st_line = np.vstack([sim_strict.path, sim_strict.path[0]])

    # asfalt si marginile albe ale pistei
    ax.fill(right[:, 0], right[:, 1], color="#4a4e54", edgecolor="none", zorder=1)
    ax.fill(left[:, 0], left[:, 1], color="#2b2d30", edgecolor="none", zorder=1)
    ax.plot(left[:, 0], left[:, 1], color="white", linewidth=1.5, zorder=2)
    ax.plot(right[:, 0], right[:, 1], color="white", linewidth=1.5, zorder=2)

    ax.plot(
        st_line[:, 0],
        st_line[:, 1],
        color="#4fc3f7",
        linestyle="--",
        linewidth=1.5,
        zorder=3,
        label=f"strict ({sim_strict.lap_time:.3f} s)",
    )
    ax.plot(
        f1_line[:, 0],
        f1_line[:, 1],
        color="#00e676",
        linewidth=2.0,
        zorder=4,
        label=f"regula F1 ({sim_f1.lap_time:.3f} s)",
    )

    # evidentiem punctele legale in care 1 pana la 3 roti sunt peste linia alba
    edge_mask = (sim_f1.outside_count > 0) & (sim_f1.outside_count < 4)
    if np.any(edge_mask):
        ax.scatter(
            sim_f1.path[edge_mask, 0],
            sim_f1.path[edge_mask, 1],
            color="#ffca28",
            s=12,
            zorder=5,
            label="1..3 roti afara (legal)",
        )

    ax.set_aspect("equal")
    ax.set_ylim(-95, 128)
    ax.set_title("Traseul optim: regula F1 vs regula stricta", color="white")
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")
    ax.tick_params(colors="white")
    ax.legend(loc="upper center", ncol=3, facecolor="#36393f", edgecolor="#555a60", labelcolor="white")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def save_results(de_f1, sim_f1, de_strict, sim_strict, center_time):
    """Salveaza cel mai bun tur si istoricul intr un fisier npz pentru viewer"""

    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(
        BEST_LAP_FILE,
        best_x=de_f1.best_x,
        path=sim_f1.path,
        offsets=sim_f1.offsets,
        headings=sim_f1.headings,
        speeds=sim_f1.speeds,
        wheels=sim_f1.wheels,
        wheel_outside=sim_f1.wheel_outside,
        outside_count=sim_f1.outside_count,
        violation_mask=sim_f1.violation_mask,
        lap_time=sim_f1.lap_time,
        strict_best_x=de_strict.best_x,
        strict_path=sim_strict.path,
        strict_lap_time=sim_strict.lap_time,
        center_lap_time=center_time,
        best_history=np.array(de_f1.best_history),
        mean_history=np.array(de_f1.mean_history),
        strict_best_history=np.array(de_strict.best_history),
        strict_mean_history=np.array(de_strict.mean_history),
    )


if __name__ == "__main__":
    track = build_f1_track()
    center_sim = F1LapEvaluator(track, num_nodes=20).simulate(np.zeros(20))

    print("Rulare optimizare DE...")
    t0 = time.perf_counter()
    de_f1, sim_f1 = run_optimization(track, strict_all_inside=False)
    de_strict, sim_strict = run_optimization(track, strict_all_inside=True)
    elapsed = time.perf_counter() - t0

    save_results(de_f1, sim_f1, de_strict, sim_strict, center_sim.lap_time)
    save_convergence_plot(de_f1, de_strict, os.path.join(RESULTS_DIR, "f1_convergence.png"))
    save_racing_line_plot(track, sim_f1, sim_strict, os.path.join(RESULTS_DIR, "f1_racing_line.png"))

    edge_pts = int(np.sum((sim_f1.outside_count > 0) & (sim_f1.outside_count < 4)))
    print(f"\nRezultate (timp rulare {elapsed:.1f} s):")
    print(f"  centru:    timp={center_sim.lap_time:.3f} s")
    print(
        f"  regula F1: timp={sim_f1.lap_time:.3f} s, "
        f"castig={center_sim.lap_time - sim_f1.lap_time:+.3f} s, "
        f"violari={sim_f1.num_violations}, "
        f"max_roti_afara={int(sim_f1.outside_count.max())}, "
        f"puncte_pe_limita={edge_pts}/400"
    )
    print(
        f"  strict:    timp={sim_strict.lap_time:.3f} s, "
        f"castig={center_sim.lap_time - sim_strict.lap_time:+.3f} s, "
        f"violari={sim_strict.num_violations}, "
        f"max_roti_afara={int(sim_strict.outside_count.max())}"
    )
    print(f"  diferenta (strict minus F1): {sim_strict.lap_time - sim_f1.lap_time:+.3f} s")
    print(f"  fisiere salvate in {RESULTS_DIR}/")

    plt.show()