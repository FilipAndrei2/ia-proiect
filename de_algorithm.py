from dataclasses import dataclass
import numpy as np


@dataclass
class DEResult:
    best_x: np.ndarray
    best_score: float
    best_history: list
    mean_history: list
    generations_run: int


def de_rand_1_bin(
    fitness_fn,
    bounds,
    pop_size=40,
    f_weight=0.8,
    cr=0.9,
    generations=200,
    seed=42,
    on_generation=None,
    stop_fn=None,
):
    """Evolutie diferentiala standard (DE/rand/1/bin) pentru minimizare"""

    if pop_size < 4:
        raise ValueError("pop_size trebuie sa fie >= 4 (pentru i, r1, r2, r3 distincti)")

    if not (0.0 < f_weight <= 2.0):
        raise ValueError("f_weight (F) trebuie sa fie in intervalul (0, 2]")

    if not (0.0 <= cr <= 1.0):
        raise ValueError("cr (CR) trebuie sa fie in intervalul [0, 1]")

    if generations < 0:
        raise ValueError("generations trebuie sa fie >= 0")

    if len(bounds) == 0:
        raise ValueError("bounds nu poate fi gol")

    # limitele domeniului pentru fiecare coordonata
    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)

    if np.any(low >= high):
        raise ValueError("fiecare limita trebuie sa respecte low < high")

    rng = np.random.default_rng(seed)
    dim = len(bounds)

    # 1. initializare uniforma a populatiei in [low, high]
    pop = rng.uniform(low, high, size=(pop_size, dim))
    scores = np.array([float(fitness_fn(ind)) for ind in pop], dtype=float)

    best_idx = int(np.argmin(scores))
    best_x = pop[best_idx].copy()
    best_score = float(scores[best_idx])

    best_history = [best_score]
    mean_history = [float(np.mean(scores))]
    generations_run = 0

    # 2. bucla de evolutie: mutatie, incrucisare, selectie
    for gen in range(1, generations + 1):
        new_pop = pop.copy()
        new_scores = scores.copy()

        for i in range(pop_size):
            # alegem 3 indivizi distincti intre ei si diferiti de i
            pool = [idx for idx in range(pop_size) if idx != i]
            r1, r2, r3 = rng.choice(pool, size=3, replace=False)

            # mutatie rand/1 si limitare in domeniu
            mutant = pop[r1] + f_weight * (pop[r2] - pop[r3])
            mutant = np.clip(mutant, low, high)

            # incrucisare binomiala (cel putin o gena k vine din mutant)
            cross_mask = rng.random(dim) < cr
            k = int(rng.integers(dim))
            cross_mask[k] = True
            trial = np.where(cross_mask, mutant, pop[i])

            # selectie pentru minimizare
            trial_score = float(fitness_fn(trial))
            if trial_score <= scores[i]:
                new_pop[i] = trial
                new_scores[i] = trial_score

        pop = new_pop
        scores = new_scores
        generations_run = gen

        gen_best_idx = int(np.argmin(scores))
        if scores[gen_best_idx] < best_score:
            best_score = float(scores[gen_best_idx])
            best_x = pop[gen_best_idx].copy()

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