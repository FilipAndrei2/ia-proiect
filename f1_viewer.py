import argparse
from dataclasses import dataclass
import os
import numpy as np
import pygame

from f1_track import build_f1_track
from f1_simulation import F1LapEvaluator

RESULTS_DIR = "results"
BEST_LAP_FILE = os.path.join(RESULTS_DIR, "f1_best_lap.npz")
VARIANTS_FILE = os.path.join(RESULTS_DIR, "f1_variants_compare.npz")
VARIANTS_STRICT_FILE = os.path.join(RESULTS_DIR, "f1_variants_compare_strict.npz")
TUNING_FILE = os.path.join(RESULTS_DIR, "f1_tuning_compare.npz")
TUNING_STRICT_FILE = os.path.join(RESULTS_DIR, "f1_tuning_compare_strict.npz")

WIN_W, WIN_H = 1380, 780
PANEL_W = 420
VIEW_W = WIN_W - PANEL_W
HINT_H = 36
VIEW_H = WIN_H - HINT_H

BG_COLOR = (38, 41, 45)
PANEL_BG = (30, 33, 37)
CARD_BG = (42, 46, 52)
CARD_ACTIVE = (54, 62, 74)
BORDER_COLOR = (68, 73, 82)
ASPHALT_COLOR = (74, 78, 84)
WHITE = (245, 245, 245)
LINE_COLOR = (0, 210, 115)
STRICT_COLOR = (79, 195, 247)
YELLOW = (255, 202, 40)
RED = (255, 70, 70)
ORANGE = (255, 112, 67)
TEXT_MUTED = (182, 188, 198)
TEXT_DIM = (128, 134, 145)

SERIES_COLORS = [
    (0, 230, 118),
    (79, 195, 247),
    (255, 202, 40),
    (255, 112, 67),
    (186, 104, 200),
    (240, 98, 146),
    (129, 199, 132),
    (255, 241, 118),
]

DATASET_SLOTS = [
    ("lap", "Clasic", BEST_LAP_FILE),
    ("variants", "Variante", VARIANTS_FILE),
    ("variants-strict", "Var-S", VARIANTS_STRICT_FILE),
    ("tuning", "Tuning", TUNING_FILE),
    ("tuning-strict", "Tun-S", TUNING_STRICT_FILE),
]


@dataclass
class SeriesEntry:
    label: str
    full_label: str
    color: tuple
    path: np.ndarray
    offsets: np.ndarray
    headings: np.ndarray
    speeds: np.ndarray
    wheels: np.ndarray
    wheel_outside: np.ndarray
    outside_count: np.ndarray
    cum_t: np.ndarray
    total_t: float
    lap_time: float
    best_score: float
    penalty: float
    violations: int
    gates_ok: bool
    best_seed: int
    score_mean: float
    score_std: float
    gen_mean: float
    max_gen: int
    valid_count: int
    n_runs: int
    best_history: np.ndarray
    mean_history: np.ndarray
    visible_default: bool


@dataclass
class CompareDataset:
    source_path: str
    mode_key: str
    mode_title: str
    rule_label: str
    params_info: str
    center_lap_time: float
    ref_index: int
    entries: list


def compute_cumulative_times(path, speeds):
    """Calculeaza timpul cumulat pe fiecare segment din viteza medie"""

    next_p = np.roll(path, -1, axis=0)
    seg_len = np.hypot(next_p[:, 0] - path[:, 0], next_p[:, 1] - path[:, 1])
    v_avg = 0.5 * (speeds + np.roll(speeds, -1))
    cum_t = np.concatenate([[0.0], np.cumsum(seg_len / np.maximum(v_avg, 1e-6))])
    return cum_t, float(cum_t[-1])


def rect_corners(center, heading, length, width):
    """Returneaza colturile unui dreptunghi rotit in metri"""

    c, s = np.cos(heading), np.sin(heading)
    fwd = np.array([c, s]) * (length * 0.5)
    left = np.array([-s, c]) * (width * 0.5)
    return [center + fwd + left, center + fwd - left, center - fwd - left, center - fwd + left]


def fit_camera(track):
    """Calculeaza centrul si scara ca tot circuitul sa incapa in zona pistei"""

    pts = np.vstack([track.left_border, track.right_border])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = min((VIEW_W - 64) / (hi[0] - lo[0]), (VIEW_H - 120) / (hi[1] - lo[1]))
    return float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1])), float(scale)


def world_to_screen(pts, cam_x, cam_y, scale):
    """Converteste metri (y in sus) in pixeli (y in jos) in viewportul pistei"""

    arr = np.asarray(pts, dtype=float)
    sx = VIEW_W * 0.5 + (arr[..., 0] - cam_x) * scale
    sy = VIEW_H * 0.5 - (arr[..., 1] - cam_y) * scale
    return np.stack([sx, sy], axis=-1)


def _detect_mode_key(path):
    norm = os.path.abspath(path)
    for key, _, candidate in DATASET_SLOTS:
        if os.path.abspath(candidate) == norm:
            return key
    return "custom"


def _load_classic_npz(data, path, track):
    """Adapteaza fisierul f1_best_lap.npz in structura comuna de comparatie"""

    center_time = float(data["center_lap_time"]) if "center_lap_time" in data else 0.0
    entries = []

    f1_best_hist = np.asarray(data["best_history"], dtype=float) if "best_history" in data else np.array([float(data["lap_time"])])
    st_best_hist = np.asarray(data["strict_best_history"], dtype=float) if "strict_best_history" in data else np.array([float(data["strict_lap_time"])])

    if "best_x" in data:
        ev_f1 = F1LapEvaluator(track, num_nodes=len(data["best_x"]), strict_all_inside=False)
        sim_f1 = ev_f1.simulate(data["best_x"])
        f1_path, f1_offsets, f1_headings = sim_f1.path, sim_f1.offsets, sim_f1.headings
        f1_speeds, f1_wheels = sim_f1.speeds, sim_f1.wheels
        f1_w_out, f1_out_cnt = sim_f1.wheel_outside, sim_f1.outside_count
        f1_lap, f1_score, f1_pen = sim_f1.lap_time, sim_f1.score, sim_f1.penalty
        f1_viol, f1_gates = sim_f1.num_violations, sim_f1.gates_ok
    else:
        f1_path = np.asarray(data["path"], dtype=float)
        f1_offsets = np.asarray(data["offsets"], dtype=float)
        f1_headings = np.asarray(data["headings"], dtype=float)
        f1_speeds = np.asarray(data["speeds"], dtype=float)
        f1_wheels = np.asarray(data["wheels"], dtype=float)
        f1_w_out = np.asarray(data["wheel_outside"], dtype=bool)
        f1_out_cnt = np.asarray(data["outside_count"], dtype=int)
        f1_lap = float(data["lap_time"])
        f1_score, f1_pen = f1_lap, 0.0
        f1_viol = int(np.sum(data["violation_mask"])) if "violation_mask" in data else 0
        f1_gates = True

    cum_t, total_t = compute_cumulative_times(f1_path, f1_speeds)
    entries.append(
        SeriesEntry(
            label="Regula F1",
            full_label="Regula reala F1 (4 roti afara)",
            color=LINE_COLOR,
            path=f1_path,
            offsets=f1_offsets,
            headings=f1_headings,
            speeds=f1_speeds,
            wheels=f1_wheels,
            wheel_outside=f1_w_out,
            outside_count=f1_out_cnt,
            cum_t=cum_t,
            total_t=total_t,
            lap_time=float(f1_lap),
            best_score=float(f1_score),
            penalty=float(f1_pen),
            violations=int(f1_viol),
            gates_ok=bool(f1_gates),
            best_seed=42,
            score_mean=float(f1_score),
            score_std=0.0,
            gen_mean=float(max(0, len(f1_best_hist) - 1)),
            max_gen=int(max(0, len(f1_best_hist) - 1)),
            valid_count=1 if (f1_viol == 0 and f1_gates) else 0,
            n_runs=1,
            best_history=f1_best_hist,
            mean_history=f1_best_hist,
            visible_default=True,
        )
    )

    if "strict_best_x" in data:
        ev_st = F1LapEvaluator(track, num_nodes=len(data["strict_best_x"]), strict_all_inside=True)
        sim_st = ev_st.simulate(data["strict_best_x"])
        cum_st, total_st = compute_cumulative_times(sim_st.path, sim_st.speeds)
        entries.append(
            SeriesEntry(
                label="Strict",
                full_label="Regula stricta (1 roata afara)",
                color=STRICT_COLOR,
                path=sim_st.path,
                offsets=sim_st.offsets,
                headings=sim_st.headings,
                speeds=sim_st.speeds,
                wheels=sim_st.wheels,
                wheel_outside=sim_st.wheel_outside,
                outside_count=sim_st.outside_count,
                cum_t=cum_st,
                total_t=total_st,
                lap_time=float(sim_st.lap_time),
                best_score=float(sim_st.score),
                penalty=float(sim_st.penalty),
                violations=int(sim_st.num_violations),
                gates_ok=bool(sim_st.gates_ok),
                best_seed=42,
                score_mean=float(sim_st.score),
                score_std=0.0,
                gen_mean=float(max(0, len(st_best_hist) - 1)),
                max_gen=int(max(0, len(st_best_hist) - 1)),
                valid_count=1 if (sim_st.num_violations == 0 and sim_st.gates_ok) else 0,
                n_runs=1,
                best_history=st_best_hist,
                mean_history=st_best_hist,
                visible_default=True,
            )
        )

    return CompareDataset(
        source_path=path,
        mode_key=_detect_mode_key(path),
        mode_title="Tur optim: F1 vs strict",
        rule_label="F1 vs strict",
        params_info="de_rand_1_bin, f1_best_lap.npz",
        center_lap_time=center_time,
        ref_index=0,
        entries=entries,
    )


def load_dataset(path, track):
    """Incarca un fisier npz de comparatie sau fisierul clasic f1_best_lap.npz"""

    if not os.path.exists(path):
        raise FileNotFoundError(f"Nu exista fisierul {path}")

    with np.load(path, allow_pickle=False) as data:
        if "labels" not in data:
            return _load_classic_npz(data, path, track)

        labels = [str(x) for x in data["labels"]]
        full_labels = [str(x) for x in data["full_labels"]] if "full_labels" in data else labels
        vis_def = [bool(x) for x in data["visible_default"]] if "visible_default" in data else [True] * len(labels)
        hist_lengths = (
            data["hist_lengths"]
            if "hist_lengths" in data
            else np.full(len(labels), data["best_histories"].shape[1], dtype=int)
        )
        n_runs = int(data["n_runs"]) if "n_runs" in data else 1

        entries = []
        for k in range(len(labels)):
            path_k = np.asarray(data["paths"][k], dtype=float)
            speeds_k = np.asarray(data["speeds"][k], dtype=float)
            cum_t, total_t = compute_cumulative_times(path_k, speeds_k)
            hlen = max(1, int(hist_lengths[k]))

            entries.append(
                SeriesEntry(
                    label=labels[k],
                    full_label=full_labels[k],
                    color=SERIES_COLORS[k % len(SERIES_COLORS)],
                    path=path_k,
                    offsets=np.asarray(data["offsets"][k], dtype=float),
                    headings=np.asarray(data["headings"][k], dtype=float),
                    speeds=speeds_k,
                    wheels=np.asarray(data["wheels"][k], dtype=float),
                    wheel_outside=np.asarray(data["wheel_outside"][k], dtype=bool),
                    outside_count=np.asarray(data["outside_count"][k], dtype=int),
                    cum_t=cum_t,
                    total_t=total_t,
                    lap_time=float(data["lap_times"][k]),
                    best_score=float(data["best_scores"][k]),
                    penalty=float(data["penalties"][k]) if "penalties" in data else 0.0,
                    violations=int(data["violations"][k]),
                    gates_ok=bool(data["gates_ok"][k]) if "gates_ok" in data else True,
                    best_seed=int(data["best_seeds"][k]) if "best_seeds" in data else 0,
                    score_mean=float(data["score_means"][k]),
                    score_std=float(data["score_stds"][k]),
                    gen_mean=float(data["gen_means"][k]) if "gen_means" in data else float(hlen - 1),
                    max_gen=int(data["max_gens"][k]) if "max_gens" in data else hlen - 1,
                    valid_count=int(data["valid_counts"][k]) if "valid_counts" in data else 0,
                    n_runs=n_runs,
                    best_history=np.asarray(data["best_histories"][k, :hlen], dtype=float),
                    mean_history=np.asarray(data["hist_means"][k, :hlen], dtype=float),
                    visible_default=vis_def[k],
                )
            )

        ref_idx = int(data["ref_index"]) if "ref_index" in data else 0
        ref_idx = max(0, min(ref_idx, len(entries) - 1))

        return CompareDataset(
            source_path=path,
            mode_key=_detect_mode_key(path),
            mode_title=str(data["mode_title"]),
            rule_label=str(data["rule_label"]),
            params_info=str(data["params_info"]),
            center_lap_time=float(data["center_lap_time"]),
            ref_index=ref_idx,
            entries=entries,
        )


def resolve_initial_path(mode="auto", file_path=None, strict=False):
    """Alege fisierul npz de deschis in functie de argumentele primite"""

    if file_path is not None:
        return file_path

    if mode == "lap":
        return BEST_LAP_FILE
    if mode == "variants":
        return VARIANTS_STRICT_FILE if strict else VARIANTS_FILE
    if mode == "tuning":
        return TUNING_STRICT_FILE if strict else TUNING_FILE

    order = [VARIANTS_FILE, BEST_LAP_FILE, TUNING_FILE, VARIANTS_STRICT_FILE, TUNING_STRICT_FILE]
    for candidate in order:
        if os.path.exists(candidate):
            return candidate

    return BEST_LAP_FILE


def get_idx_at_time(entry, sim_time, sync_mode):
    """Returneaza indexul pe circuit pentru o masina la timestampul dat"""

    n_pts = len(entry.path)
    if entry.total_t <= 1e-6:
        return 0
    if sync_mode:
        t_val = min(max(sim_time, 0.0), entry.total_t)
    else:
        t_val = sim_time % entry.total_t
    return int(np.clip(np.searchsorted(entry.cum_t, t_val, side="right") - 1, 0, n_pts - 1))


def compute_diff_stats(active, ref):
    """Calculeaza abaterea laterala si diferenta de viteza fata de referinta"""

    lat_diff = active.offsets - ref.offsets
    spd_diff_kmh = (active.speeds - ref.speeds) * 3.6
    abs_lat = np.abs(lat_diff)
    max_idx = int(np.argmax(abs_lat))
    return {
        "lat_diff": lat_diff,
        "spd_diff_kmh": spd_diff_kmh,
        "max_idx": max_idx,
        "max_lat": float(abs_lat[max_idx]),
        "mean_lat": float(np.mean(abs_lat)),
    }


def _truncate_text(text, max_chars):
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 2] + ".."


def draw_track_and_lines(
    screen,
    track,
    dataset,
    visible,
    active_idx,
    ref_idx,
    show_diff,
    cam_x,
    cam_y,
    scale,
    tiny_font,
):
    """Deseneaza pista, traseele variantelor si liniile de diferenta"""

    left = world_to_screen(track.left_border, cam_x, cam_y, scale).tolist()
    right = world_to_screen(track.right_border, cam_x, cam_y, scale).tolist()
    n = len(left)

    for i in range(n):
        j = (i + 1) % n
        pygame.draw.polygon(screen, ASPHALT_COLOR, [left[i], left[j], right[j], right[i]])

    pygame.draw.lines(screen, WHITE, True, left, 2)
    pygame.draw.lines(screen, WHITE, True, right, 2)

    s0 = int(track.gate_indices[0])
    pygame.draw.line(screen, LINE_COLOR, left[s0], right[s0], 3)

    for k, entry in enumerate(dataset.entries):
        if not visible[k] or k == active_idx:
            continue
        pts = world_to_screen(entry.path, cam_x, cam_y, scale).tolist()
        width = 2 if k == ref_idx else 1
        pygame.draw.lines(screen, entry.color, True, pts, width)

    active = dataset.entries[active_idx]
    ref = dataset.entries[ref_idx]

    if show_diff and active_idx != ref_idx:
        stats = compute_diff_stats(active, ref)
        lat_diff = stats["lat_diff"]
        spd_diff = stats["spd_diff_kmh"]
        act_pts = world_to_screen(active.path, cam_x, cam_y, scale)
        ref_pts = world_to_screen(ref.path, cam_x, cam_y, scale)

        for i in range(0, len(active.path), 4):
            if abs(lat_diff[i]) < 0.30:
                continue
            seg_color = LINE_COLOR if spd_diff[i] >= 0.0 else ORANGE
            pygame.draw.line(screen, seg_color, ref_pts[i].tolist(), act_pts[i].tolist(), 2)

        m_idx = stats["max_idx"]
        m_pt = act_pts[m_idx].astype(int).tolist()
        pygame.draw.circle(screen, WHITE, m_pt, 7, 2)
        pygame.draw.line(screen, WHITE, ref_pts[m_idx].tolist(), act_pts[m_idx].tolist(), 2)
        tag = tiny_font.render(f"max {stats['max_lat']:.2f}m", True, WHITE)
        screen.blit(tag, (m_pt[0] + 10, m_pt[1] - 8))

    act_screen = world_to_screen(active.path, cam_x, cam_y, scale).tolist()
    pygame.draw.lines(screen, active.color, True, act_screen, 3)


def draw_ghost_car(screen, entry, idx, num_label, finished, gap_s, cam_x, cam_y, scale, tiny_font):
    """Deseneaza o masina fantoma pentru comparatie simultana pe circuit"""

    center = entry.path[idx]
    heading = float(entry.headings[idx])
    body = world_to_screen(rect_corners(center, heading, 4.0, 1.35), cam_x, cam_y, scale)

    fill_col = (
        int(entry.color[0] * 0.45),
        int(entry.color[1] * 0.45),
        int(entry.color[2] * 0.45),
    )
    pygame.draw.polygon(screen, fill_col, body.tolist())
    pygame.draw.lines(screen, entry.color, True, body.tolist(), 2)

    nose = center + np.array([np.cos(heading), np.sin(heading)]) * 1.8
    nose_pt = world_to_screen(nose, cam_x, cam_y, scale).astype(int).tolist()
    pygame.draw.circle(screen, entry.color, nose_pt, max(2, int(0.22 * scale)))

    c_pt = world_to_screen(center, cam_x, cam_y, scale).astype(int)
    text = f"{num_label}" if not finished else f"{num_label} FIN"
    if finished and abs(gap_s) >= 0.01:
        text = f"{num_label} {gap_s:+.2f}s"
    surf = tiny_font.render(text, True, entry.color)
    screen.blit(surf, (c_pt[0] - surf.get_width() // 2, c_pt[1] - 20))


def draw_active_car(screen, entry, idx, cam_x, cam_y, scale):
    """Deseneaza masina variantei active si rotile colorate fata de linia alba"""

    center = entry.path[idx]
    heading = float(entry.headings[idx])
    wheels = entry.wheels[idx]
    wheel_outside = entry.wheel_outside[idx]
    outside_count = int(entry.outside_count[idx])

    body = world_to_screen(rect_corners(center, heading, 4.3, 1.35), cam_x, cam_y, scale)
    fill_col = (
        int(entry.color[0] * 0.78),
        int(entry.color[1] * 0.78),
        int(entry.color[2] * 0.78),
    )
    pygame.draw.polygon(screen, fill_col, body.tolist())
    pygame.draw.lines(screen, WHITE, True, body.tolist(), 2)

    nose = center + np.array([np.cos(heading), np.sin(heading)]) * 1.95
    pygame.draw.circle(
        screen,
        WHITE,
        world_to_screen(nose, cam_x, cam_y, scale).astype(int).tolist(),
        max(2, int(0.26 * scale)),
    )

    for w in range(4):
        color = LINE_COLOR if not wheel_outside[w] else (RED if outside_count == 4 else YELLOW)
        if scale >= 6.5:
            tire = world_to_screen(rect_corners(wheels[w], heading, 0.85, 0.45), cam_x, cam_y, scale)
            pygame.draw.polygon(screen, color, tire.tolist())
        else:
            pt = world_to_screen(wheels[w], cam_x, cam_y, scale).astype(int).tolist()
            pygame.draw.circle(screen, color, pt, 3)


def _draw_mini_convergence(screen, rect, dataset, visible, active_idx, use_mean, tiny_font):
    plot_r = pygame.Rect(rect.x + 42, rect.y + 18, rect.w - 54, rect.h - 42)
    pygame.draw.rect(screen, (24, 27, 31), plot_r)
    pygame.draw.rect(screen, BORDER_COLOR, plot_r, 1)

    curves = []
    max_g = 1
    for k, entry in enumerate(dataset.entries):
        if not visible[k]:
            continue
        arr = entry.mean_history if use_mean else entry.best_history
        if len(arr) >= 2:
            curves.append((k, entry, arr))
            max_g = max(max_g, len(arr) - 1)

    if not curves:
        msg = tiny_font.render("Nicio varianta vizibila", True, TEXT_DIM)
        screen.blit(msg, (plot_r.x + 12, plot_r.centery - 6))
        return

    all_vals = np.concatenate([c[2] for c in curves])
    y_min = float(np.min(all_vals))
    y_p90 = float(np.percentile(all_vals, 90))
    y_max = min(float(np.max(all_vals)), max(y_min + 4.0, y_p90 + 1.5))
    y_low = y_min - max(0.3, (y_max - y_min) * 0.08)
    y_high = y_max + max(0.3, (y_max - y_min) * 0.08)
    span_y = max(y_high - y_low, 1e-6)

    for frac in (0.0, 0.5, 1.0):
        gy = int(plot_r.bottom - frac * plot_r.h)
        pygame.draw.line(screen, (48, 52, 58), (plot_r.x, gy), (plot_r.right, gy), 1)
        val = y_low + frac * span_y
        lbl = tiny_font.render(f"{val:.1f}", True, TEXT_DIM)
        screen.blit(lbl, (rect.x + 4, gy - 6))

    for gx_frac in (0.0, 0.5, 1.0):
        gx = int(plot_r.x + gx_frac * plot_r.w)
        lbl = tiny_font.render(f"{int(round(gx_frac * max_g))}", True, TEXT_DIM)
        screen.blit(lbl, (gx - lbl.get_width() // 2, plot_r.bottom + 4))

    title_txt = "medie seed-uri (H: comuta)" if use_mean else "cel mai bun run (H: comuta)"
    screen.blit(tiny_font.render(title_txt, True, TEXT_MUTED), (plot_r.x, rect.y + 3))
    screen.blit(tiny_font.render("gen", True, TEXT_DIM), (plot_r.right - 22, plot_r.bottom + 15))

    screen.set_clip(plot_r)
    for k, entry, arr in curves:
        xs = plot_r.x + (np.arange(len(arr)) / max(max_g, 1)) * plot_r.w
        ys = plot_r.bottom - ((np.clip(arr, y_low, y_high) - y_low) / span_y) * plot_r.h
        pts = np.column_stack([xs, ys]).tolist()
        width = 2 if k == active_idx else 1
        pygame.draw.lines(screen, entry.color, False, pts, width)
    screen.set_clip(None)


def _draw_mini_speed(screen, rect, dataset, visible, active_idx, active_pos_idx, tiny_font):
    plot_r = pygame.Rect(rect.x + 42, rect.y + 18, rect.w - 54, rect.h - 42)
    pygame.draw.rect(screen, (24, 27, 31), plot_r)
    pygame.draw.rect(screen, BORDER_COLOR, plot_r, 1)

    curves = [(k, e, e.speeds * 3.6) for k, e in enumerate(dataset.entries) if visible[k]]
    if not curves:
        return

    all_v = np.concatenate([c[2] for c in curves])
    y_low = max(0.0, float(np.min(all_v)) - 15.0)
    y_high = float(np.max(all_v)) + 15.0
    span_y = max(y_high - y_low, 1e-6)

    for frac in (0.0, 0.5, 1.0):
        gy = int(plot_r.bottom - frac * plot_r.h)
        pygame.draw.line(screen, (48, 52, 58), (plot_r.x, gy), (plot_r.right, gy), 1)
        lbl = tiny_font.render(f"{y_low + frac * span_y:.0f}", True, TEXT_DIM)
        screen.blit(lbl, (rect.x + 8, gy - 6))

    for gx_frac in (0.0, 0.5, 1.0):
        gx = int(plot_r.x + gx_frac * plot_r.w)
        lbl = tiny_font.render(f"{int(gx_frac * 100)}%", True, TEXT_DIM)
        screen.blit(lbl, (gx - lbl.get_width() // 2, plot_r.bottom + 4))

    screen.blit(tiny_font.render("viteza pe tur (km/h)", True, TEXT_MUTED), (plot_r.x, rect.y + 3))

    n_pts = len(dataset.entries[active_idx].speeds)
    cur_x = int(plot_r.x + (active_pos_idx / max(n_pts - 1, 1)) * plot_r.w)
    pygame.draw.line(screen, (110, 118, 130), (cur_x, plot_r.y), (cur_x, plot_r.bottom), 1)

    screen.set_clip(plot_r)
    for k, entry, arr in curves:
        xs = plot_r.x + (np.arange(len(arr)) / max(len(arr) - 1, 1)) * plot_r.w
        ys = plot_r.bottom - ((arr - y_low) / span_y) * plot_r.h
        pygame.draw.lines(screen, entry.color, False, np.column_stack([xs, ys]).tolist(), 2 if k == active_idx else 1)
    screen.set_clip(None)


def _draw_mini_diff(screen, rect, active, ref, active_pos_idx, is_same, tiny_font):
    plot_r = pygame.Rect(rect.x + 42, rect.y + 18, rect.w - 54, rect.h - 42)
    pygame.draw.rect(screen, (24, 27, 31), plot_r)
    pygame.draw.rect(screen, BORDER_COLOR, plot_r, 1)

    if is_same:
        msg1 = tiny_font.render("Varianta activa este si referinta.", True, TEXT_MUTED)
        msg2 = tiny_font.render("Alege alta varianta (2..N) sau apasa C.", True, TEXT_DIM)
        screen.blit(msg1, (plot_r.x + 14, plot_r.centery - 14))
        screen.blit(msg2, (plot_r.x + 14, plot_r.centery + 4))
        return

    lat_diff = active.offsets - ref.offsets
    spd_diff = (active.speeds - ref.speeds) * 3.6
    max_abs = max(1.0, float(np.max(np.abs(lat_diff))) * 1.15)
    n_pts = len(lat_diff)

    zero_y = int(plot_r.y + plot_r.h * 0.5)
    pygame.draw.line(screen, (95, 102, 112), (plot_r.x, zero_y), (plot_r.right, zero_y), 1)

    for val, y in ((max_abs, plot_r.y), (0.0, zero_y), (-max_abs, plot_r.bottom - 1)):
        lbl = tiny_font.render(f"{val:+.1f}", True, TEXT_DIM)
        screen.blit(lbl, (rect.x + 2, y - 6))

    for gx_frac in (0.0, 0.5, 1.0):
        gx = int(plot_r.x + gx_frac * plot_r.w)
        lbl = tiny_font.render(f"{int(gx_frac * 100)}%", True, TEXT_DIM)
        screen.blit(lbl, (gx - lbl.get_width() // 2, plot_r.bottom + 4))

    hdr = f"abatere lat. (m) vs {_truncate_text(ref.label, 14)} (verde=rapid)"
    screen.blit(tiny_font.render(hdr, True, TEXT_MUTED), (plot_r.x, rect.y + 3))

    cur_x = int(plot_r.x + (active_pos_idx / max(n_pts - 1, 1)) * plot_r.w)
    pygame.draw.line(screen, (110, 118, 130), (cur_x, plot_r.y), (cur_x, plot_r.bottom), 1)

    screen.set_clip(plot_r)
    xs = plot_r.x + (np.arange(n_pts) / max(n_pts - 1, 1)) * plot_r.w
    ys = zero_y - (lat_diff / max_abs) * (plot_r.h * 0.48)

    for i in range(0, n_pts - 1, 2):
        seg_col = LINE_COLOR if spd_diff[i] >= 0.0 else ORANGE
        pygame.draw.line(screen, seg_col, (xs[i], ys[i]), (xs[i], zero_y), 1)

    pygame.draw.lines(screen, active.color, False, np.column_stack([xs, ys]).tolist(), 2)
    pygame.draw.circle(screen, WHITE, (cur_x, int(ys[active_pos_idx])), 4)
    screen.set_clip(None)


def draw_side_panel(
    screen,
    dataset,
    visible,
    active_idx,
    ref_idx,
    sim_time,
    sync_mode,
    chart_tab,
    use_mean_hist,
    available_keys,
    fonts,
):
    """Deseneaza panoul lateral cu statistici, lista clickabila si graficul comparativ"""

    font, small_font, tiny_font = fonts
    px = VIEW_W
    pygame.draw.rect(screen, PANEL_BG, (px, 0, PANEL_W, VIEW_H))
    pygame.draw.line(screen, BORDER_COLOR, (px, 0), (px, VIEW_H), 1)

    hitboxes = {"chips": [], "checks": [], "rows": [], "tabs": [], "hist_toggle": None}

    screen.blit(font.render(_truncate_text(dataset.mode_title, 36), True, WHITE), (px + 14, 10))
    meta = f"{dataset.rule_label} | {dataset.params_info}"
    screen.blit(tiny_font.render(_truncate_text(meta, 52), True, TEXT_MUTED), (px + 14, 31))

    chip_x = px + 14
    chip_y = 50
    for key, label, _ in DATASET_SLOTS:
        is_avail = key in available_keys
        is_cur = key == dataset.mode_key
        w = max(58, len(label) * 8 + 16)
        rect = pygame.Rect(chip_x, chip_y, w, 22)
        bg = (0, 128, 72) if is_cur else (CARD_BG if is_avail else (34, 36, 40))
        fg = WHITE if is_cur else (TEXT_MUTED if is_avail else TEXT_DIM)
        pygame.draw.rect(screen, bg, rect, border_radius=4)
        pygame.draw.rect(screen, LINE_COLOR if is_cur else BORDER_COLOR, rect, 1, border_radius=4)
        lbl = tiny_font.render(label, True, fg)
        screen.blit(lbl, (rect.centerx - lbl.get_width() // 2, rect.centery - lbl.get_height() // 2))
        if is_avail:
            hitboxes["chips"].append((rect, key))
        chip_x += w + 6

    active = dataset.entries[active_idx]
    ref = dataset.entries[ref_idx]
    act_pos_idx = get_idx_at_time(active, sim_time, sync_mode)
    stats = compute_diff_stats(active, ref)

    card_r = pygame.Rect(px + 12, 80, PANEL_W - 24, 92)
    pygame.draw.rect(screen, CARD_BG, card_r, border_radius=5)
    pygame.draw.rect(screen, BORDER_COLOR, card_r, 1, border_radius=5)

    cmp_title = f"Activa: {_truncate_text(active.label, 15)} vs Ref: {_truncate_text(ref.label, 15)}"
    screen.blit(tiny_font.render(cmp_title, True, active.color), (card_r.x + 10, card_r.y + 8))

    dt_lap = active.lap_time - ref.lap_time
    dt_col = LINE_COLOR if dt_lap < -0.005 else (ORANGE if dt_lap > 0.005 else TEXT_MUTED)
    line_a = f"Tur best: {active.lap_time:.3f}s ({dt_lap:+.3f}s vs ref)"
    screen.blit(small_font.render(line_a, True, dt_col), (card_r.x + 10, card_r.y + 26))

    d_v = (active.speeds[act_pos_idx] - ref.speeds[act_pos_idx]) * 3.6
    d_lat = float(stats["lat_diff"][act_pos_idx])
    line_b = f"In punct: dV={d_v:+5.1f} km/h | dLat={d_lat:+.2f}m | Max={stats['max_lat']:.2f}m"
    screen.blit(tiny_font.render(line_b, True, WHITE), (card_r.x + 10, card_r.y + 49))

    line_c = (
        f"Med: {active.score_mean:.2f}+/-{active.score_std:.2f} | "
        f"Val: {active.valid_count}/{active.n_runs} | "
        f"Centru: {dataset.center_lap_time:.2f}s"
    )
    screen.blit(tiny_font.render(line_c, True, TEXT_MUTED), (card_r.x + 10, card_r.y + 68))

    # coloane aliniate in 420 px fara suprapunere
    hdr_y = 180
    col_best = px + 186
    col_dref = px + 238
    col_med = px + 286
    col_val = px + 380

    screen.blit(tiny_font.render("Varianta (click / bifa)", True, TEXT_DIM), (px + 14, hdr_y))
    screen.blit(tiny_font.render("Best", True, TEXT_DIM), (col_best, hdr_y))
    screen.blit(tiny_font.render("dRef", True, TEXT_DIM), (col_dref, hdr_y))
    screen.blit(tiny_font.render("Med+/-Std", True, TEXT_DIM), (col_med, hdr_y))
    screen.blit(tiny_font.render("Val", True, TEXT_DIM), (col_val, hdr_y))

    n_ent = len(dataset.entries)
    list_top = 198
    avail_h = 232
    row_h = min(38, max(26, avail_h // max(n_ent, 1)))

    for k, entry in enumerate(dataset.entries):
        ry = list_top + k * row_h
        row_r = pygame.Rect(px + 12, ry, PANEL_W - 24, row_h - 3)
        bg = CARD_ACTIVE if k == active_idx else (CARD_BG if visible[k] else (33, 36, 40))
        pygame.draw.rect(screen, bg, row_r, border_radius=4)
        if k == active_idx:
            pygame.draw.rect(screen, entry.color, (row_r.x, row_r.y, 4, row_r.h), border_radius=2)

        cb_r = pygame.Rect(row_r.x + 8, row_r.centery - 7, 14, 14)
        pygame.draw.rect(screen, entry.color if visible[k] else (45, 48, 54), cb_r, border_radius=2)
        pygame.draw.rect(screen, entry.color, cb_r, 1, border_radius=2)

        hitboxes["checks"].append((cb_r, k))
        hitboxes["rows"].append((row_r, k))

        ref_tag = " R" if k == ref_idx else ""
        name_txt = _truncate_text(f"{k + 1}. {entry.label}", 18) + ref_tag
        txt_col = WHITE if visible[k] else TEXT_DIM
        screen.blit(tiny_font.render(name_txt, True, txt_col), (cb_r.right + 6, row_r.centery - 7))

        best_txt = f"{entry.lap_time:5.2f}s"
        screen.blit(tiny_font.render(best_txt, True, txt_col), (col_best, row_r.centery - 7))

        d_ref = entry.lap_time - ref.lap_time
        d_txt = "  ref" if k == ref_idx else f"{d_ref:+5.2f}"
        d_col = TEXT_DIM if k == ref_idx else (LINE_COLOR if d_ref < -0.005 else (ORANGE if d_ref > 0.005 else TEXT_MUTED))
        screen.blit(tiny_font.render(d_txt, True, d_col if visible[k] else TEXT_DIM), (col_dref, row_r.centery - 7))

        med_txt = f"{entry.score_mean:.2f}+/-{entry.score_std:.2f}" if entry.n_runs > 1 else f"{entry.score_mean:.2f}"
        screen.blit(tiny_font.render(med_txt, True, txt_col), (col_med, row_r.centery - 7))

        val_txt = f"{entry.valid_count}/{entry.n_runs}"
        val_col = LINE_COLOR if entry.valid_count == entry.n_runs else YELLOW
        screen.blit(tiny_font.render(val_txt, True, val_col if visible[k] else TEXT_DIM), (col_val, row_r.centery - 7))

        if visible[k] and entry.total_t > 1e-6:
            prog = min(1.0, sim_time / entry.total_t) if sync_mode else (sim_time % entry.total_t) / entry.total_t
            bar_w = int((row_r.w - 8) * prog)
            pygame.draw.rect(screen, entry.color, (row_r.x + 4, row_r.bottom - 2, bar_w, 2))

    tabs_y = 438
    tab_defs = [("conv", "Convergenta"), ("speed", "Viteza"), ("diff", "Abatere")]
    tx = px + 14
    for t_key, t_label in tab_defs:
        tw = 94
        tr = pygame.Rect(tx, tabs_y, tw, 24)
        is_sel = chart_tab == t_key
        pygame.draw.rect(screen, CARD_ACTIVE if is_sel else CARD_BG, tr, border_radius=4)
        pygame.draw.rect(screen, LINE_COLOR if is_sel else BORDER_COLOR, tr, 1, border_radius=4)
        lbl = tiny_font.render(t_label, True, WHITE if is_sel else TEXT_MUTED)
        screen.blit(lbl, (tr.centerx - lbl.get_width() // 2, tr.centery - lbl.get_height() // 2))
        hitboxes["tabs"].append((tr, t_key))
        tx += tw + 6

    if chart_tab == "conv":
        hr = pygame.Rect(px + PANEL_W - 92, tabs_y, 78, 24)
        pygame.draw.rect(screen, CARD_BG, hr, border_radius=4)
        pygame.draw.rect(screen, BORDER_COLOR, hr, 1, border_radius=4)
        hlbl = tiny_font.render("Medie" if use_mean_hist else "Best", True, YELLOW)
        screen.blit(hlbl, (hr.centerx - hlbl.get_width() // 2, hr.centery - hlbl.get_height() // 2))
        hitboxes["hist_toggle"] = hr

    chart_r = pygame.Rect(px + 12, 470, PANEL_W - 24, 260)
    if chart_tab == "conv":
        _draw_mini_convergence(screen, chart_r, dataset, visible, active_idx, use_mean_hist, tiny_font)
    elif chart_tab == "speed":
        _draw_mini_speed(screen, chart_r, dataset, visible, active_idx, act_pos_idx, tiny_font)
    else:
        _draw_mini_diff(screen, chart_r, active, ref, act_pos_idx, active_idx == ref_idx, tiny_font)

    return hitboxes


def run_viewer(mode="auto", file_path=None, strict=False):
    """Porneste interfata Pygame cu comparatie vizuala intre variante sau turul clasic"""

    track = build_f1_track()
    initial_path = resolve_initial_path(mode=mode, file_path=file_path, strict=strict)
    dataset = load_dataset(initial_path, track)

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"F1 Viewer - {dataset.mode_title}")
    clock = pygame.time.Clock()
    font_names = "consolas,dejavusansmono,monospace"
    font = pygame.font.SysFont(font_names, 15)
    small_font = pygame.font.SysFont(font_names, 13)
    tiny_font = pygame.font.SysFont(font_names, 12)

    cam_x, cam_y, scale = fit_camera(track)
    sim_time, playback = 0.0, 1.0
    paused, follow, dragging, running = False, False, False, True
    show_diff = True
    sync_mode = True
    chart_tab = "conv"
    use_mean_hist = dataset.entries[0].n_runs > 1

    visible = [e.visible_default for e in dataset.entries]
    if not any(visible):
        visible[0] = True
    active_idx = next(i for i, v in enumerate(visible) if v)
    ref_idx = dataset.ref_index if visible[dataset.ref_index] else active_idx
    hitboxes = {"chips": [], "checks": [], "rows": [], "tabs": [], "hist_toggle": None}

    def available_datasets():
        return {key: path for key, _, path in DATASET_SLOTS if os.path.exists(path)}

    def switch_dataset(path):
        nonlocal dataset, visible, active_idx, ref_idx, sim_time, use_mean_hist
        dataset = load_dataset(path, track)
        visible = [e.visible_default for e in dataset.entries]
        if not any(visible):
            visible[0] = True
        active_idx = next(i for i, v in enumerate(visible) if v)
        ref_idx = dataset.ref_index if dataset.ref_index < len(dataset.entries) else active_idx
        use_mean_hist = dataset.entries[0].n_runs > 1
        sim_time = 0.0
        pygame.display.set_caption(f"F1 Viewer - {dataset.mode_title}")

    def zoom_at(factor, mx, my):
        nonlocal cam_x, cam_y, scale
        wx = cam_x + (mx - VIEW_W * 0.5) / scale
        wy = cam_y - (my - VIEW_H * 0.5) / scale
        scale = float(np.clip(scale * factor, 1.5, 45.0))
        cam_x = wx - (mx - VIEW_W * 0.5) / scale
        cam_y = wy + (my - VIEW_H * 0.5) / scale

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        avail = available_datasets()

        vis_times = [e.total_t for k, e in enumerate(dataset.entries) if visible[k]]
        loop_t = (max(vis_times) + 0.8) if (sync_mode and vis_times) else max(dataset.entries[active_idx].total_t, 1e-6)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                mods = pygame.key.get_mods()
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_f:
                    follow = not follow
                elif event.key == pygame.K_d:
                    show_diff = not show_diff
                elif event.key == pygame.K_l:
                    sync_mode = not sync_mode
                    sim_time = 0.0
                elif event.key == pygame.K_g:
                    order = ["conv", "speed", "diff"]
                    chart_tab = order[(order.index(chart_tab) + 1) % len(order)]
                elif event.key == pygame.K_h:
                    use_mean_hist = not use_mean_hist
                elif event.key == pygame.K_c:
                    ref_idx = active_idx
                elif event.key == pygame.K_m and len(avail) >= 2:
                    keys_list = [k for k, _, _ in DATASET_SLOTS if k in avail]
                    cur_pos = keys_list.index(dataset.mode_key) if dataset.mode_key in keys_list else -1
                    next_key = keys_list[(cur_pos + 1) % len(keys_list)]
                    switch_dataset(avail[next_key])
                elif event.key == pygame.K_r:
                    cam_x, cam_y, scale = fit_camera(track)
                    follow = False
                elif event.key in (pygame.K_RIGHT, pygame.K_LEFT):
                    paused = True
                    act = dataset.entries[active_idx]
                    n_pts = len(act.path)
                    cur_i = get_idx_at_time(act, sim_time, sync_mode)
                    nxt_i = (cur_i + (1 if event.key == pygame.K_RIGHT else -1)) % n_pts
                    sim_time = float(act.cum_t[nxt_i])
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    zoom_at(1.25, VIEW_W * 0.5, VIEW_H * 0.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    zoom_at(0.8, VIEW_W * 0.5, VIEW_H * 0.5)
                elif event.key == pygame.K_UP:
                    playback = min(playback * 2.0, 4.0)
                elif event.key == pygame.K_DOWN:
                    playback = max(playback * 0.5, 0.25)
                elif pygame.K_1 <= event.key <= pygame.K_8:
                    idx_sel = event.key - pygame.K_1
                    if idx_sel < len(dataset.entries):
                        if mods & pygame.KMOD_SHIFT:
                            if visible[idx_sel] and sum(visible) > 1:
                                visible[idx_sel] = False
                                if active_idx == idx_sel:
                                    active_idx = next(i for i, v in enumerate(visible) if v)
                            else:
                                visible[idx_sel] = True
                        else:
                            visible[idx_sel] = True
                            active_idx = idx_sel
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                if mx < VIEW_W:
                    zoom_at(1.18 if event.y > 0 else 1.0 / 1.18, mx, my)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if mx < VIEW_W and my < VIEW_H:
                    dragging, follow = True, False
                else:
                    handled = False
                    for rect, key in hitboxes["chips"]:
                        if rect.collidepoint(mx, my) and key in avail and key != dataset.mode_key:
                            switch_dataset(avail[key])
                            handled = True
                            break
                    if not handled:
                        for rect, t_key in hitboxes["tabs"]:
                            if rect.collidepoint(mx, my):
                                chart_tab = t_key
                                handled = True
                                break
                    if not handled and hitboxes["hist_toggle"] and hitboxes["hist_toggle"].collidepoint(mx, my):
                        use_mean_hist = not use_mean_hist
                        handled = True
                    if not handled:
                        for rect, k in hitboxes["checks"]:
                            if rect.collidepoint(mx, my):
                                if visible[k] and sum(visible) > 1:
                                    visible[k] = False
                                    if active_idx == k:
                                        active_idx = next(i for i, v in enumerate(visible) if v)
                                else:
                                    visible[k] = True
                                handled = True
                                break
                    if not handled:
                        for rect, k in hitboxes["rows"]:
                            if rect.collidepoint(mx, my):
                                visible[k] = True
                                active_idx = k
                                break
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                cam_x -= event.rel[0] / scale
                cam_y += event.rel[1] / scale

        if not paused and loop_t > 1e-6:
            sim_time = (sim_time + dt * playback) % loop_t

        active = dataset.entries[active_idx]
        ref = dataset.entries[ref_idx]
        act_idx = get_idx_at_time(active, sim_time, sync_mode)

        if follow:
            cam_x, cam_y = float(active.path[act_idx, 0]), float(active.path[act_idx, 1])

        screen.fill(BG_COLOR)

        screen.set_clip(pygame.Rect(0, 0, VIEW_W, VIEW_H))
        draw_track_and_lines(
            screen,
            track,
            dataset,
            visible,
            active_idx,
            ref_idx,
            show_diff,
            cam_x,
            cam_y,
            scale,
            tiny_font,
        )

        for k, entry in enumerate(dataset.entries):
            if not visible[k] or k == active_idx:
                continue
            g_idx = get_idx_at_time(entry, sim_time, sync_mode)
            finished = sync_mode and (sim_time >= entry.total_t)
            gap_s = entry.lap_time - ref.lap_time
            draw_ghost_car(screen, entry, g_idx, str(k + 1), finished, gap_s, cam_x, cam_y, scale, tiny_font)

        draw_active_car(screen, active, act_idx, cam_x, cam_y, scale)

        out_cnt = int(active.outside_count[act_idx])
        if out_cnt == 0:
            st_txt, st_col = "pe pista (legal)", LINE_COLOR
        elif out_cnt < 4:
            st_txt, st_col = "limita pista (legal)", YELLOW
        else:
            st_txt, st_col = "penalizare (4 roti afara)", RED

        tags = (
            (" [PAUZA]" if paused else "")
            + (" [URMARIRE]" if follow else "")
            + (" [SINCRON]" if sync_mode else " [CONTINUU]")
            + (" [DIF:ON]" if show_diff else " [DIF:OFF]")
        )
        cur_t_disp = min(sim_time, active.total_t) if sync_mode else (sim_time % active.total_t)
        hud1 = f"Timp: {cur_t_disp:5.2f} / {active.lap_time:.3f} s | Viteza: {float(active.speeds[act_idx]) * 3.6:5.1f} km/h{tags}"
        hud2 = f"Activa [{active_idx + 1}] {active.label} | Roti afara: {out_cnt}/4 - {st_txt}"
        hud3 = f"Redare: {playback:.2f}x | Zoom: {scale:.1f} px/m | Violari best: {active.violations}"
        screen.blit(font.render(hud1, True, WHITE), (14, 12))
        screen.blit(small_font.render(hud2, True, st_col), (14, 34))
        screen.blit(tiny_font.render(hud3, True, TEXT_MUTED), (14, 54))

        if active_idx == ref_idx and len(dataset.entries) > 1:
            tip = tiny_font.render(
                f"Apasa 2..{len(dataset.entries)} pentru a compara cu referinta (C schimba referinta)",
                True,
                TEXT_MUTED,
            )
            screen.blit(tip, (14, VIEW_H - 22))
        screen.set_clip(None)

        hitboxes = draw_side_panel(
            screen,
            dataset,
            visible,
            active_idx,
            ref_idx,
            sim_time,
            sync_mode,
            chart_tab,
            use_mean_hist,
            avail,
            (font, small_font, tiny_font),
        )

        pygame.draw.rect(screen, (24, 27, 30), (0, VIEW_H, WIN_W, HINT_H))
        pygame.draw.line(screen, BORDER_COLOR, (0, VIEW_H), (WIN_W, VIEW_H), 1)
        hint = "1-8: select | Shift+1-8: ascunde | C: ref | D: diferente | G: grafic | H: medie/best | L: sincron | M: set date | Space: pauza | F: follow | R: reset | Esc: iesire"
        screen.blit(tiny_font.render(hint, True, TEXT_MUTED), (14, VIEW_H + 11))

        pygame.display.flip()

    pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description="F1 Viewer cu comparatie intre variante DE")
    parser.add_argument("--mode", choices=("auto", "lap", "variants", "tuning"), default="auto", help="Tipul de fisier afisat")
    parser.add_argument("--variants", action="store_true", help="Deschide comparatia variantelor DE")
    parser.add_argument("--tuning", action="store_true", help="Deschide comparatia configuratiilor de tuning")
    parser.add_argument("--strict", action="store_true", help="Incarca varianta pe regula stricta")
    parser.add_argument("--file", type=str, default=None, help="Cale explicita catre un fisier npz")
    args = parser.parse_args(argv)

    mode = args.mode
    if args.variants:
        mode = "variants"
    elif args.tuning:
        mode = "tuning"

    run_viewer(mode=mode, file_path=args.file, strict=args.strict)


if __name__ == "__main__":
    main()
