from dataclasses import dataclass
import numpy as np


@dataclass
class CarConfig:
    wheelbase: float = 3.4
    width: float = 2.0
    max_lat_acc: float = 22.0
    max_acc: float = 12.0
    max_brake: float = 26.0
    v_max: float = 85.0


@dataclass
class SimulationResult:
    score: float
    lap_time: float
    penalty: float
    num_violations: int
    gates_passed: int
    gates_ok: bool
    path: np.ndarray
    offsets: np.ndarray
    headings: np.ndarray
    speeds: np.ndarray
    wheels: np.ndarray
    wheel_outside: np.ndarray
    outside_count: np.ndarray
    violation_mask: np.ndarray


def build_offset_matrix(num_nodes, num_samples):
    """Matrice de interpolare periodica Catmull Rom pentru abaterile laterale"""

    idx_f = np.linspace(0.0, num_nodes, num_samples, endpoint=False)
    i1 = np.floor(idx_f).astype(int) % num_nodes
    u = idx_f - np.floor(idx_f)

    u2 = u * u
    u3 = u2 * u

    mat = np.zeros((num_samples, num_nodes), dtype=float)
    rows = np.arange(num_samples)

    # ponderile cubice pentru cei 4 noduri vecini
    mat[rows, (i1 - 1) % num_nodes] += 0.5 * (-u + 2.0 * u2 - u3)
    mat[rows, i1] += 0.5 * (2.0 - 5.0 * u2 + 3.0 * u3)
    mat[rows, (i1 + 1) % num_nodes] += 0.5 * (u + 4.0 * u2 - 3.0 * u3)
    mat[rows, (i1 + 2) % num_nodes] += 0.5 * (-u2 + u3)

    return mat


def compute_wheel_positions(path, headings, car):
    """Calculeaza pozitiile celor 4 roti: fata stanga, fata dreapta, spate stanga, spate dreapta"""

    half_l = car.wheelbase * 0.5
    half_w = car.width * 0.5

    cos_h = np.cos(headings)
    sin_h = np.sin(headings)

    # vectori inainte si spre stanga in sistemul masinii
    fwd_x = cos_h * half_l
    fwd_y = sin_h * half_l
    left_x = -sin_h * half_w
    left_y = cos_h * half_w

    px = path[:, 0]
    py = path[:, 1]

    fl = np.column_stack([px + fwd_x + left_x, py + fwd_y + left_y])
    fr = np.column_stack([px + fwd_x - left_x, py + fwd_y - left_y])
    rl = np.column_stack([px - fwd_x + left_x, py - fwd_y + left_y])
    rr = np.column_stack([px - fwd_x - left_x, py - fwd_y - left_y])

    return np.stack([fl, fr, rl, rr], axis=1)


def wheels_distance_to_centerline(wheels, track, half_win=3):
    """Distanta minima de la fiecare roata la segmentele locale ale axului central"""

    n_pts = wheels.shape[0]
    n_cl = len(track.centerline)
    base_idx = np.arange(n_pts)

    best_d2 = np.full((n_pts, 4), np.inf)
    wx = wheels[:, :, 0]
    wy = wheels[:, :, 1]

    clx = track.centerline[:, 0]
    cly = track.centerline[:, 1]

    # fereastra locala de segmente in jurul fiecarui punct
    for rel in range(-half_win, half_win):
        j = (base_idx + rel) % n_cl
        jn = (j + 1) % n_cl

        ax = clx[j][:, None]
        ay = cly[j][:, None]
        abx = (clx[jn] - clx[j])[:, None]
        aby = (cly[jn] - cly[j])[:, None]
        ab2 = np.maximum(abx * abx + aby * aby, 1e-12)

        dx = wx - ax
        dy = wy - ay
        t = np.clip((dx * abx + dy * aby) / ab2, 0.0, 1.0)

        cx = dx - t * abx
        cy = dy - t * aby
        np.minimum(best_d2, cx * cx + cy * cy, out=best_d2)

    return np.sqrt(best_d2)


def compute_speed_profile(path, car):
    """Calculeaza profilul de viteza respectand aderenta laterala, accelerarea si franarea"""

    next_p = np.roll(path, -1, axis=0)
    seg_vec = next_p - path
    seg_len = np.maximum(np.hypot(seg_vec[:, 0], seg_vec[:, 1]), 1e-6)

    # curbura aproximata din schimbarea de unghi intre segmente consecutive
    seg_ang = np.arctan2(seg_vec[:, 1], seg_vec[:, 0])
    d_ang = (seg_ang - np.roll(seg_ang, 1) + np.pi) % (2.0 * np.pi) - np.pi
    arc_len = 0.5 * (seg_len + np.roll(seg_len, 1))
    curvature = np.abs(d_ang) / np.maximum(arc_len, 1e-6)

    # viteza maxima punctuala din limita v^2 * curbura <= a_lat_max
    v2 = np.minimum(car.v_max * car.v_max, car.max_lat_acc / np.maximum(curvature, 1e-6))

    # folosim liste python pentru viteza mai mare in bucla secventiala
    v2_list = v2.tolist()
    len_list = seg_len.tolist()
    n = len(v2_list)

    acc_factor = 2.0 * car.max_acc
    brake_factor = 2.0 * car.max_brake

    # doua treceri pe circuit inchis: inainte (accelerare) si inapoi (franare)
    for _ in range(2):
        for i in range(n):
            nxt = i + 1 if i + 1 < n else 0
            limit_acc = v2_list[i] + acc_factor * len_list[i]
            if limit_acc < v2_list[nxt]:
                v2_list[nxt] = limit_acc

        for i in range(n - 1, -1, -1):
            prv = i - 1 if i > 0 else n - 1
            limit_brake = v2_list[i] + brake_factor * len_list[prv]
            if limit_brake < v2_list[prv]:
                v2_list[prv] = limit_brake

    speeds = np.sqrt(v2_list)
    v_avg = 0.5 * (speeds + np.roll(speeds, -1))
    lap_time = float(np.sum(seg_len / np.maximum(v_avg, 1e-6)))

    return speeds, lap_time


def check_gates(path, track):
    """Verifica ca traseul avanseaza corect prin fiecare sector dintre porti"""

    next_p = np.roll(path, -1, axis=0)
    seg_vec = next_p - path

    # proiectia fiecarui pas pe tangenta pistei trebuie sa ramana pozitiva
    dot_forward = np.sum(seg_vec * track.tangents, axis=1)
    gates = track.gate_indices
    n_gates = len(gates)
    n_pts = len(dot_forward)

    gates_passed = 0
    for g in range(n_gates):
        start = int(gates[g])
        end = int(gates[g + 1]) if g + 1 < n_gates else n_pts

        if not np.all(dot_forward[start:end] > 0.0):
            return gates_passed, False

        gates_passed += 1

    return gates_passed, True


class F1LapEvaluator:
    """Evalueaza un tur F1 dat prin abaterile laterale la nodurile de control"""

    def __init__(self, track, num_nodes=20, strict_all_inside=False, car=None):
        """Pregateste matricea de interpolare si parametrii simularii"""

        if num_nodes < 6:
            raise ValueError("num_nodes trebuie sa fie >= 6")

        self.track = track
        self.num_nodes = num_nodes
        self.strict_all_inside = strict_all_inside
        self.car = car if car is not None else CarConfig()

        self.interp_matrix = build_offset_matrix(num_nodes, len(track.centerline))

    def get_bounds(self, max_offset=None):
        """Returneaza limitele de cautare pentru fiecare nod de control"""

        if max_offset is None:
            # offsetul e la mijlocul masinii, asa ca mergem peste half_width ca sa acopere regula cu 4 roti afara
            max_offset = self.track.half_width + self.car.width * 0.9

        return [(-max_offset, max_offset)] * self.num_nodes

    def simulate(self, node_offsets):
        """Simuleaza turul complet si returneaza scorul, timpul si starea rotilor"""

        offsets_vec = np.asarray(node_offsets, dtype=float)
        if offsets_vec.shape != (self.num_nodes,):
            raise ValueError(f"asteptam {self.num_nodes} parametri, am primit {offsets_vec.shape}")

        offsets = self.interp_matrix @ offsets_vec
        path = self.track.centerline + offsets[:, None] * self.track.normals

        # orientarea masinii pe traseu prin tangente centrale
        raw_tan = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
        headings = np.arctan2(raw_tan[:, 1], raw_tan[:, 0])

        speeds, lap_time = compute_speed_profile(path, self.car)

        wheels = compute_wheel_positions(path, headings, self.car)
        wheel_dist = wheels_distance_to_centerline(wheels, self.track)
        wheel_outside = wheel_dist > self.track.half_width
        outside_count = np.sum(wheel_outside, axis=1)

        if self.strict_all_inside:
            # varianta stricta: penalizare daca iese cel putin o roata
            violation_mask = outside_count >= 1
            excess = np.maximum(wheel_dist - self.track.half_width, 0.0)
            violation_depth = np.sum(excess, axis=1)
        else:
            # regula reala F1: penalizare doar cand toate cele 4 roti ies peste linia alba
            violation_mask = outside_count == 4
            violation_depth = np.maximum(np.min(wheel_dist, axis=1) - self.track.half_width, 0.0)

        num_violations = int(np.sum(violation_mask))
        total_depth = float(np.sum(violation_depth))

        gates_passed, gates_ok = check_gates(path, self.track)

        penalty = 0.0
        if num_violations > 0:
            penalty += 5.0 + 0.5 * num_violations + 2.0 * total_depth

        if not gates_ok:
            missing = len(self.track.gate_indices) - gates_passed
            penalty += 50.0 + 10.0 * missing

        return SimulationResult(
            score=lap_time + penalty,
            lap_time=lap_time,
            penalty=penalty,
            num_violations=num_violations,
            gates_passed=gates_passed,
            gates_ok=gates_ok,
            path=path,
            offsets=offsets,
            headings=headings,
            speeds=speeds,
            wheels=wheels,
            wheel_outside=wheel_outside,
            outside_count=outside_count,
            violation_mask=violation_mask,
        )

    def fitness(self, node_offsets):
        """Returneaza doar scorul scalar cerut de algoritmul DE"""

        return self.simulate(node_offsets).score


if __name__ == "__main__":
    from f1_track import build_f1_track

    track = build_f1_track()
    ev_f1 = F1LapEvaluator(track, num_nodes=20, strict_all_inside=False)
    ev_strict = F1LapEvaluator(track, num_nodes=20, strict_all_inside=True)

    r_center = ev_f1.simulate(np.zeros(20))
    r_2w_f1 = ev_f1.simulate(np.full(20, 5.8))
    r_2w_st = ev_strict.simulate(np.full(20, 5.8))
    r_4w_f1 = ev_f1.simulate(np.full(20, 7.5))
    r_fold = ev_f1.simulate(np.full(20, 20.0))

    print(f"1) centru:      timp={r_center.lap_time:.3f}s, viol={r_center.num_violations}, porti={r_center.gates_passed}/12, ok={r_center.gates_ok}")
    print(f"   viteze:      min={r_center.speeds.min() * 3.6:.1f} km/h, max={r_center.speeds.max() * 3.6:.1f} km/h")
    print("2) 2 roti afara (+5.8 m):")
    print(f"   regula F1:   viol={r_2w_f1.num_violations}, max_roti_afara={r_2w_f1.outside_count.max()}, penal={r_2w_f1.penalty:.1f}")
    print(f"   strict:      viol={r_2w_st.num_violations}, max_roti_afara={r_2w_st.outside_count.max()}, penal={r_2w_st.penalty:.1f}")
    print("3) 4 roti afara (+7.5 m):")
    print(f"   regula F1:   viol={r_4w_f1.num_violations}, min_roti_afara={r_4w_f1.outside_count.min()}, penal={r_4w_f1.penalty:.1f}, scor={r_4w_f1.score:.1f}")
    print("4) pliat (+20.0 m):")
    print(f"   regula F1:   viol={r_fold.num_violations}, porti={r_fold.gates_passed}/12, ok={r_fold.gates_ok}, penal={r_fold.penalty:.1f}")