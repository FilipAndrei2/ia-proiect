from dataclasses import dataclass
import numpy as np


@dataclass
class Track:
    centerline: np.ndarray
    tangents: np.ndarray
    normals: np.ndarray
    curvature: np.ndarray
    s: np.ndarray
    total_length: float
    half_width: float
    left_border: np.ndarray
    right_border: np.ndarray
    gate_indices: np.ndarray


def catmull_rom_closed(control_points, points_per_segment=50, alpha=0.5):
    """Curba inchisa Catmull Rom centripetala intre punctele de control"""

    pts = np.asarray(control_points, dtype=float)
    n = len(pts)
    parts = []

    for i in range(n):
        p0 = pts[(i - 1) % n]
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        p3 = pts[(i + 2) % n]

        def next_t(t_prev, a, b):
            dist = np.linalg.norm(b - a)
            return t_prev + max(dist, 1e-6) ** alpha

        t0 = 0.0
        t1 = next_t(t0, p0, p1)
        t2 = next_t(t1, p1, p2)
        t3 = next_t(t2, p2, p3)

        t = np.linspace(t1, t2, points_per_segment, endpoint=False)[:, None]

        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3

        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3

        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        parts.append(c)

    return np.vstack(parts)


def resample_closed(points, num_samples):
    """Reesantionare uniforma dupa distanta pe o curba inchisa"""

    closed = np.vstack([points, points[0]])
    seg_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)

    cum_len = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = float(cum_len[-1])

    target_s = np.linspace(0.0, total_length, num_samples, endpoint=False)
    x = np.interp(target_s, cum_len, closed[:, 0])
    y = np.interp(target_s, cum_len, closed[:, 1])

    return np.column_stack([x, y]), target_s, total_length


def build_f1_track(num_samples=400, half_width=6.0, num_gates=12):
    """Construieste circuitul cu linie dreapta, viraj larg, ac de par si zona S"""

    if num_samples < 50:
        raise ValueError("num_samples trebuie sa fie >= 50")

    if half_width <= 0:
        raise ValueError("half_width trebuie sa fie > 0")

    if num_gates < 3:
        raise ValueError("num_gates trebuie sa fie >= 3")

    # puncte de control in metri, parcurse in sens antiorar
    control_points = [
        (-110.0, -75.0),   # intrare pe linia dreapta (zona poarta 11)
        (-10.0, -75.0),    # linie dreapta start/finish (poarta 0)
        (95.0, -75.0),     # capat linie dreapta (poarta 1)
        (155.0, -65.0),    # intrare viraj 1 (poarta 2)
        (175.0, -15.0),    # iesire viraj 1 (spre poarta 3)
        (165.0, 55.0),     # urcare intre virajul 1 si 2
        (130.0, 95.0),     # intrare viraj 2, ac de par (poarta 4)
        (80.0, 92.0),      # punctul cel mai strans viraj 2 (poarta 5)
        (65.0, 48.0),      # iesire viraj 2 spre interior
        (25.0, 22.0),      # viraj 3, interior (poarta 6)
        (-35.0, 62.0),     # iesire viraj 3 (poarta 7)
        (-115.0, 72.0),    # intrare viraj 4, curba larga (poarta 8)
        (-165.0, 35.0),    # mijloc viraj 4 (poarta 9)
        (-165.0, -35.0),   # iesire viraj 4 catre start (poarta 10)
    ]

    dense_curve = catmull_rom_closed(control_points, points_per_segment=50)
    centerline, s, total_length = resample_closed(dense_curve, num_samples)

    # mutam indexul 0 in mijlocul liniei drepte de start si finish
    start_idx = int(np.argmin(np.hypot(centerline[:, 0], centerline[:, 1] + 75.0)))
    centerline = np.roll(centerline, -start_idx, axis=0)

    # tangente unitare prin diferente centrale
    prev_pts = np.roll(centerline, 1, axis=0)
    next_pts = np.roll(centerline, -1, axis=0)
    raw_tangents = next_pts - prev_pts
    tangents = raw_tangents / np.linalg.norm(raw_tangents, axis=1, keepdims=True)

    # normalele spre stanga sensului de mers (spre interiorul circuitului)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    # curbura cu semn (rad/m)
    angles = np.arctan2(tangents[:, 1], tangents[:, 0])
    diff_angle = np.roll(angles, -1) - np.roll(angles, 1)
    diff_angle = (diff_angle + np.pi) % (2.0 * np.pi) - np.pi
    ds = total_length / num_samples
    curvature = diff_angle / (2.0 * ds)

    # liniile albe stanga (interior) si dreapta (exterior)
    left_border = centerline + half_width * normals
    right_border = centerline - half_width * normals

    gate_indices = np.linspace(0, num_samples, num_gates, endpoint=False, dtype=int)

    return Track(
        centerline=centerline,
        tangents=tangents,
        normals=normals,
        curvature=curvature,
        s=s,
        total_length=total_length,
        half_width=half_width,
        left_border=left_border,
        right_border=right_border,
        gate_indices=gate_indices,
    )


def has_self_intersections(polyline):
    """Verifica daca o polilinie inchisa are segmente care se taie"""

    n = len(polyline)

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def segments_cross(a, b, c, d):
        o1 = orient(a, b, c)
        o2 = orient(a, b, d)
        o3 = orient(c, d, a)
        o4 = orient(c, d, b)
        return (o1 * o2 < 0) and (o3 * o4 < 0)

    for i in range(n):
        a = polyline[i]
        b = polyline[(i + 1) % n]

        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue

            c = polyline[j]
            d = polyline[(j + 1) % n]

            if segments_cross(a, b, c, d):
                return True

    return False


def plot_track(track):
    """Deseneaza circuitul, limitele albe si portile numerotate"""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#2b2d30")
    ax.set_facecolor("#2b2d30")

    left = np.vstack([track.left_border, track.left_border[0]])
    right = np.vstack([track.right_border, track.right_border[0]])
    center = np.vstack([track.centerline, track.centerline[0]])

    # sensul e antiorar: marginea dreapta e exteriorul, stanga e interiorul
    ax.fill(right[:, 0], right[:, 1], color="#4a4e54", edgecolor="none", zorder=1)
    ax.fill(left[:, 0], left[:, 1], color="#2b2d30", edgecolor="none", zorder=1)

    ax.plot(left[:, 0], left[:, 1], color="white", linewidth=1.8, zorder=2, label="limite pista")
    ax.plot(right[:, 0], right[:, 1], color="white", linewidth=1.8, zorder=2)
    ax.plot(center[:, 0], center[:, 1], color="#b0b5bb", linestyle="--", linewidth=0.9, zorder=2, label="ax central")

    # porti obligatorii numerotate
    for gate_nr, idx in enumerate(track.gate_indices):
        p_left = track.left_border[idx]
        p_right = track.right_border[idx]

        color = "#00e676" if gate_nr == 0 else "#ffca28"
        lw = 2.6 if gate_nr == 0 else 1.4
        ax.plot([p_left[0], p_right[0]], [p_left[1], p_right[1]], color=color, linewidth=lw, zorder=3)

        label_pos = track.centerline[idx] + (track.half_width + 9.0) * track.normals[idx]
        ax.text(label_pos[0], label_pos[1], str(gate_nr), color="white", fontsize=8, ha="center", va="center", zorder=4)

    # sageata cu sensul de mers la start
    start = track.centerline[0]
    direction = track.tangents[0] * 25.0
    ax.arrow(start[0], start[1], direction[0], direction[1], head_width=4.5, color="#00e676", zorder=5)

    ax.set_aspect("equal")
    ax.set_title(f"Circuit F1 ({track.total_length:.1f} m, latime {track.half_width * 2:.1f} m)", color="white")
    ax.tick_params(colors="white")
    ax.set_xlabel("x (m)", color="white")
    ax.set_ylabel("y (m)", color="white")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    track = build_f1_track()
    min_radius = 1.0 / float(np.max(np.abs(track.curvature)))

    print(f"lungime totala: {track.total_length:.1f} m")
    print(f"latime pista: {track.half_width * 2:.1f} m")
    print(f"raza minima viraj: {min_radius:.1f} m")
    print("autointersectii ax central:", has_self_intersections(track.centerline))
    print("autointersectii margine stanga:", has_self_intersections(track.left_border))
    print("autointersectii margine dreapta:", has_self_intersections(track.right_border))
    print("nr porti:", len(track.gate_indices))

    plot_track(track)