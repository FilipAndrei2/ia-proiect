from dataclasses import dataclass
import os
import numpy as np

from parking_env import obstacle_corners, rect_corners


@dataclass
class CarConfig:
    length: float = 4.4
    width: float = 1.85
    wheelbase: float = 2.7
    wheel_track: float = 1.6
    max_steer: float = float(np.deg2rad(35.0))
    max_steer_rate: float = float(np.deg2rad(65.0))
    max_speed: float = 6.0
    max_reverse_speed: float = -3.0
    max_acc: float = 2.5
    max_reverse_acc: float = 1.8
    max_brake: float = 5.0
    drag_decel: float = 1.0


@dataclass
class CarState:
    x: float
    y: float
    heading: float
    speed: float = 0.0
    steer: float = 0.0


@dataclass
class ParkingStatus:
    parked: bool
    pos_error: float
    x_error: float
    y_error: float
    heading_error: float
    corners_inside: int
    hit_obstacle: bool
    hit_boundary: bool
    hit_name: str

    @property
    def collided(self):
        return self.hit_obstacle or self.hit_boundary


@dataclass
class ParkingSimResult:
    positions: np.ndarray
    headings: np.ndarray
    speeds: np.ndarray
    steers: np.ndarray
    accels: np.ndarray
    times: np.ndarray
    wheels: np.ndarray
    collision_mask: np.ndarray
    collided: bool
    collision_count: int
    parked: bool
    final_pos_error: float
    final_x_error: float
    final_y_error: float
    final_heading_error: float
    final_speed: float
    corners_inside_spot: int
    direction_changes: int
    total_distance: float


def wrap_angle(angle):
    """Aduce un unghi in intervalul [-pi, pi)"""

    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def compute_wheel_positions(x, y, heading, car):
    """Pozitiile celor 4 roti: fata stanga, fata dreapta, spate stanga, spate dreapta"""

    half_l = car.wheelbase * 0.5
    half_t = car.wheel_track * 0.5

    c = np.cos(heading)
    s = np.sin(heading)

    fwd_x = c * half_l
    fwd_y = s * half_l
    left_x = -s * half_t
    left_y = c * half_t

    return np.array(
        [
            [x + fwd_x + left_x, y + fwd_y + left_y],
            [x + fwd_x - left_x, y + fwd_y - left_y],
            [x - fwd_x + left_x, y - fwd_y + left_y],
            [x - fwd_x - left_x, y - fwd_y - left_y],
        ],
        dtype=float,
    )


def polygons_overlap(corners_a, corners_b):
    """Verifica suprapunerea a doua dreptunghiuri rotite prin teorema axelor separatoare (SAT)"""

    axes = (
        corners_a[1] - corners_a[0],
        corners_a[2] - corners_a[1],
        corners_b[1] - corners_b[0],
        corners_b[2] - corners_b[1],
    )

    for axis in axes:
        proj_a = corners_a @ axis
        proj_b = corners_b @ axis
        if proj_a.max() <= proj_b.min() or proj_b.max() <= proj_a.min():
            return False

    return True


def count_corners_inside_rect(corners, rx, ry, heading, length, width):
    """Numara cate dintre cele 4 colturi ale masinii sunt in interiorul locului tinta"""

    dx = corners[:, 0] - rx
    dy = corners[:, 1] - ry
    c = np.cos(heading)
    s = np.sin(heading)

    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c
    inside = (np.abs(local_x) <= length * 0.5) & (np.abs(local_y) <= width * 0.5)
    return int(np.sum(inside))


def check_collision(state, env, car):
    """Verifica coliziunile masinii cu obstacolele si cu limitele drumului"""

    corners = rect_corners(state.x, state.y, state.heading, car.length, car.width)
    hit_obs = False
    hit_bound = False
    names = []

    for obs in env.obstacles:
        if polygons_overlap(corners, obstacle_corners(obs)):
            hit_obs = True
            names.append(obs.name)

    if np.any(corners[:, 1] < env.road_y_min):
        hit_bound = True
        names.append("bordura jos")
    elif np.any(corners[:, 1] > env.road_y_max):
        hit_bound = True
        names.append("bordura sus")

    if np.any(corners[:, 0] < env.road_x_min):
        hit_bound = True
        names.append("limita stanga")
    elif np.any(corners[:, 0] > env.road_x_max):
        hit_bound = True
        names.append("limita dreapta")

    return hit_obs, hit_bound, ", ".join(names)


def step_car(state, accel_cmd, steer_cmd, dt, car=None, brake=False, use_steer_rate=True):
    """Avanseaza starea masinii cu un pas dt folosind modelul cinematic bicycle"""

    if dt <= 0.0:
        raise ValueError("dt trebuie sa fie > 0")

    if car is None:
        car = CarConfig()

    steer_cmd = float(np.clip(steer_cmd, -1.0, 1.0))
    target_steer = steer_cmd * car.max_steer

    if use_steer_rate:
        max_delta = car.max_steer_rate * dt
        steer_new = state.steer + float(np.clip(target_steer - state.steer, -max_delta, max_delta))
    else:
        steer_new = target_steer

    accel_cmd = float(np.clip(accel_cmd, -1.0, 1.0))
    v = state.speed

    if brake:
        decel = car.max_brake * dt
        v_new = 0.0 if abs(v) <= decel else v - float(np.sign(v)) * decel
    elif abs(accel_cmd) < 1e-4:
        decel = car.drag_decel * dt
        v_new = 0.0 if abs(v) <= decel else v - float(np.sign(v)) * decel
    elif accel_cmd > 0.0:
        if v < 0.0:
            # franare din mers inapoi, fara sa treaca brusc in fata
            v_new = min(0.0, v + accel_cmd * car.max_brake * dt)
        else:
            v_new = min(car.max_speed, v + accel_cmd * car.max_acc * dt)
    else:
        if v > 0.0:
            # franare din mers inainte, fara sa treaca brusc inapoi
            v_new = max(0.0, v + accel_cmd * car.max_brake * dt)
        else:
            v_new = max(car.max_reverse_speed, v + accel_cmd * car.max_reverse_acc * dt)

    v_avg = 0.5 * (v + v_new)
    half_l = car.wheelbase * 0.5
    c0 = np.cos(state.heading)
    s0 = np.sin(state.heading)

    # integrare pe axa spate, unde nu apare derapaj lateral
    rx = state.x - half_l * c0
    ry = state.y - half_l * s0

    if abs(steer_new) < 1e-5:
        rx_new = rx + v_avg * dt * c0
        ry_new = ry + v_avg * dt * s0
        heading_new = state.heading
    else:
        turn_radius = car.wheelbase / np.tan(steer_new)
        omega = v_avg / turn_radius
        heading_new = state.heading + omega * dt
        rx_new = rx + turn_radius * (np.sin(heading_new) - s0)
        ry_new = ry - turn_radius * (np.cos(heading_new) - c0)

    heading_new = float(wrap_angle(heading_new))
    c1 = np.cos(heading_new)
    s1 = np.sin(heading_new)

    x_new = float(rx_new + half_l * c1)
    y_new = float(ry_new + half_l * s1)

    return CarState(
        x=x_new,
        y=y_new,
        heading=heading_new,
        speed=float(v_new),
        steer=float(steer_new),
    )


def evaluate_parking_status(
    state,
    env,
    car=None,
    heading_tol=np.deg2rad(8.0),
    speed_tol=0.15,
):
    """Evalueaza daca masina este parcata corect in locul tinta"""

    if car is None:
        car = CarConfig()

    spot = env.spot
    corners = rect_corners(state.x, state.y, state.heading, car.length, car.width)
    corners_inside = count_corners_inside_rect(
        corners,
        spot.x,
        spot.y,
        spot.heading,
        spot.length,
        spot.width,
    )

    x_err = float(state.x - spot.x)
    y_err = float(state.y - spot.y)
    pos_err = float(np.hypot(x_err, y_err))
    heading_err = float(abs(wrap_angle(state.heading - spot.heading)))

    hit_obs, hit_bound, hit_name = check_collision(state, env, car)
    collided = hit_obs or hit_bound

    parked = (
        not collided
        and corners_inside == 4
        and heading_err <= heading_tol
        and abs(state.speed) <= speed_tol
    )

    return ParkingStatus(
        parked=parked,
        pos_error=pos_err,
        x_error=x_err,
        y_error=y_err,
        heading_error=heading_err,
        corners_inside=corners_inside,
        hit_obstacle=hit_obs,
        hit_boundary=hit_bound,
        hit_name=hit_name,
    )


class ParkingSimulator:
    """Interfata pas cu pas pentru testare manuala sau rulare dintr un evaluator"""

    def __init__(self, env, car=None, dt=0.05, use_steer_rate=True):
        self.env = env
        self.car = car if car is not None else CarConfig()
        self.dt = float(dt)
        self.use_steer_rate = use_steer_rate
        self.state = self.reset()
        self.time = 0.0
        self.was_colliding = False

    def reset(self):
        """Readuce masina la pozitia de start"""

        self.state = CarState(
            x=self.env.start_x,
            y=self.env.start_y,
            heading=self.env.start_heading,
            speed=0.0,
            steer=0.0,
        )
        self.time = 0.0
        self.was_colliding = False
        return self.state

    def step(self, accel_cmd, steer_cmd, brake=False, stop_speed_on_hit=True):
        """Executa un pas de simulare si returneaza starea si statusul curent"""

        self.state = step_car(
            self.state,
            accel_cmd=accel_cmd,
            steer_cmd=steer_cmd,
            dt=self.dt,
            car=self.car,
            brake=brake,
            use_steer_rate=self.use_steer_rate,
        )
        self.time += self.dt

        status = evaluate_parking_status(self.state, self.env, self.car)
        if stop_speed_on_hit and status.collided and not self.was_colliding:
            # la primul impact oprim viteza ca sa simti contactul, dar poti iesi inapoi
            self.state.speed = 0.0
        self.was_colliding = status.collided

        return self.state, status

    def get_corners(self):
        return rect_corners(
            self.state.x,
            self.state.y,
            self.state.heading,
            self.car.length,
            self.car.width,
        )

    def get_wheels(self):
        return compute_wheel_positions(
            self.state.x,
            self.state.y,
            self.state.heading,
            self.car,
        )


def simulate_commands(
    env,
    commands,
    dt=0.05,
    car=None,
    use_steer_rate=True,
    stop_on_collision=False,
    heading_tol=np.deg2rad(8.0),
    speed_tol=0.15,
):
    """Ruleaza o secventa de comenzi (accel_cmd, steer_cmd) in [-1, 1] si returneaza traiectoria"""

    if car is None:
        car = CarConfig()

    cmds = np.asarray(commands, dtype=float)
    if cmds.ndim != 2 or cmds.shape[1] != 2 or len(cmds) == 0:
        raise ValueError("commands trebuie sa aiba forma (N, 2) cu N >= 1")

    state = CarState(
        x=env.start_x,
        y=env.start_y,
        heading=env.start_heading,
        speed=0.0,
        steer=0.0,
    )

    positions = [(state.x, state.y)]
    headings = [state.heading]
    speeds = [state.speed]
    steers = [state.steer]
    accels = [0.0]
    times = [0.0]
    wheels = [compute_wheel_positions(state.x, state.y, state.heading, car)]

    hit_obs, hit_bound, _ = check_collision(state, env, car)
    collision_mask = [hit_obs or hit_bound]

    last_dir = 0
    direction_changes = 0
    total_distance = 0.0

    for step_idx, (raw_accel, raw_steer) in enumerate(cmds, start=1):
        prev_x, prev_y = state.x, state.y
        accel_cmd = float(np.clip(raw_accel, -1.0, 1.0))
        steer_cmd = float(np.clip(raw_steer, -1.0, 1.0))

        state = step_car(
            state,
            accel_cmd=accel_cmd,
            steer_cmd=steer_cmd,
            dt=dt,
            car=car,
            use_steer_rate=use_steer_rate,
        )

        total_distance += float(np.hypot(state.x - prev_x, state.y - prev_y))

        if abs(state.speed) > 0.05:
            cur_dir = 1 if state.speed > 0.0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                direction_changes += 1
            last_dir = cur_dir

        hit_obs, hit_bound, _ = check_collision(state, env, car)
        hit = hit_obs or hit_bound

        positions.append((state.x, state.y))
        headings.append(state.heading)
        speeds.append(state.speed)
        steers.append(state.steer)
        accels.append(accel_cmd)
        times.append(step_idx * dt)
        wheels.append(compute_wheel_positions(state.x, state.y, state.heading, car))
        collision_mask.append(hit)

        if stop_on_collision and hit:
            break

    col_arr = np.array(collision_mask, dtype=bool)
    status = evaluate_parking_status(
        state,
        env,
        car=car,
        heading_tol=heading_tol,
        speed_tol=speed_tol,
    )

    return ParkingSimResult(
        positions=np.array(positions, dtype=float),
        headings=np.array(headings, dtype=float),
        speeds=np.array(speeds, dtype=float),
        steers=np.array(steers, dtype=float),
        accels=np.array(accels, dtype=float),
        times=np.array(times, dtype=float),
        wheels=np.array(wheels, dtype=float),
        collision_mask=col_arr,
        collided=bool(np.any(col_arr)),
        collision_count=int(np.sum(col_arr)),
        parked=status.parked,
        final_pos_error=status.pos_error,
        final_x_error=status.x_error,
        final_y_error=status.y_error,
        final_heading_error=status.heading_error,
        final_speed=float(state.speed),
        corners_inside_spot=status.corners_inside,
        direction_changes=direction_changes,
        total_distance=total_distance,
    )


def save_parking_result(res, out_path, extra=None):
    """Salveaza o rulare de parcare intr un fisier npz pentru parking_viewer"""

    folder = os.path.dirname(out_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    payload = dict(
        positions=res.positions,
        headings=res.headings,
        speeds=res.speeds,
        steers=res.steers,
        accels=res.accels,
        times=res.times,
        wheels=res.wheels,
        collision_mask=res.collision_mask,
        collided=res.collided,
        collision_count=res.collision_count,
        parked=res.parked,
        final_pos_error=res.final_pos_error,
        final_x_error=res.final_x_error,
        final_y_error=res.final_y_error,
        final_heading_error=res.final_heading_error,
        final_speed=res.final_speed,
        corners_inside_spot=res.corners_inside_spot,
        direction_changes=res.direction_changes,
        total_distance=res.total_distance,
    )
    if extra:
        payload.update(extra)

    np.savez(out_path, **payload)


if __name__ == "__main__":
    from parking_env import build_parallel_parking_env

    env = build_parallel_parking_env()
    car = CarConfig()
    dt = 0.05

    # verificare geometrica rapida: manevra clasica in S cu spatele la bracaj maxim
    r_turn = car.wheelbase / np.tan(car.max_steer)
    dy = env.start_y - env.spot.y
    half_angle = float(np.arccos(np.clip(1.0 - dy / (2.0 * r_turn), -1.0, 1.0)))

    sim = ParkingSimulator(env, car=car, dt=dt, use_steer_rate=False)
    cmds = []
    phase = 1
    hit_any = False

    for _ in range(300):
        if phase == 1:
            accel = -0.6 if sim.state.speed > -1.2 else 0.0
            steer = -1.0
            _, st = sim.step(accel, steer, stop_speed_on_hit=False)
            cmds.append((accel, steer))
            if sim.state.heading >= half_angle:
                phase = 2
        elif phase == 2:
            accel = -0.6 if sim.state.speed > -1.2 else 0.0
            steer = 1.0
            _, st = sim.step(accel, steer, stop_speed_on_hit=False)
            cmds.append((accel, steer))
            if sim.state.heading <= 0.01:
                phase = 3
        else:
            _, st = sim.step(0.0, 0.0, brake=True, stop_speed_on_hit=False)
            cmds.append((0.0, 0.0))
            if abs(sim.state.speed) == 0.0:
                break

        hit_any = hit_any or st.collided

    final_st = evaluate_parking_status(sim.state, env, car)
    print(f"1) manevra S in {len(cmds)} pasi ({len(cmds) * dt:.2f} s):")
    print(f"   parcat={final_st.parked}, coliziuni={hit_any}, colturi_in_loc={final_st.corners_inside}/4")
    print(f"   eroare pozitie: dx={final_st.x_error:+.3f} m, dy={final_st.y_error:+.3f} m, unghi={np.rad2deg(final_st.heading_error):.2f} deg")
    print(f"   viteza finala: {sim.state.speed:.3f} m/s")

    res = simulate_commands(env, cmds[:-10], dt=dt, car=car, use_steer_rate=False)
    print(f"2) simulate_commands: pasi={len(res.times)}, dist={res.total_distance:.2f} m, schimbari_sens={res.direction_changes}, coliziuni={res.collision_count}")