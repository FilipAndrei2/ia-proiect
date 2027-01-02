import argparse
import os
import numpy as np
import pygame

from parking_env import build_parallel_parking_env, obstacle_corners, rect_corners, spot_corners
from parking_simulation import CarConfig, ParkingSimulator, evaluate_parking_status

DEFAULT_REPLAY_FILE = os.path.join("results", "parking_best.npz")
WIN_W, WIN_H = 1280, 760

BG_COLOR = (38, 41, 45)
SIDEWALK_COLOR = (62, 66, 72)
ASPHALT_COLOR = (74, 78, 84)
CURB_COLOR = (175, 180, 188)
WHITE = (245, 245, 245)
LINE_COLOR = (0, 210, 115)
CAR_COLOR = (229, 57, 53)
PARKED_CAR_COLOR = (92, 118, 145)
GLASS_COLOR = (40, 48, 58)
YELLOW = (255, 202, 40)
RED = (255, 70, 70)
HEADLIGHT_COLOR = (255, 245, 190)
TEXT_MUTED = (190, 195, 205)


def fit_camera(env):
    """Calculeaza centrul si scara astfel incat intreaga strada sa incapa in fereastra"""

    lo_x = env.road_x_min - 0.8
    hi_x = env.road_x_max + 0.8
    lo_y = env.road_y_min - 1.6
    hi_y = env.road_y_max + 1.2

    scale = min((WIN_W - 80) / (hi_x - lo_x), (WIN_H - 180) / (hi_y - lo_y))
    return float(0.5 * (lo_x + hi_x)), float(0.5 * (lo_y + hi_y)), float(scale)


def world_to_screen(pts, cam_x, cam_y, scale):
    """Converteste metri (y in sus) in pixeli (y in jos)"""

    arr = np.asarray(pts, dtype=float)
    sx = WIN_W * 0.5 + (arr[..., 0] - cam_x) * scale
    sy = WIN_H * 0.5 - (arr[..., 1] - cam_y) * scale
    return np.stack([sx, sy], axis=-1)


def draw_dashed_line(screen, start_m, end_m, color, cam_x, cam_y, scale, dash_m=1.2, gap_m=0.9, width=2):
    """Deseneaza o linie punctata intre doua puncte date in metri"""

    p0 = np.asarray(start_m, dtype=float)
    p1 = np.asarray(end_m, dtype=float)
    vec = p1 - p0
    total = float(np.linalg.norm(vec))
    if total < 1e-6:
        return

    direction = vec / total
    dist = 0.0
    while dist < total:
        a = p0 + direction * dist
        b = p0 + direction * min(total, dist + dash_m)
        pa = world_to_screen(a, cam_x, cam_y, scale).tolist()
        pb = world_to_screen(b, cam_x, cam_y, scale).tolist()
        pygame.draw.line(screen, color, pa, pb, width)
        dist += dash_m + gap_m


def draw_environment(screen, env, spot_color, cam_x, cam_y, scale, font):
    """Deseneaza trotuarele, asfaltul, marcajele si locul tinta de parcare"""

    road_poly = world_to_screen(
        [
            [env.road_x_min, env.road_y_min],
            [env.road_x_max, env.road_y_min],
            [env.road_x_max, env.road_y_max],
            [env.road_x_min, env.road_y_max],
        ],
        cam_x,
        cam_y,
        scale,
    )
    pygame.draw.polygon(screen, ASPHALT_COLOR, road_poly.tolist())

    # trotuar jos si bordura opusa sus
    sw_bottom = world_to_screen(
        [
            [env.road_x_min, env.road_y_min - 1.5],
            [env.road_x_max, env.road_y_min - 1.5],
            [env.road_x_max, env.road_y_min],
            [env.road_x_min, env.road_y_min],
        ],
        cam_x,
        cam_y,
        scale,
    )
    sw_top = world_to_screen(
        [
            [env.road_x_min, env.road_y_max],
            [env.road_x_max, env.road_y_max],
            [env.road_x_max, env.road_y_max + 1.0],
            [env.road_x_min, env.road_y_max + 1.0],
        ],
        cam_x,
        cam_y,
        scale,
    )
    pygame.draw.polygon(screen, SIDEWALK_COLOR, sw_bottom.tolist())
    pygame.draw.polygon(screen, SIDEWALK_COLOR, sw_top.tolist())

    # conturul drumului (borduri si capetele sectorului)
    pygame.draw.lines(screen, CURB_COLOR, True, road_poly.tolist(), 3)

    # linia benzii de parcare si axul intrerupt al strazii
    draw_dashed_line(
        screen,
        [env.road_x_min, env.bay_y_top],
        [env.road_x_max, env.bay_y_top],
        TEXT_MUTED,
        cam_x,
        cam_y,
        scale,
        dash_m=0.8,
        gap_m=0.6,
        width=1,
    )
    draw_dashed_line(
        screen,
        [env.road_x_min, env.lane_divider_y],
        [env.road_x_max, env.lane_divider_y],
        WHITE,
        cam_x,
        cam_y,
        scale,
        dash_m=1.4,
        gap_m=1.0,
        width=2,
    )

    # locul de parcare tinta
    s_corners = world_to_screen(spot_corners(env.spot), cam_x, cam_y, scale)
    pygame.draw.lines(screen, spot_color, True, s_corners.tolist(), 3)

    # sageata de orientare in interiorul locului
    center = np.array([env.spot.x, env.spot.y])
    fwd = np.array([np.cos(env.spot.heading), np.sin(env.spot.heading)])
    a = world_to_screen(center - fwd * 1.1, cam_x, cam_y, scale).tolist()
    b = world_to_screen(center + fwd * 1.1, cam_x, cam_y, scale).tolist()
    pygame.draw.line(screen, spot_color, a, b, 2)

    left_n = np.array([-fwd[1], fwd[0]])
    head_l = world_to_screen(center + fwd * 0.65 + left_n * 0.35, cam_x, cam_y, scale).tolist()
    head_r = world_to_screen(center + fwd * 0.65 - left_n * 0.35, cam_x, cam_y, scale).tolist()
    pygame.draw.line(screen, spot_color, b, head_l, 2)
    pygame.draw.line(screen, spot_color, b, head_r, 2)

    p_label = font.render("P", True, spot_color)
    label_pos = world_to_screen([env.spot.x, env.spot.y - 0.75], cam_x, cam_y, scale)
    screen.blit(p_label, (label_pos[0] - p_label.get_width() * 0.5, label_pos[1] - p_label.get_height() * 0.5))


def draw_vehicle(
    screen,
    x,
    y,
    heading,
    length,
    width,
    body_color,
    cam_x,
    cam_y,
    scale,
    wheels=None,
    steer=0.0,
    braking=False,
    reversing=False,
    colliding=False,
):
    """Deseneaza o masina vazuta de sus, cu parbriz, lumini si roti orientabile"""

    c = np.cos(heading)
    s = np.sin(heading)
    fwd = np.array([c, s])
    left = np.array([-s, c])
    center = np.array([x, y])

    # rotile se deseneaza sub caroserie ca sa se vada bine bracajul
    if wheels is not None:
        for i in range(4):
            w_heading = heading + steer if i < 2 else heading
            tire = world_to_screen(rect_corners(wheels[i, 0], wheels[i, 1], w_heading, 0.66, 0.24), cam_x, cam_y, scale)
            pygame.draw.polygon(screen, (25, 27, 30), tire.tolist())

    body = world_to_screen(rect_corners(x, y, heading, length, width), cam_x, cam_y, scale)
    pygame.draw.polygon(screen, body_color, body.tolist())
    outline_color = RED if colliding else (20, 22, 26)
    pygame.draw.lines(screen, outline_color, True, body.tolist(), 3 if colliding else 1)

    # parbriz si luneta ca sa se distinga usor fata de spate
    windshield_c = center + fwd * (length * 0.16)
    rear_glass_c = center - fwd * (length * 0.23)
    ws = world_to_screen(rect_corners(windshield_c[0], windshield_c[1], heading, length * 0.20, width * 0.78), cam_x, cam_y, scale)
    rg = world_to_screen(rect_corners(rear_glass_c[0], rear_glass_c[1], heading, length * 0.14, width * 0.74), cam_x, cam_y, scale)
    pygame.draw.polygon(screen, GLASS_COLOR, ws.tolist())
    pygame.draw.polygon(screen, GLASS_COLOR, rg.tolist())

    # faruri fata
    lamp_r = max(2, int(0.11 * scale))
    for side in (-1.0, 1.0):
        hl = center + fwd * (length * 0.48) + left * (side * width * 0.34)
        pygame.draw.circle(screen, HEADLIGHT_COLOR, world_to_screen(hl, cam_x, cam_y, scale).astype(int).tolist(), lamp_r)

        # stopuri spate: rosu aprins la franare, alb la mers inapoi
        if reversing:
            tl_color = WHITE
        elif braking:
            tl_color = (255, 50, 50)
        else:
            tl_color = (140, 25, 25)
        tl = center - fwd * (length * 0.48) + left * (side * width * 0.34)
        pygame.draw.circle(screen, tl_color, world_to_screen(tl, cam_x, cam_y, scale).astype(int).tolist(), lamp_r)


def draw_obstacles(screen, env, cam_x, cam_y, scale):
    """Deseneaza masinile parcate si eventualele obstacole statice"""

    for obs in env.obstacles:
        if obs.kind == "car":
            draw_vehicle(
                screen,
                obs.x,
                obs.y,
                obs.heading,
                obs.length,
                obs.width,
                PARKED_CAR_COLOR,
                cam_x,
                cam_y,
                scale,
            )
        else:
            poly = world_to_screen(obstacle_corners(obs), cam_x, cam_y, scale)
            pygame.draw.polygon(screen, YELLOW, poly.tolist())


def run_viewer(replay_path=None):
    """Ruleaza simulatorul de parcare in mod manual sau in mod replay din npz"""

    env = build_parallel_parking_env()
    car = CarConfig()

    replay_data = None
    if replay_path is not None:
        if not os.path.exists(replay_path):
            raise FileNotFoundError(f"Nu exista fisierul de replay: {replay_path}")
        replay_data = np.load(replay_path)

    replay_mode = replay_data is not None

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    title = "Parking Viewer - replay DE" if replay_mode else "Parking Simulator - control manual"
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    small_font = pygame.font.SysFont("consolas", 13)

    cam_x, cam_y, scale = fit_camera(env)
    follow = False
    dragging = False
    running = True

    def zoom_at(factor, mx, my):
        nonlocal cam_x, cam_y, scale
        wx = cam_x + (mx - WIN_W * 0.5) / scale
        wy = cam_y - (my - WIN_H * 0.5) / scale
        scale = float(np.clip(scale * factor, 12.0, 90.0))
        cam_x = wx - (mx - WIN_W * 0.5) / scale
        cam_y = wy + (my - WIN_H * 0.5) / scale

    sim = ParkingSimulator(env, car=car, dt=0.05)
    trail = [(sim.state.x, sim.state.y)]

    # variabile folosite in modul replay
    if replay_mode:
        positions = replay_data["positions"]
        headings = replay_data["headings"]
        speeds = replay_data["speeds"]
        steers = replay_data["steers"]
        times = replay_data["times"]
        wheels_arr = replay_data["wheels"]
        n_pts = len(positions)
        total_t = float(times[-1]) if n_pts > 1 else 0.0
        sim_time = 0.0
        playback = 1.0
        paused = False
        idx = 0

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_f:
                    follow = not follow
                elif event.key == pygame.K_c:
                    cam_x, cam_y, scale = fit_camera(env)
                    follow = False
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    zoom_at(1.2, WIN_W * 0.5, WIN_H * 0.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    zoom_at(1.0 / 1.2, WIN_W * 0.5, WIN_H * 0.5)
                elif event.key == pygame.K_r:
                    if replay_mode:
                        cam_x, cam_y, scale = fit_camera(env)
                        follow = False
                    else:
                        sim.reset()
                        trail = [(sim.state.x, sim.state.y)]
                elif replay_mode:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key in (pygame.K_RIGHT, pygame.K_LEFT):
                        paused = True
                        idx = (idx + (1 if event.key == pygame.K_RIGHT else -1)) % n_pts
                        sim_time = float(times[idx])
                    elif event.key == pygame.K_UP:
                        playback = min(playback * 2.0, 2.0)
                    elif event.key == pygame.K_DOWN:
                        playback = max(playback * 0.5, 0.25)
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                zoom_at(1.15 if event.y > 0 else 1.0 / 1.15, mx, my)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
                follow = False
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                cam_x -= event.rel[0] / scale
                cam_y += event.rel[1] / scale

        braking = False
        if replay_mode:
            if not paused and total_t > 0.0:
                sim_time = (sim_time + dt * playback) % total_t
                idx = int(np.clip(np.searchsorted(times, sim_time, side="right") - 1, 0, n_pts - 1))

            from parking_simulation import CarState

            cur_state = CarState(
                x=float(positions[idx, 0]),
                y=float(positions[idx, 1]),
                heading=float(headings[idx]),
                speed=float(speeds[idx]),
                steer=float(steers[idx]),
            )
            cur_wheels = wheels_arr[idx]
            status = evaluate_parking_status(cur_state, env, car)
            cur_time = float(times[idx])
        else:
            keys = pygame.key.get_pressed()
            accel_cmd = 0.0
            steer_cmd = 0.0
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                accel_cmd += 1.0
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                accel_cmd -= 1.0
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                steer_cmd += 1.0
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                steer_cmd -= 1.0
            space_brake = keys[pygame.K_SPACE]

            braking = space_brake or (accel_cmd < 0 and sim.state.speed > 0.05) or (accel_cmd > 0 and sim.state.speed < -0.05)
            sim.dt = dt if dt > 0.0 else 0.016
            cur_state, status = sim.step(accel_cmd, steer_cmd, brake=space_brake)
            cur_wheels = sim.get_wheels()
            cur_time = sim.time

            if np.hypot(cur_state.x - trail[-1][0], cur_state.y - trail[-1][1]) >= 0.08:
                trail.append((cur_state.x, cur_state.y))
                if len(trail) > 600:
                    trail.pop(0)

        if follow:
            cam_x, cam_y = cur_state.x, cur_state.y

        if status.collided:
            status_text = f"COLIZIUNE ({status.hit_name})"
            st_color = RED
            spot_color = RED
        elif status.parked:
            status_text = "PARCAT CORECT"
            st_color = LINE_COLOR
            spot_color = LINE_COLOR
        elif status.corners_inside > 0:
            status_text = f"IN MANEVRA ({status.corners_inside}/4 colturi)"
            st_color = YELLOW
            spot_color = YELLOW
        else:
            status_text = "IN MANEVRA"
            st_color = TEXT_MUTED
            spot_color = WHITE

        screen.fill(BG_COLOR)
        draw_environment(screen, env, spot_color, cam_x, cam_y, scale, font)

        if replay_mode and len(positions) >= 2:
            pygame.draw.lines(screen, LINE_COLOR, False, world_to_screen(positions, cam_x, cam_y, scale).tolist(), 2)
        elif len(trail) >= 2:
            pygame.draw.lines(screen, LINE_COLOR, False, world_to_screen(trail, cam_x, cam_y, scale).tolist(), 2)

        draw_obstacles(screen, env, cam_x, cam_y, scale)
        draw_vehicle(
            screen,
            cur_state.x,
            cur_state.y,
            cur_state.heading,
            car.length,
            car.width,
            CAR_COLOR,
            cam_x,
            cam_y,
            scale,
            wheels=cur_wheels,
            steer=cur_state.steer,
            braking=braking,
            reversing=cur_state.speed < -0.05,
            colliding=status.collided,
        )

        if replay_mode:
            tags = ("  [PAUZA]" if paused else "") + ("  [URMARIRE]" if follow else "")
            line1 = f"Timp: {cur_time:5.2f} / {total_t:.2f} s  |  Viteza: {cur_state.speed * 3.6:5.1f} km/h  |  Volan: {np.rad2deg(cur_state.steer):+5.1f} deg{tags}"
            hint = "Space: pauza | Stanga/Dreapta: pas | Sus/Jos: viteza | Rotita/+/-: zoom | Drag: muta | F: urmareste | R/C: reset camera | Esc: iesire"
        else:
            tag = "  [URMARIRE]" if follow else ""
            line1 = f"Timp: {cur_time:5.2f} s  |  Viteza: {cur_state.speed * 3.6:5.1f} km/h  |  Volan: {np.rad2deg(cur_state.steer):+5.1f} deg{tag}"
            hint = "W/S sau Sus/Jos: acceleratie/frana/marsarier | A/D sau Stanga/Dreapta: volan | Space: frana | R: reset | C: reset camera | F: urmareste | Esc: iesire"

        hud = [
            (line1, WHITE),
            (f"Status: {status_text}", st_color),
            (
                f"Eroare pozitie: dx={status.x_error:+.2f} m, dy={status.y_error:+.2f} m  |  "
                f"Unghi: {np.rad2deg(status.heading_error):4.1f} deg  |  Colturi in loc: {status.corners_inside}/4  |  Zoom: {scale:.1f} px/m",
                TEXT_MUTED,
            ),
        ]
        for i, (text, color) in enumerate(hud):
            screen.blit(font.render(text, True, color), (18, 14 + i * 24))

        screen.blit(small_font.render(hint, True, TEXT_MUTED), (18, WIN_H - 28))
        pygame.display.flip()

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Simulator parcare laterala")
    parser.add_argument(
        "--replay",
        nargs="?",
        const=DEFAULT_REPLAY_FILE,
        default=None,
        help="Ruleaza replay dintr un fisier npz salvat de optimizator",
    )
    args = parser.parse_args()
    run_viewer(replay_path=args.replay)


if __name__ == "__main__":
    main()