import os
import numpy as np
import pygame

from f1_track import build_f1_track

BEST_LAP_FILE = os.path.join("results", "f1_best_lap.npz")
WIN_W, WIN_H = 1280, 760

BG_COLOR = (38, 41, 45)
ASPHALT_COLOR = (74, 78, 84)
WHITE = (245, 245, 245)
STRICT_COLOR = (79, 195, 247)
LINE_COLOR = (0, 210, 115)
CAR_COLOR = (229, 57, 53)
YELLOW = (255, 202, 40)
RED = (255, 70, 70)
TEXT_MUTED = (190, 195, 205)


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
    """Calculeaza centrul si scara ca tot circuitul sa incapa in fereastra"""

    pts = np.vstack([track.left_border, track.right_border])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = min((WIN_W - 80) / (hi[0] - lo[0]), (WIN_H - 150) / (hi[1] - lo[1]))
    return float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1])), float(scale)


def world_to_screen(pts, cam_x, cam_y, scale):
    """Converteste metri (y in sus) in pixeli (y in jos)"""

    arr = np.asarray(pts, dtype=float)
    sx = WIN_W * 0.5 + (arr[..., 0] - cam_x) * scale
    sy = WIN_H * 0.5 - (arr[..., 1] - cam_y) * scale
    return np.stack([sx, sy], axis=-1)


def draw_track(screen, track, path, strict_path, cam_x, cam_y, scale):
    """Deseneaza asfaltul, marginile albe, linia de start si traseele"""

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

    pygame.draw.lines(screen, STRICT_COLOR, True, world_to_screen(strict_path, cam_x, cam_y, scale).tolist(), 1)
    pygame.draw.lines(screen, LINE_COLOR, True, world_to_screen(path, cam_x, cam_y, scale).tolist(), 2)


def draw_car(screen, center, heading, wheels, wheel_outside, outside_count, cam_x, cam_y, scale):
    """Deseneaza caroseria si cele 4 roti colorate fata de linia alba"""

    body = world_to_screen(rect_corners(center, heading, 4.2, 1.2), cam_x, cam_y, scale)
    pygame.draw.polygon(screen, CAR_COLOR, body.tolist())

    # punct pe partea din fata ca sa se vada sensul de mers
    nose = center + np.array([np.cos(heading), np.sin(heading)]) * 1.9
    pygame.draw.circle(screen, WHITE, world_to_screen(nose, cam_x, cam_y, scale).astype(int).tolist(), max(2, int(0.25 * scale)))

    # verde = pe pista, galben = afara legal (1..3), rosu = penalizare (4)
    for w in range(4):
        color = LINE_COLOR if not wheel_outside[w] else (RED if outside_count == 4 else YELLOW)
        if scale >= 7.0:
            tire = world_to_screen(rect_corners(wheels[w], heading, 0.85, 0.45), cam_x, cam_y, scale)
            pygame.draw.polygon(screen, color, tire.tolist())
        else:
            pt = world_to_screen(wheels[w], cam_x, cam_y, scale).astype(int).tolist()
            pygame.draw.circle(screen, color, pt, 3)


def main():
    """Incarca turul salvat si ruleaza animatia in Pygame"""

    if not os.path.exists(BEST_LAP_FILE):
        raise FileNotFoundError(f"Nu exista {BEST_LAP_FILE}. Ruleaza intai python f1_optimize.py")

    track = build_f1_track()
    data = np.load(BEST_LAP_FILE)

    path, headings, speeds = data["path"], data["headings"], data["speeds"]
    wheels, wheel_outside, outside_count = data["wheels"], data["wheel_outside"], data["outside_count"]
    lap_time = float(data["lap_time"])
    strict_path = data["strict_path"]
    strict_time, center_time = float(data["strict_lap_time"]), float(data["center_lap_time"])

    cum_t, total_t = compute_cumulative_times(path, speeds)
    n_pts = len(path)

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("F1 Viewer - tur optim DE")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)
    small_font = pygame.font.SysFont("consolas", 13)

    cam_x, cam_y, scale = fit_camera(track)
    sim_time, playback = 0.0, 1.0
    paused, follow, dragging, running = False, False, False, True

    def zoom_at(factor, mx, my):
        nonlocal cam_x, cam_y, scale
        wx = cam_x + (mx - WIN_W * 0.5) / scale
        wy = cam_y - (my - WIN_H * 0.5) / scale
        scale = float(np.clip(scale * factor, 1.5, 45.0))
        cam_x = wx - (mx - WIN_W * 0.5) / scale
        cam_y = wy + (my - WIN_H * 0.5) / scale

    while running:
        dt = clock.tick(60) / 1000.0
        idx = int(np.clip(np.searchsorted(cum_t, sim_time, side="right") - 1, 0, n_pts - 1))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_f:
                    follow = not follow
                elif event.key == pygame.K_r:
                    cam_x, cam_y, scale = fit_camera(track)
                    follow = False
                elif event.key in (pygame.K_RIGHT, pygame.K_LEFT):
                    paused = True
                    idx = (idx + (1 if event.key == pygame.K_RIGHT else -1)) % n_pts
                    sim_time = float(cum_t[idx])
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    zoom_at(1.25, WIN_W * 0.5, WIN_H * 0.5)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    zoom_at(0.8, WIN_W * 0.5, WIN_H * 0.5)
                elif event.key == pygame.K_UP:
                    playback = min(playback * 2.0, 2.0)
                elif event.key == pygame.K_DOWN:
                    playback = max(playback * 0.5, 0.25)
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                zoom_at(1.18 if event.y > 0 else 1.0 / 1.18, mx, my)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging, follow = True, False
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                cam_x -= event.rel[0] / scale
                cam_y += event.rel[1] / scale

        if not paused:
            sim_time = (sim_time + dt * playback) % total_t
            idx = int(np.clip(np.searchsorted(cum_t, sim_time, side="right") - 1, 0, n_pts - 1))

        if follow:
            cam_x, cam_y = float(path[idx, 0]), float(path[idx, 1])

        out_cnt = int(outside_count[idx])
        if out_cnt == 0:
            status, st_color = "pe pista (legal)", LINE_COLOR
        elif out_cnt < 4:
            status, st_color = "limita pista (legal)", YELLOW
        else:
            status, st_color = "penalizare (4 roti afara)", RED

        screen.fill(BG_COLOR)
        draw_track(screen, track, path, strict_path, cam_x, cam_y, scale)
        draw_car(screen, path[idx], headings[idx], wheels[idx], wheel_outside[idx], out_cnt, cam_x, cam_y, scale)

        tags = ("  [PAUZA]" if paused else "") + ("  [URMARIRE]" if follow else "")
        hud = [
            (f"Timp: {sim_time:5.2f} / {lap_time:.3f} s  |  Viteza: {float(speeds[idx]) * 3.6:5.1f} km/h{tags}", WHITE),
            (f"Roti afara: {out_cnt}/4 - {status}", st_color),
            (f"F1: {lap_time:.3f} s  |  Strict: {strict_time:.3f} s  |  Centru: {center_time:.3f} s  |  Zoom: {scale:.1f} px/m  |  Redare: {playback:.2f}x", TEXT_MUTED),
        ]
        for i, (text, color) in enumerate(hud):
            screen.blit(font.render(text, True, color), (18, 14 + i * 24))

        hint = "Space: pauza | Stanga/Dreapta: pas | Rotita/+/-: zoom | Drag: muta | F: urmareste | Sus/Jos: viteza | R: reset | Esc: iesire"
        screen.blit(small_font.render(hint, True, TEXT_MUTED), (18, WIN_H - 28))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()