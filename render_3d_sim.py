"""
Windows-native 3D outdoor UAV test-field renderer + live pitching/rolling Onboard Nose-Camera FPV renderer.
Zero WSL or external 3D engine installation required; pure OpenCV + NumPy + PIL perspective 3D rendering.
"""

import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def look_at_camera(cam_pos: np.ndarray, look_target: np.ndarray, up_hint=np.array([0.0, 0.0, 1.0])):
    """Return R_wc (3x3 world-to-camera) where camera +Z is forward, +X is right, +Y is down."""
    fwd = look_target - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(fwd, up_hint)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    R_wc = np.vstack([right, down, fwd])
    return R_wc


def onboard_camera_matrix(yaw: float, pitch: float, roll: float, cam_mount_up: float):
    """Exact 3D world-to-camera rotation matrix for a rigid nose-mounted camera tilted up by cam_mount_up."""
    # Effective downward pitch of optical axis = pitch - cam_mount_up
    p = pitch - cam_mount_up
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(roll), math.sin(roll)

    # World forward, right, down before roll
    fwd = np.array([cp * cy, cp * sy, -sp], dtype=np.float64)
    right0 = np.array([sy, -cy, 0.0], dtype=np.float64)
    down0 = np.cross(fwd, right0)

    # Apply body roll around optical forward axis
    right = cr * right0 + sr * down0
    down = -sr * right0 + cr * down0
    return np.vstack([right, down, fwd])


def project_3d(pts_w: np.ndarray, cam_pos: np.ndarray, R_wc: np.ndarray, fx: float, fy: float, cx: float, cy: float):
    pts = np.atleast_2d(pts_w).astype(np.float64)
    rel = (pts - cam_pos) @ R_wc.T  # (N, 3) in camera frame (X right, Y down, Z forward)
    z = rel[:, 2]
    valid = z > 0.25
    safe_z = np.where(valid, z, 0.25)
    u = fx * (rel[:, 0] / safe_z) + cx
    v = fy * (rel[:, 1] / safe_z) + cy
    return np.column_stack([u, v]), z, valid


def clip_line_3d_to_cam(p0_w, p1_w, cam_pos, R_wc, z_near=0.35):
    c0 = R_wc @ (p0_w - cam_pos)
    c1 = R_wc @ (p1_w - cam_pos)
    if c0[2] < z_near and c1[2] < z_near:
        return None
    if c0[2] < z_near:
        t = (z_near - c0[2]) / (c1[2] - c0[2] + 1e-9)
        p0_w = p0_w + t * (p1_w - p0_w)
    elif c1[2] < z_near:
        t = (z_near - c1[2]) / (c0[2] - c1[2] + 1e-9)
        p1_w = p1_w + t * (p0_w - p1_w)
    return p0_w, p1_w


def render_sky_and_ground(W: int, H: int, R_wc: np.ndarray, fx: float, fy: float, cx: float, cy: float):
    """Fast vectorized per-pixel sky gradient & grass ground plane using exact camera ray elevation!"""
    # Compute ray elevation on a fast 1/4 grid and upscale smoothly
    sw, sh = W // 4, H // 4
    us = (np.arange(sw) * 4 + 2 - cx) / fx
    vs = (np.arange(sh) * 4 + 2 - cy) / fy
    uu, vv = np.meshgrid(us, vs)
    # Camera ray in world Z component = R_wc[0,2]*u + R_wc[1,2]*v + R_wc[2,2]*1
    # Note R_wc rows are [right, down, fwd], so world Z of ray is dot(ray_cam, world_z_in_cam) = R_wc[:, 2]
    rz = R_wc[0, 2] * uu + R_wc[1, 2] * vv + R_wc[2, 2]
    norm = np.sqrt(uu * uu + vv * vv + 1.0)
    sin_el = rz / norm

    canvas_s = np.zeros((sh, sw, 3), dtype=np.uint8)
    sky_mask = sin_el >= 0.0
    # Sky: crisp azure zenith -> soft pale blue horizon
    t_sky = np.clip(sin_el / 0.55, 0.0, 1.0)
    sky_b = (232 - 52 * t_sky).astype(np.uint8)
    sky_g = (212 - 78 * t_sky).astype(np.uint8)
    sky_r = (182 - 110 * t_sky).astype(np.uint8)

    # Ground: sunlit meadow green -> distant hazy olive horizon
    t_gnd = np.clip(-sin_el / 0.45, 0.0, 1.0)
    gnd_b = (128 - 68 * t_gnd).astype(np.uint8)
    gnd_g = (158 - 44 * t_gnd).astype(np.uint8)
    gnd_r = (118 - 54 * t_gnd).astype(np.uint8)

    canvas_s[:, :, 0] = np.where(sky_mask, sky_b, gnd_b)
    canvas_s[:, :, 1] = np.where(sky_mask, sky_g, gnd_g)
    canvas_s[:, :, 2] = np.where(sky_mask, sky_r, gnd_r)

    return cv2.resize(canvas_s, (W, H), interpolation=cv2.INTER_LINEAR)


def draw_3d_quadrotor(img, pos, yaw, pitch, roll, cam_pos, R_wc, fx, fy, cx, cy, body_bgr, front_bgr, arm_len=0.75, step_idx=0):
    """Draw a 3D tilted multi-rotor quadcopter with spinning rotor discs and ground drop shadow."""
    # Ground shadow at Z=0
    shadow_p = np.array([pos[0], pos[1], 0.0])
    pts_s, _, v_s = project_3d(np.vstack([pos, shadow_p]), cam_pos, R_wc, fx, fy, cx, cy)
    if v_s.all():
        p_body, p_sh = np.rint(pts_s).astype(int)
        cv2.line(img, tuple(p_sh), tuple(p_body), (195, 215, 200), 1, cv2.LINE_AA)
        cv2.ellipse(img, tuple(p_sh), (12, 5), 0, 0, 360, (42, 68, 46), -1, cv2.LINE_AA)

    cy_a, sy_a = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    fwd = np.array([cp * cy_a, cp * sy_a, -sp])
    right0 = np.array([sy_a, -cy_a, 0.0])
    up0 = np.cross(right0, fwd)
    right = cr * right0 + sr * up0
    up = -sr * right0 + cr * up0

    rotors = np.array([
        pos + arm_len * (fwd + right),
        pos + arm_len * (fwd - right),
        pos + arm_len * (-fwd - right),
        pos + arm_len * (-fwd + right),
    ])
    hub = pos + 0.08 * up
    all_p = np.vstack([hub[None, :], rotors])
    px, z_arr, valid = project_3d(all_p, cam_pos, R_wc, fx, fy, cx, cy)
    if not valid.all():
        return None

    ipts = np.rint(px).astype(int)
    cv2.line(img, tuple(ipts[1]), tuple(ipts[3]), (22, 26, 32), 5, cv2.LINE_AA)
    cv2.line(img, tuple(ipts[2]), tuple(ipts[4]), (22, 26, 32), 5, cv2.LINE_AA)
    cv2.line(img, tuple(ipts[1]), tuple(ipts[3]), body_bgr, 3, cv2.LINE_AA)
    cv2.line(img, tuple(ipts[2]), tuple(ipts[4]), body_bgr, 3, cv2.LINE_AA)

    # Scale rotor disc radius by perspective depth
    r_px = int(np.clip(fx * (arm_len * 0.42) / max(1.0, float(z_arr[0])), 4, 24))
    for i in range(4):
        rc = front_bgr if i < 2 else (235, 240, 245)
        cv2.ellipse(img, tuple(ipts[i + 1]), (r_px, max(2, r_px // 2)), 0, 0, 360, rc, 2, cv2.LINE_AA)
    cv2.circle(img, tuple(ipts[0]), max(4, r_px // 2), body_bgr, -1, cv2.LINE_AA)
    cv2.circle(img, tuple(ipts[0]), max(4, r_px // 2), (245, 250, 255), 1, cv2.LINE_AA)
    return ipts[0]


def draw_3d_outdoor_world(W: int, H: int, cam_pos: np.ndarray, R_wc: np.ndarray, fx: float, fy: float,
                          tr: dict, k: int, is_ours: bool, is_fpv: bool = False):
    """Render full 3D outdoor test field (sky, grass grid, helipad, protected tower, 3D quadrotors, FoV cone)."""
    cx, cy = W * 0.5, H * 0.5
    img = render_sky_and_ground(W, H, R_wc, fx, fy, cx, cy)
    overlay = img.copy()

    # 1. Perspective 5m White Field Gridlines on Z=0
    grid_vals = np.arange(-30.0, 31.0, 5.0)
    for g in grid_vals:
        for p0, p1 in ((np.array([g, -30.0, 0.0]), np.array([g, 30.0, 0.0])),
                       (np.array([-30.0, g, 0.0]), np.array([30.0, g, 0.0]))):
            clipped = clip_line_3d_to_cam(p0, p1, cam_pos, R_wc, z_near=0.6)
            if clipped is not None:
                px, _, v = project_3d(np.vstack(clipped), cam_pos, R_wc, fx, fy, cx, cy)
                if v.all():
                    col = (155, 182, 152) if abs(g) > 0.1 else (190, 215, 190)
                    cv2.line(img, tuple(np.rint(px[0]).astype(int)), tuple(np.rint(px[1]).astype(int)), col, 1, cv2.LINE_AA)

    # 2. Distant Perimeter Trees (gives immediate 3D parallax & outdoor realism!)
    tree_coords = [(-24, 24), (-14, 26), (16, 25), (25, 18), (-26, -12), (24, -15), (-18, -24), (12, -25)]
    for tx_w, ty_w in tree_coords:
        trunk = np.array([[tx_w, ty_w, 0.0], [tx_w, ty_w, 2.2], [tx_w, ty_w, 5.2]])
        px, zt, vt = project_3d(trunk, cam_pos, R_wc, fx, fy, cx, cy)
        if vt.all() and zt[0] < 90.0:
            p0, p1, p2 = np.rint(px).astype(int)
            if -60 <= p0[0] <= W + 60 and -60 <= p0[1] <= H + 60:
                cv2.line(img, tuple(p0), tuple(p1), (55, 72, 92), max(2, int(fx * 0.25 / zt[0])), cv2.LINE_AA)
                rad = max(5, int(fx * 1.45 / zt[2]))
                cv2.circle(img, tuple(p2), rad, (58, 108, 62), -1, cv2.LINE_AA)
                cv2.circle(img, (p2[0] - rad // 4, p2[1] - rad // 4), max(2, rad // 2), (76, 132, 80), -1, cv2.LINE_AA)

    # 3. Protected Target Zone Helipad & Translucent 3D Dome at Goal G
    goal = tr["goal"]
    r_g = 2.0
    ang = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    pad_ring = np.column_stack([goal[0] + r_g * np.cos(ang), goal[1] + r_g * np.sin(ang), np.zeros_like(ang)])
    air_ring = np.column_stack([goal[0] + r_g * np.cos(ang), goal[1] + r_g * np.sin(ang), np.full_like(ang, goal[2])])
    px_pad, _, v_pad = project_3d(pad_ring, cam_pos, R_wc, fx, fy, cx, cy)
    px_air, _, v_air = project_3d(air_ring, cam_pos, R_wc, fx, fy, cx, cy)
    if v_pad.all():
        cv2.fillPoly(overlay, [np.rint(px_pad).astype(np.int32)], (40, 125, 240), lineType=cv2.LINE_AA)
        cv2.polylines(img, [np.rint(px_pad).astype(np.int32)], True, (55, 165, 255), 2, cv2.LINE_AA)
    if v_air.all():
        cv2.fillPoly(overlay, [np.rint(px_air).astype(np.int32)], (45, 145, 245), lineType=cv2.LINE_AA)
        cv2.polylines(img, [np.rint(px_air).astype(np.int32)], True, (75, 190, 255), 2, cv2.LINE_AA)
    if v_pad.all() and v_air.all():
        p_p = np.rint(px_pad).astype(int)
        p_a = np.rint(px_air).astype(int)
        for i_v in range(0, 32, 4):
            cv2.line(img, tuple(p_p[i_v]), tuple(p_a[i_v]), (65, 175, 255), 1, cv2.LINE_AA)

    own = tr["own_pos"][k]
    tgt = tr["tgt_pos"][k]
    yaw = tr["own_yaw"][k]
    pitch = tr["own_pitch"][k]
    roll = tr["own_roll"][k]
    in_fov = bool(tr["in_fov"][k])
    finished = k >= len(tr["own_pos"]) - 1

    # 4. In 3rd-person view, draw 3D trails, stereo noise cloud, and translucent 3D Camera FoV Cone!
    if not is_fpv:
        # 3D Camera FoV Frustum Cone
        cone_len = min(13.0, max(5.5, float(np.linalg.norm(tgt - own)) * 0.65))
        cam_el = tr["cam_mount_up"] - pitch
        fh = math.radians(40.0)
        fv = tr["fov_v_half"]
        corners = []
        for daz, delv in ((-fh, -fv), (fh, -fv), (fh, fv), (-fh, fv)):
            azw, elw = yaw + daz, cam_el + delv
            ray = np.array([math.cos(elw) * math.cos(azw), math.cos(elw) * math.sin(azw), math.sin(elw)])
            pt = own + cone_len * ray
            pt[2] = max(0.0, pt[2])
            corners.append(pt)
        c_pts = np.vstack([own[None, :], np.array(corners)])
        c_px, _, c_v = project_3d(c_pts, cam_pos, R_wc, fx, fy, cx, cy)
        if c_v.all():
            ci = np.rint(c_px).astype(np.int32)
            cone_bgr = (105, 225, 85) if in_fov else (75, 70, 250)
            for i_f in range(4):
                tri = np.array([ci[0], ci[1 + i_f], ci[1 + ((i_f + 1) % 4)]], dtype=np.int32)
                cv2.fillPoly(overlay, [tri], cone_bgr, lineType=cv2.LINE_AA)
            cv2.polylines(img, [ci[1:]], True, cone_bgr, 2, cv2.LINE_AA)
            for b_p in ci[1:]:
                cv2.line(img, tuple(ci[0]), tuple(b_p), cone_bgr, 1, cv2.LINE_AA)

        img = cv2.addWeighted(img, 0.78, overlay, 0.22, 0)

        # Noisy stereo estimates
        est_pts = tr["est_pos"][max(0, k - 16):k + 1]
        epx, _, ev = project_3d(est_pts, cam_pos, R_wc, fx, fy, cx, cy)
        for p_e, ok_e in zip(epx, ev):
            if ok_e:
                cv2.circle(img, tuple(np.rint(p_e).astype(int)), 3, (125, 138, 155), -1, cv2.LINE_AA)

        # Target 3D flown trail
        if k >= 1:
            t_px, _, tv = project_3d(tr["tgt_pos"][:k + 1], cam_pos, R_wc, fx, fy, cx, cy)
            if tv.all():
                cv2.polylines(img, [np.rint(t_px).astype(np.int32)], False, (240, 225, 95), 3, cv2.LINE_AA)

        # Interceptor 3D flown trail
        if k >= 1:
            o_px, _, ov = project_3d(tr["own_pos"][:k + 1], cam_pos, R_wc, fx, fy, cx, cy)
            if ov.all():
                ocol = (105, 82, 245) if is_ours else (245, 165, 45)
                cv2.polylines(img, [np.rint(o_px).astype(np.int32)], False, (25, 30, 38), 6, cv2.LINE_AA)
                cv2.polylines(img, [np.rint(o_px).astype(np.int32)], False, ocol, 3, cv2.LINE_AA)

        # Draw Interceptor 3D Quadrotor
        own_px = draw_3d_quadrotor(
            img, own, yaw, pitch, roll, cam_pos, R_wc, fx, fy, cx, cy,
            body_bgr=(85, 220, 125) if is_ours else (245, 175, 55),
            front_bgr=(75, 80, 255), arm_len=0.85, step_idx=k,
        )
    else:
        img = cv2.addWeighted(img, 0.82, overlay, 0.18, 0)
        own_px = None

    # 5. Draw Intruder Target 3D Quadrotor (visible in BOTH 3rd-person and Onboard FPV!)
    t_vel = tr["tgt_vel"][k]
    t_yaw = math.atan2(t_vel[1], t_vel[0])
    tgt_px = draw_3d_quadrotor(
        img, tgt, t_yaw, 0.18, 0.0, cam_pos, R_wc, fx, fy, cx, cy,
        body_bgr=(40, 48, 58), front_bgr=(245, 235, 95), arm_len=0.90, step_idx=k,
    )

    if finished and not is_fpv and tr["outcome"] == "captured" and own_px is not None:
        cv2.circle(img, tuple(own_px), 30, (110, 245, 150), 4, cv2.LINE_AA)

    return img, own_px, tgt_px


def render_3d_comparison_video(out_mp4: Path, scenario_runs: list[tuple]):
    """
    Render 1920x840 HD 3D Outdoor Simulation Comparison Video across multiple contrasting regimes
    (e.g. Scenario 1: Low-to-High + Headwind, Scenario 2: High-to-Low Dive + Strong Crosswind).
    """
    W, H = 1920, 840
    HALF = 960
    VIEW_H = 560
    FPS = 20

    f_banner = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 22)
    f_med = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    f_small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)

    partial = out_mp4.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial),
    ]

    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for sc_title, tr_pip, tr_res in scenario_runs:
                n_steps = max(len(tr_pip["own_pos"]), len(tr_res["own_pos"]))
                indices = list(range(n_steps)) + [n_steps - 1] * 24

                # Compute a dramatic 3/4 elevated broadcast camera position viewing the whole 3D engagement!
                p_own0 = tr_res["own_pos"][0]
                p_goal = tr_res["goal"]
                v_dir = p_goal[:2] - p_own0[:2]
                v_dir = v_dir / (np.linalg.norm(v_dir) + 1e-8)
                v_perp = np.array([-v_dir[1], v_dir[0]])
                cam_pos_3p = np.array([
                    p_own0[0] - 12.0 * v_dir[0] + 18.0 * v_perp[0],
                    p_own0[1] - 12.0 * v_dir[1] + 18.0 * v_perp[1],
                    15.5,
                ])
                look_pt = 0.55 * p_goal + 0.30 * p_own0 + 0.15 * tr_res["tgt_pos"][0]
                look_pt[2] = 6.2
                R_3p = look_at_camera(cam_pos_3p, look_pt)

                for step_i in indices:
                    canvas = Image.new("RGB", (W, H), "#0c131d")
                    draw = ImageDraw.Draw(canvas)

                    # Top Banner
                    draw.rectangle((0, 0, W, 52), fill="#131e2c")
                    draw.text((24, 11), f"全工况域随机化 3D 闭环仿真对比 · {sc_title}", font=f_banner, fill="#f8fbff")
                    draw.text((W - 24, 16), "左上画中画 = 真实随低头俯仰晃动的机载第一视角相机", font=f_med, fill="#86f3db", anchor="rt")

                    for side_x, tr, title_str, is_ours in (
                        (0, tr_pip, "对照组：纯等时几何基线 (Intent-PIP)", False),
                        (HALF, tr_res, "本文：域随机化残差 RL (56 KB 通用模型)", True),
                    ):
                        k = min(step_i, len(tr["own_pos"]) - 1)
                        fin = step_i >= len(tr["own_pos"]) - 1

                        # 1. Main 3rd-person 3D outdoor view (960x560)
                        view_3p, own_px, tgt_px = draw_3d_outdoor_world(
                            HALF, VIEW_H, cam_pos_3p, R_3p, 760.0, 760.0, tr, k, is_ours, is_fpv=False
                        )

                        # 2. Live 3D Onboard Nose-Camera FPV inset (268x164) rendered from interceptor's exact nose pose!
                        fpv_w, fpv_h = 268, 164
                        R_fpv = onboard_camera_matrix(tr["own_yaw"][k], tr["own_pitch"][k], tr["own_roll"][k], tr["cam_mount_up"])
                        # Focal lengths matching exact horizontal +/-40 deg and vertical +/-fov_v_half!
                        fx_fpv = (fpv_w * 0.5) / math.tan(math.radians(40.0))
                        fy_fpv = (fpv_h * 0.5) / math.tan(tr["fov_v_half"])
                        view_fpv, _, tgt_fpv_px = draw_3d_outdoor_world(
                            fpv_w, fpv_h, tr["own_pos"][k], R_fpv, fx_fpv, fy_fpv, tr, k, is_ours, is_fpv=True
                        )
                        in_fov = bool(tr["in_fov"][k])
                        # Draw crosshair & target tracking bracket inside live FPV camera!
                        cv2.line(view_fpv, (fpv_w // 2 - 12, fpv_h // 2), (fpv_w // 2 + 12, fpv_h // 2), (220, 235, 225), 1)
                        cv2.line(view_fpv, (fpv_w // 2, fpv_h // 2 - 12), (fpv_w // 2, fpv_h // 2 + 12), (220, 235, 225), 1)
                        if in_fov and tgt_fpv_px is not None:
                            txf, tyf = int(tgt_fpv_px[0]), int(tgt_fpv_px[1])
                            if 8 <= txf < fpv_w - 8 and 8 <= tyf < fpv_h - 8:
                                cv2.rectangle(view_fpv, (txf - 14, tyf - 12), (txf + 14, tyf + 12), (105, 240, 140), 2)

                        pil_3p = Image.fromarray(cv2.cvtColor(view_3p, cv2.COLOR_BGR2RGB))
                        d3 = ImageDraw.Draw(pil_3p)
                        # Paste live FPV view in top-left with green/red lock border
                        fpv_border = "#34d399" if in_fov else "#fb7185"
                        d3.rounded_rectangle((14, 14, 14 + fpv_w + 4, 14 + fpv_h + 26), radius=7, fill="#0c131d", outline=fpv_border, width=2)
                        pil_3p.paste(Image.fromarray(cv2.cvtColor(view_fpv, cv2.COLOR_BGR2RGB)), (16, 38))
                        fpv_hdr = "机头第一视角 · 目标锁定" if in_fov else "机头第一视角 · 丢视野！"
                        d3.text((24, 17), fpv_hdr, font=f_small, fill=fpv_border)
                        if not in_fov:
                            d3.text((16 + fpv_w // 2, 38 + fpv_h // 2), "目标飞出镜头边界！", font=f_med, fill="#fb7185",
                                    anchor="mm", stroke_width=3, stroke_fill="#101823")

                        # Labels on 3D view
                        if tgt_px is not None and 20 <= tgt_px[0] < HALF - 80 and 20 <= tgt_px[1] < VIEW_H - 20:
                            d3.text((int(tgt_px[0]) + 16, int(tgt_px[1]) - 18), "机动入侵机", font=f_small, fill="#86f3db",
                                    stroke_width=3, stroke_fill="#101823")
                        if own_px is not None and 20 <= own_px[0] < HALF - 80 and 20 <= own_px[1] < VIEW_H - 20:
                            d3.text((int(own_px[0]) + 16, int(own_px[1]) + 10),
                                    "我方机 (残差RL)" if is_ours else "我方机 (纯公式)",
                                    font=f_small, fill="#6ee7b7" if is_ours else "#7dd3fc",
                                    stroke_width=3, stroke_fill="#101823")

                        canvas.paste(pil_3p, (side_x, 54))

                        # 3. Bottom Telemetry Card (y: 622..826)
                        acc_col = "#34d399" if is_ours else "#38bdf8"
                        draw.rounded_rectangle((side_x + 16, 622, side_x + HALF - 16, 826),
                                               radius=10, fill="#162231", outline="#2a3b4f")
                        draw.rounded_rectangle((side_x + 16, 622, side_x + 24, 826), radius=3, fill=acc_col)
                        draw.text((side_x + 38, 632), title_str, font=f_banner, fill="#f8fbff")

                        fov_deg = math.degrees(tr["fov_v_half"])
                        if fin:
                            if tr["outcome"] == "captured":
                                gm = float(np.linalg.norm(tr["tgt_pos"][k] - tr["goal"]))
                                st_txt = f"结果：拦截成功！在保护塔外 {gm:.2f} m 截获（全过程视场保持率 {tr['fov_keep_pct']:.1f}%）"
                                st_col = "#6ee7b7"
                            else:
                                st_txt = f"结果：拦截失败！最小脱靶 {tr['min_sep_m']:.2f} m，目标冲入保护区（视场保持率 {tr['fov_keep_pct']:.1f}%）"
                                st_col = "#fbbf24"
                        else:
                            if in_fov:
                                st_txt = "实时状态：动态调整高度与倾角 · 机载第一视角稳锁目标" if is_ours else "实时状态：目标暂在相机视场内"
                                st_col = "#6ee7b7"
                            else:
                                st_txt = "实时警告：机身低头俯冲过猛 → 机头视角扎向草地，目标飞出上边缘！"
                                st_col = "#fb7185"
                        draw.text((side_x + 38, 668), st_txt, font=f_med, fill=st_col)

                        sep = float(np.linalg.norm(tr["tgt_pos"][k] - tr["own_pos"][k]))
                        w_spd = float(np.linalg.norm(tr["wind_vec"]))
                        draw.text(
                            (side_x + 38, 706),
                            f"时间 {k * 0.05:.2f} s   ·   双机真实间距 {sep:.2f} m   ·   高度：我方 {tr['own_pos'][k, 2]:.1f} m / 目标 {tr['tgt_pos'][k, 2]:.1f} m",
                            font=f_med, fill="#e2e8f0",
                        )
                        draw.text(
                            (side_x + 38, 742),
                            f"机身俯仰 {math.degrees(tr['own_pitch'][k]):+.1f}° / 滚转 {math.degrees(tr['own_roll'][k]):+.1f}°   ·   "
                            f"相机垂直偏角 {tr['el_err_deg'][k]:+.1f}°（视场限 ±{fov_deg:.0f}°）",
                            font=f_small, fill="#94a3b8",
                        )
                        draw.text(
                            (side_x + 38, 776),
                            f"当前风速 {w_spd:.1f} m/s   ·   双目深度不确定度 σ_z = {tr['sigma_m'][k]:.2f} m   ·   累计视场保持率 {tr['fov_keep_pct']:.1f}%",
                            font=f_small, fill="#94a3b8",
                        )

                    draw.line((HALF, 52, HALF, H), fill="#2d4057", width=3)
                    proc.stdin.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg encoding failed for 3D sim video")
        partial.replace(out_mp4)
    finally:
        partial.unlink(missing_ok=True)
