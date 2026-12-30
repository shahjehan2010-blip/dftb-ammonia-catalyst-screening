"""Render a crisp 1280x720 15fps narrated explainer video for PIEAS Thermal-Fluid Systems Lab.

Pipes raw RGB frames from Pillow directly into ffmpeg (per scene) and concatenates
with exact synced voiceover audio.
"""
import json
import math
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path("/home/antigravity/ammonia_dftb")
VIDEO_DIR = BASE / "video"
AUDIO_DIR = VIDEO_DIR / "audio"
ASSETS_DIR = VIDEO_DIR / "assets"
RESULTS_DIR = BASE / "results"
SCENES_MP4 = VIDEO_DIR / "scenes"
SCENES_MP4.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720
FPS = 15

# Color palette (clean academic dark navy)
BG = (11, 17, 32)
CARD = (18, 28, 48)
CARD_BORDER = (41, 58, 92)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
BLUE = (59, 130, 246)
CYAN = (56, 189, 248)
ORANGE = (249, 115, 22)
RED = (239, 68, 68)
GREEN = (16, 185, 129)
PURPLE = (168, 85, 247)
GOLD = (245, 158, 11)

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(size: int, bold: bool = False, mono: bool = False):
    p = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
    return ImageFont.truetype(p, size)


# Load assets
TIMINGS = json.load(open(AUDIO_DIR / "timings.json"))
FE_DATA = json.load(open(RESULTS_DIR / "animation_data.json"))
CU_DATA = json.load(open(RESULTS_DIR / "cu_cineb_summary.json"))
NH3_DATA = json.load(open(RESULTS_DIR / "nh3_compact.json"))

LOGO_RAW = Image.open(ASSETS_DIR / "pieas_logo.png").convert("RGBA")
# Make white background circular badge for logo readability on dark theme
def make_logo_badge(size: int) -> Image.Image:
    badge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(badge)
    d.ellipse([0, 0, size - 1, size - 1], fill=(255, 255, 255, 255), outline=(56, 189, 248, 220), width=max(2, size // 28))
    inner = int(size * 0.84)
    l = LOGO_RAW.resize((inner, inner), Image.Resampling.LANCZOS)
    off = (size - inner) // 2
    badge.alpha_composite(l, (off, off))
    return badge

LOGO_SM = make_logo_badge(52)
LOGO_LG = make_logo_badge(156)

# Pre-load static Matplotlib figures
FIG_FE = Image.open(RESULTS_DIR / "energy_profile.png").convert("RGB")
FIG_NH3 = Image.open(RESULTS_DIR / "nh3_formation_profile.png").convert("RGB")
FIG_CMP = Image.open(RESULTS_DIR / "fe_vs_cu_comparison.png").convert("RGB")


def paste_fit(img: Image.Image, src: Image.Image, box: tuple[int, int, int, int], pad: int = 8):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0 - 2 * pad, y1 - y0 - 2 * pad
    scale = min(bw / src.width, bh / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + (x1 - x0 - nw) // 2
    py = y0 + (y1 - y0 - nh) // 2
    img.paste(resized, (px, py))


def draw_card(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], r: int = 16, fill=CARD, outline=CARD_BORDER, lw: int = 2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=lw)


def wrap_text(d: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if d.textlength(test, font=fnt) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_header_footer(img: Image.Image, d: ImageDraw.ImageDraw, scene_idx: int, total_scenes: int,
                       title: str, progress_global: float, show_header: bool = True):
    if show_header:
        d.rectangle([0, 0, W, 72], fill=(13, 21, 38))
        d.line([0, 72, W, 72], fill=CARD_BORDER, width=2)
        img.paste(LOGO_SM, (28, 10), LOGO_SM)
        d.text((92, 16), "Thermal-Fluid Systems Lab · PIEAS", font=font(18, bold=True), fill=CYAN)
        d.text((92, 40), f"Section {scene_idx + 1}/{total_scenes}  |  {title}", font=font(15), fill=MUTED)
        d.text((W - 260, 26), "DFTB+ Catalyst Screening", font=font(16, bold=True), fill=TEXT)

    # Bottom progress bar
    d.rectangle([0, H - 8, W, H], fill=(22, 34, 58))
    d.rectangle([0, H - 8, int(W * min(1.0, max(0.0, progress_global))), H], fill=CYAN)
    d.text((W - 190, H - 30), "PIEAS · Islamabad", font=font(13), fill=(100, 116, 139))


def interp_scalar(xs, ys, u: float) -> float:
    if u <= xs[0]:
        return float(ys[0])
    if u >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        if xs[i] <= u <= xs[i + 1]:
            a = (u - xs[i]) / max(xs[i + 1] - xs[i], 1e-9)
            t = a * a * (3 - 2 * a)
            return float((1 - t) * ys[i] + t * ys[i + 1])
    return float(ys[-1])


def interp_pos(xs, pos_list, u: float):
    i = 0
    while i < len(xs) - 2 and u > xs[i + 1]:
        i += 1
    a = max(0.0, min(1.0, (u - xs[i]) / max(xs[i + 1] - xs[i], 1e-9)))
    p0 = np.array(pos_list[i], dtype=float)
    p1 = np.array(pos_list[i + 1], dtype=float)
    return (1 - a) * p0 + a * p1


def draw_atoms_panel(d: ImageDraw.ImageDraw, box, pos, symbols, u, d_nn, view="side", metal="Fe", center=None, title=""):
    x0, y0, x1, y1 = box
    draw_card(d, box)
    if title:
        d.text((x0 + 18, y0 + 12), title, font=font(18, bold=True), fill=TEXT)
    px0, py0, px1, py1 = x0 + 18, y0 + 44, x1 - 18, y1 - 36
    pw, ph = px1 - px0, py1 - py0
    cx, cy, cz = center if center else (2.866, 2.15, 8.3)

    def proj(pt):
        x, y, z = pt[0] - cx, pt[1] - cy, pt[2] - cz
        if view == "side":
            sc = min(pw / 7.2, ph / 6.8)
            return px0 + pw * 0.5 + x * sc, py0 + ph * 0.54 - z * sc, y, sc
        else:  # top
            sc = min(pw / 7.0, ph / 6.6)
            return px0 + pw * 0.5 + x * sc, py0 + ph * 0.52 - y * sc, z, sc

    items = []
    for i, (pt, sym) in enumerate(zip(pos, symbols)):
        px, py, depth, sc = proj(pt)
        layer = 0 if i < 4 else (1 if i < 8 else 2)
        items.append((depth, i, sym, layer, pt, px, py, sc))

    # Draw N-N bond if two N atoms exist
    n_items = [it for it in items if it[2] == "N"]
    h_items = [it for it in items if it[2] == "H"]

    items_sorted = sorted(items, key=lambda t: t[0])

    # Subtle grid box inside panel
    d.rectangle([px0, py0, px1, py1], outline=(36, 50, 78), width=1)

    if len(n_items) == 2 and d_nn is not None and d_nn < 2.35:
        _, _, _, _, _, ax, ay, _ = n_items[0]
        _, _, _, _, _, bx, by, _ = n_items[1]
        col = BLUE if d_nn < 1.55 else RED
        lw = max(2, int(7 * max(0.2, 1 - (d_nn - 1.1) / 1.3)))
        d.line([ax, ay, bx, by], fill=col, width=lw)

    if len(n_items) == 1 and h_items:
        n_pt = n_items[0][4]
        nx, ny = n_items[0][5], n_items[0][6]
        for h_it in h_items:
            dist = float(np.linalg.norm(n_pt - h_it[4]))
            if dist < 1.55:
                d.line([nx, ny, h_it[5], h_it[6]], fill=CYAN, width=5)
            elif dist < 2.2:
                d.line([nx, ny, h_it[5], h_it[6]], fill=GOLD, width=2)

    for depth, i, sym, layer, pt, px, py, sc in items_sorted:
        if sym == "H":
            rad = max(8, min(14, int(0.32 * sc)))
            fill_c, out_c = (186, 230, 253), (2, 132, 199)
        elif sym == "N":
            rad = max(13, min(24, int(0.56 * sc)))
            fill_c, out_c = (59, 130, 246), (147, 197, 253)
        elif sym == "Cu":
            rad = max(14, min(26, int((0.62 if layer == 2 else 0.54) * sc)))
            fill_c = (234, 88, 12) if layer == 2 else ((180, 70, 18) if layer == 1 else (120, 48, 16))
            out_c = (253, 186, 116) if layer == 2 else (100, 50, 25)
        else:  # Fe
            rad = max(14, min(26, int((0.62 if layer == 2 else 0.54) * sc)))
            fill_c = (148, 163, 184) if layer == 2 else ((100, 116, 139) if layer == 1 else (71, 85, 105))
            out_c = (226, 232, 240) if layer == 2 else (51, 65, 85)
        d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=fill_c, outline=out_c, width=2)
        if sym in ("N", "H"):
            fnt = font(13 if sym == "N" else 10, bold=True)
            txt_col = (15, 23, 42) if sym == "H" else (255, 255, 255)
            d.text((px - (5 if sym == "N" else 4), py - (7 if sym == "N" else 6)), sym, font=fnt, fill=txt_col)

    state = "IS: N₂*" if u < 0.08 else ("FS: 2N*" if u > 0.92 else "Transition")
    if len(n_items) == 1:
        state = f"s = {u:.2f}"
    d.text((x0 + 20, y1 - 28), f"{metal} · {view.upper()} · {state}", font=font(14, mono=True), fill=MUTED)


def draw_live_energy_panel(d: ImageDraw.ImageDraw, box, xs, ys, ts_idx, u, color=BLUE, y_bounds=(-0.35, 5.4), title="CI-NEB Energy Hill"):
    x0, y0, x1, y1 = box
    draw_card(d, box)
    d.text((x0 + 18, y0 + 12), title, font=font(18, bold=True), fill=TEXT)
    pad_l, pad_r, pad_t, pad_b = 62, 24, 54, 48
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    pw, ph = px1 - px0, py1 - py0
    ymin, ymax = y_bounds

    def tx(v): return px0 + v * pw
    def ty(v): return py0 + (1 - (v - ymin) / (ymax - ymin)) * ph

    # Grid
    for yv in range(int(math.ceil(ymin)), int(math.floor(ymax)) + 1):
        py = ty(yv)
        d.line([px0, py, px1, py], fill=(35, 48, 74), width=1)
        d.text((px0 - 36, py - 8), f"{yv:d}", font=font(14, mono=True), fill=MUTED)
    for xv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        d.text((tx(xv) - 16, py1 + 8), f"{xv:.2f}", font=font(13, mono=True), fill=MUTED)

    d.text((px0 + pw // 2 - 80, py1 + 26), "Reaction Coordinate s", font=font(13), fill=MUTED)
    d.text((x0 + 14, py0 - 20), "ΔE (eV)", font=font(13), fill=MUTED)

    # Curve
    pts = [(tx(i / 80), ty(interp_scalar(xs, ys, i / 80))) for i in range(81)]
    d.line(pts, fill=color, width=4)

    # Image dots
    for i, (xv, yv) in enumerate(zip(xs, ys)):
        cx, cy = tx(xv), ty(yv)
        is_ts = (i == ts_idx and ys[ts_idx] > 0.05)
        r = 8 if is_ts else 5
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(RED if is_ts else color), outline=BG, width=2)
        if is_ts:
            d.text((cx - 48, cy - 28), f"TS {yv:.2f} eV", font=font(14, bold=True), fill=RED)

    # Active tracker marker
    cur_e = interp_scalar(xs, ys, u)
    mx, my = tx(u), ty(cur_e)
    d.line([mx, py1, mx, my], fill=GOLD, width=2)
    d.ellipse([mx - 9, my - 9, mx + 9, my + 9], fill=GOLD, outline=TEXT, width=2)


def render_scene_frame(sc: dict, sc_idx: int, total_scenes: int, t_local: float, t_global: float, total_dur: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    dur = sc["scene_dur"]
    frac = max(0.0, min(1.0, t_local / max(dur, 1e-6)))
    prog = t_global / max(total_dur, 1e-6)
    sid = sc["id"]

    # Ping-pong coordinate for smooth atomic animations
    u_ping = 1.0 - abs(1.0 - 2.0 * frac)

    if sid == "scene1_intro":
        # Dramatic title card with subtle animated molecular network
        for k in range(18):
            ang = k * 0.35 + t_local * 0.12
            rx = int(W * 0.5 + math.cos(ang) * (470 + 35 * math.sin(k + t_local * 0.4)))
            ry = int(H * 0.5 + math.sin(ang) * (270 + 25 * math.cos(k)))
            d.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=(34, 58, 98))
        draw_card(d, (110, 68, W - 110, H - 68), r=28, fill=(14, 24, 44), outline=(45, 76, 128), lw=3)
        img.paste(LOGO_LG, (W // 2 - 78, 98), LOGO_LG)
        title1 = "THERMAL-FLUID SYSTEMS LAB · PIEAS"
        w1 = d.textlength(title1, font=font(21, bold=True))
        d.text((W // 2 - w1 / 2, 272), title1, font=font(21, bold=True), fill=CYAN)
        t2 = "Catalyst Screening & Activation Energy"
        w2 = d.textlength(t2, font=font(42, bold=True))
        d.text((W // 2 - w2 / 2, 316), t2, font=font(42, bold=True), fill=TEXT)
        t3 = "Using DFTB+ & CI-NEB"
        w3 = d.textlength(t3, font=font(38, bold=True))
        d.text((W // 2 - w3 / 2, 372), t3, font=font(38, bold=True), fill=ORANGE)
        t4 = "Case Study: Ammonia Synthesis (N₂ + 3H₂ ⇌ 2NH₃) on Fe(100) vs Cu(100)"
        w4 = d.textlength(t4, font=font(21))
        d.text((W // 2 - w4 / 2, 444), t4, font=font(21), fill=MUTED)
        t5 = "Developed by: Syed Shah Jehan Gillani  ·  PIEAS, Islamabad"
        w5 = d.textlength(t5, font=font(19, bold=True))
        d.text((W // 2 - w5 / 2, 496), t5, font=font(19, bold=True), fill=CYAN)
        # Animated highlight pill
        pill = "Live Atomic Animations  ·  CI-NEB Hills  ·  BEP Scaling"
        wp = d.textlength(pill, font=font(17, bold=True))
        d.rounded_rectangle([W // 2 - wp / 2 - 24, 548, W // 2 + wp / 2 + 24, 588], radius=20,
                            fill=(24, 42, 74), outline=CYAN, width=2)
        d.text((W // 2 - wp / 2, 558), pill, font=font(17, bold=True), fill=TEXT)
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog, show_header=False)

    elif sid == "scene2_why_dftb":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        # Left card: Haber-Bosch chemistry
        draw_card(d, (40, 100, 620, 650))
        d.text((70, 128), "Haber-Bosch Ammonia Synthesis", font=font(26, bold=True), fill=CYAN)
        d.rounded_rectangle([70, 180, 590, 252], radius=12, fill=(13, 21, 38), outline=BLUE, width=2)
        d.text((115, 200), "N₂ + 3 H₂  ⇌  2 NH₃   (ΔH ≈ −92 kJ/mol)", font=font(22, bold=True), fill=TEXT)
        bullets = [
            ("Rate-Determining Step", "N₂* + *  →  2 N*  (triple-bond cleavage)"),
            ("Why It's Slow", "N≡N bond energy ≈ 945 kJ/mol without a catalyst"),
            ("Goal of Screening", "Find metals that stretch N₂ and lower Ea"),
        ]
        yy = 290
        for h_txt, b_txt in bullets:
            d.ellipse([72, yy + 6, 86, yy + 20], fill=ORANGE)
            d.text((100, yy), h_txt, font=font(21, bold=True), fill=TEXT)
            d.text((100, yy + 30), b_txt, font=font(17), fill=MUTED)
            yy += 95

        # Right card: Speed comparison bars
        draw_card(d, (655, 100, W - 40, 650))
        d.text((685, 128), "Why DFTB+ for Screening?", font=font(26, bold=True), fill=GREEN)
        bars = [
            ("Spin-Polarized DFT", 0.92, RED, "Hours – Days per slab"),
            ("DFTB+ (SKF / xTB)", 0.14 + 0.04 * math.sin(t_local * 2), GREEN, "Seconds – Minutes (100–1000× faster)"),
        ]
        by = 225
        for label, frac_w, col, note in bars:
            d.text((685, by), label, font=font(20, bold=True), fill=TEXT)
            d.rounded_rectangle([685, by + 36, 1200, by + 76], radius=8, fill=(28, 42, 68))
            bw = int(515 * min(1.0, frac_w * min(1.0, frac * 2.2)))
            if bw > 16:
                d.rounded_rectangle([685, by + 36, 685 + bw, by + 76], radius=8, fill=col)
            d.text((685, by + 86), note, font=font(16), fill=MUTED)
            by += 155

        d.rounded_rectangle([685, 530, 1200, 616], radius=12, fill=(13, 21, 38), outline=GREEN, width=2)
        d.text((705, 546), "Built-in Options in DFTB+ 24.1:", font=font(17, bold=True), fill=GREEN)
        d.text((705, 574), "• Slater-Koster tables (trans3d-0-1 + mio-1-1)\n• Built-in GFN1-xTB (covers H–Rn incl. Cu!)", font=font(15), fill=TEXT)

    elif sid == "scene3_workflow_endpoints":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        # Top 4-step pipeline
        steps = [
            ("1. Parameters", "trans3d+mio (Fe)\nGFN1-xTB (Cu)", BLUE),
            ("2. Gas Validation", "N₂, H₂, NH₃\nbond lengths", CYAN),
            ("3. Build Slab", "2×2×3 periodic\nbottom fixed", PURPLE),
            ("4. Relax IS & FS", "N₂* bridge\n2N* hollow", ORANGE),
        ]
        sx = 40
        for i, (st, sb, col) in enumerate(steps):
            draw_card(d, (sx, 100, sx + 282, 208), fill=(16, 26, 46), outline=col, lw=2)
            d.text((sx + 18, 114), st, font=font(19, bold=True), fill=col)
            d.text((sx + 18, 146), sb, font=font(15), fill=TEXT)
            if i < 3:
                d.polygon([(sx + 288, 146), (sx + 306, 154), (sx + 288, 162)], fill=MUTED)
            sx += 306

        # Left: Gas validation table
        draw_card(d, (40, 232, 540, 650))
        d.text((66, 258), "Gas-Phase Validation (DFTB+)", font=font(22, bold=True), fill=CYAN)
        headers = ["Molecule", "DFTB+ (Å)", "Exp. (Å)", "Error"]
        rows = [
            ("N₂ (N–N)", "1.108", "1.098", "+0.010 Å"),
            ("H₂ (H–H)", "0.743", "0.741", "+0.002 Å"),
            ("NH₃ (N–H)", "1.022", "1.012", "+0.010 Å"),
            ("NH₃ angle", "109.4°", "106.7°", "+2.7°"),
        ]
        col_x = [66, 210, 325, 425]
        for cx, htxt in zip(col_x, headers):
            d.text((cx, 310), htxt, font=font(16, bold=True), fill=MUTED)
        d.line([66, 338, 514, 338], fill=CARD_BORDER, width=2)
        ry = 358
        for r in rows:
            for cx, val in zip(col_x, r):
                d.text((cx, ry), val, font=font(17, mono=True), fill=TEXT if val != r[3] else GREEN)
            d.line([66, ry + 36, 514, ry + 36], fill=(32, 46, 70), width=1)
            ry += 52
        d.text((66, 580), "Tip: Always pass Fermi Temperature in Hartree\n(T_Kelvin × 3.16681 × 10⁻⁶ Ha/K) in HSD!", font=font(14), fill=GOLD)

        # Right: Side-by-side static IS vs FS atoms
        draw_atoms_panel(d, (565, 232, 905, 650), np.array(FE_DATA["positions"][0]), FE_DATA["symbols"],
                         0.0, FE_DATA["d_nn"][0], view="side", metal="Fe", title="IS: N₂* (1.13 Å)")
        draw_atoms_panel(d, (925, 232, W - 40, 650), np.array(FE_DATA["positions"][6]), FE_DATA["symbols"],
                         1.0, FE_DATA["d_nn"][6], view="side", metal="Fe", title="FS: 2N* (2.87 Å)")

    elif sid == "scene4_cineb_method":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        # Animated CI-NEB band settling from straight line onto real curved hill
        draw_card(d, (40, 100, 740, 650))
        d.text((66, 124), "How CI-NEB Finds the Transition State", font=font(23, bold=True), fill=CYAN)
        px0, py0, px1, py1 = 100, 195, 700, 560
        pw, ph = px1 - px0, py1 - py0
        settle = min(1.0, frac * 1.35)
        settle = settle * settle * (3 - 2 * settle)

        # True hill background
        hill = []
        for i in range(81):
            u = i / 80
            ey = interp_scalar(FE_DATA["s_norm"], FE_DATA["rel_e"], u)
            hill.append((px0 + u * pw, py1 - (ey / 5.2) * ph))
        d.line(hill, fill=(60, 88, 138), width=3)

        # Animated elastic band interpolating from flat guess -> true hill
        band_pts = []
        for i, u in enumerate(FE_DATA["s_norm"]):
            e_true = FE_DATA["rel_e"][i]
            e_init = 2.0 + 2.4 * u  # straight high-energy guess
            e_cur = (1 - settle) * e_init + settle * e_true
            bx = px0 + u * pw
            by = py1 - (e_cur / 5.2) * ph
            band_pts.append((bx, by, i))

        d.line([(b[0], b[1]) for b in band_pts], fill=GOLD if settle < 0.8 else BLUE, width=4)
        for bx, by, i in band_pts:
            is_ts = (i == FE_DATA["ts_idx"])
            r = 12 if is_ts and settle > 0.7 else 9
            col = RED if (is_ts and settle > 0.7) else (GREEN if i in (0, 6) else CYAN)
            d.ellipse([bx - r, by - r, bx + r, by + r], fill=col, outline=TEXT, width=2)
            lbl = "IS" if i == 0 else ("FS" if i == 6 else ("TS*" if is_ts else f"{i}"))
            d.text((bx - 10, by - 28), lbl, font=font(14, bold=True), fill=RED if is_ts and settle > 0.7 else TEXT)

        status = "Initial guess: elastic band with virtual springs" if settle < 0.45 else (
                 "Perpendicular forces relax path into lowest valley" if settle < 0.8 else
                 "Climbing image (climb=True) locks onto TS peak!")
        d.text((70, 595), status, font=font(16, bold=True), fill=GOLD if settle < 0.8 else GREEN)

        # Right card: Formulas
        draw_card(d, (765, 100, W - 40, 650))
        d.text((792, 128), "Key Equations", font=font(24, bold=True), fill=ORANGE)
        eqs = [
            ("Forward Activation Barrier", "Ea(fwd) = E_TS − E_IS", BLUE),
            ("Reverse Activation Barrier", "Ea(rev) = E_TS − E_FS", CYAN),
            ("Reaction Energy", "ΔE_rxn  = E_FS − E_IS", GREEN),
            ("Unit Conversion", "1 eV  =  96.485 kJ/mol", PURPLE),
        ]
        ey = 190
        for label, eq, col in eqs:
            d.rounded_rectangle([792, ey, 1212, ey + 82], radius=12, fill=(13, 21, 38), outline=col, width=2)
            d.text((810, ey + 12), label, font=font(15), fill=MUTED)
            d.text((810, ey + 40), eq, font=font(21, bold=True, mono=True), fill=TEXT)
            ey += 102
        d.text((792, 602), "Smooth curve via scipy.interpolate.PchipInterpolator", font=font(13, mono=True), fill=MUTED)

    elif sid == "scene5_fe_animation":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        pos = interp_pos(FE_DATA["s_norm"], FE_DATA["positions"], u_ping)
        d_nn = interp_scalar(FE_DATA["s_norm"], FE_DATA["d_nn"], u_ping)
        cur_e = interp_scalar(FE_DATA["s_norm"], FE_DATA["rel_e"], u_ping)
        draw_atoms_panel(d, (36, 98, 420, 560), pos, FE_DATA["symbols"], u_ping, d_nn, view="side", metal="Fe", title="Side View (x–z)")
        draw_atoms_panel(d, (440, 98, 824, 560), pos, FE_DATA["symbols"], u_ping, d_nn, view="top", metal="Fe", title="Top View (x–y)")
        draw_live_energy_panel(d, (844, 98, W - 36, 560), FE_DATA["s_norm"], FE_DATA["rel_e"], FE_DATA["ts_idx"], u_ping,
                               color=BLUE, y_bounds=(-0.35, 5.35), title="Fe(100) CI-NEB Hill")

        # Bottom live metric strip
        draw_card(d, (36, 578, W - 36, 668), fill=(15, 25, 44), outline=BLUE, lw=2)
        metrics = [
            ("Reaction Coord s", f"{u_ping:.3f}", TEXT),
            ("ΔE (relative)", f"{cur_e:.3f} eV", GOLD),
            ("d(N–N) distance", f"{d_nn:.3f} Å", CYAN),
            ("E_ads(N₂*)", "−1.10 eV", GREEN),
            ("Ea(fwd) at TS", "4.55 eV (439 kJ/mol)", RED),
        ]
        mx = 58
        for lbl, val, col in metrics:
            d.text((mx, 594), lbl, font=font(14), fill=MUTED)
            d.text((mx, 619), val, font=font(19, bold=True, mono=True), fill=col)
            mx += 226

    elif sid == "scene6_nh3_steps":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        # Cycle smoothly across steps A, B, C
        seg = min(2, int(frac * 3))
        u_seg = (frac * 3) - seg
        st = NH3_DATA[seg]
        pos = interp_pos(st["s_norm"], st["positions"], u_seg)
        cur_e = interp_scalar(st["s_norm"], st["rel_e"], u_seg)
        step_labels = ["Step A: N* + H* → NH*", "Step B: NH* + H* → NH₂*", "Step C: NH₂* + H* → NH₃*"]
        step_cols = [BLUE, GREEN, PURPLE]

        draw_atoms_panel(d, (40, 98, 520, 440), pos, st["symbols"], u_seg, None, view="side", metal="Fe",
                         center=(2.4, 1.8, 8.6), title=step_labels[seg])
        draw_card(d, (545, 98, W - 40, 440))
        paste_fit(img, FIG_NH3, (545, 98, W - 40, 440), pad=10)

        # Bottom summary cards for A, B, C, Desorption
        cards = [
            ("Step A: N* + H* → NH*", "ΔE = −2.12 eV  |  Ea = 0.00 eV", BLUE, seg == 0),
            ("Step B: NH* + H* → NH₂*", "ΔE = −1.96 eV  |  Ea = 0.00 eV", GREEN, seg == 1),
            ("Step C: NH₂* + H* → NH₃*", "ΔE = −1.76 eV  |  Ea = 1.78 eV", PURPLE, seg == 2),
            ("D: NH₃* → NH₃(g) + *", "ΔE_des = +2.32 eV (needs heat)", ORANGE, False),
        ]
        cx = 40
        for t, s, col, active in cards:
            draw_card(d, (cx, 462, cx + 286, 560), fill=(24, 38, 66) if active else CARD, outline=col, lw=3 if active else 1)
            d.text((cx + 14, 480), t, font=font(15, bold=True), fill=col)
            d.text((cx + 14, 514), s, font=font(14, mono=True), fill=TEXT)
            cx += 304

        draw_card(d, (40, 580, W - 40, 666), fill=(15, 25, 44), outline=CYAN, lw=1)
        d.text((64, 598), f"Live Step: {step_labels[seg]}   |   Coord s = {u_seg:.2f}   |   ΔE = {cur_e:+.2f} eV",
               font=font(19, bold=True, mono=True), fill=TEXT)
        d.text((64, 630), "All 3 hydrogenation steps are exothermic. Steps A–C are preliminary 40-step NEB profiles.",
               font=font(14), fill=MUTED)

    elif sid == "scene7_bep_fe_vs_cu":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        fe_pos = interp_pos(FE_DATA["s_norm"], FE_DATA["positions"], u_ping)
        cu_pos = interp_pos(CU_DATA["s_norm"], CU_DATA["positions"], u_ping)
        fe_d = interp_scalar(FE_DATA["s_norm"], FE_DATA["d_nn"], u_ping)
        cu_d = interp_scalar(CU_DATA["s_norm"], CU_DATA["d_nn_A"], u_ping)
        fe_e = interp_scalar(FE_DATA["s_norm"], FE_DATA["rel_e"], u_ping)
        cu_e = interp_scalar(CU_DATA["s_norm"], CU_DATA["rel_e_eV"], u_ping)

        # Side-by-side Fe vs Cu animated atoms
        draw_atoms_panel(d, (36, 98, 412, 482), fe_pos, FE_DATA["symbols"], u_ping, fe_d, view="side",
                         metal="Fe", center=(2.866, 2.15, 8.2), title=f"Fe(100) · {fe_d:.2f} Å · {fe_e:.2f} eV")
        draw_atoms_panel(d, (428, 98, 804, 482), cu_pos, CU_DATA["symbols"], u_ping, cu_d, view="side",
                         metal="Cu", center=(2.1, 1.5, 9.0), title=f"Cu(100) · {cu_d:.2f} Å · {cu_e:.2f} eV")

        # Right: Real overlaid comparison figure
        draw_card(d, (820, 98, W - 36, 482))
        paste_fit(img, FIG_CMP, (820, 98, W - 36, 482), pad=8)

        # Bottom BIG BEP callout banner
        draw_card(d, (36, 502, W - 36, 668), fill=(18, 30, 56), outline=ORANGE, lw=3)
        d.text((62, 518), "BEP Scaling Relation:   Ea  ≈  α · ΔE_rxn  +  β", font=font(24, bold=True, mono=True), fill=CYAN)
        d.text((62, 558),
               "Screen dozens of metals using ONLY fast endpoint relaxations (ΔE_rxn or E_ads(N)),\n"
               "then run expensive CI-NEB only on the best candidates!",
               font=font(17), fill=TEXT)
        d.rounded_rectangle([62, 616, W - 62, 654], radius=8, fill=(56, 24, 14), outline=ORANGE, width=2)
        d.text((84, 625),
               "Check:  Cu(100) ΔE_rxn was +0.97 eV worse than Fe(100)   →   Cu barrier was +0.98 eV higher (5.53 vs 4.55 eV)!",
               font=font(16, bold=True), fill=(255, 237, 213))

    elif sid == "scene8_outro":
        draw_header_footer(img, d, sc_idx, total_scenes, sc["title"], prog)
        # 4-stage screening funnel on left
        draw_card(d, (40, 104, 800, 648))
        d.text((68, 130), "Recommended DFTB+ Catalyst Screening Funnel", font=font(25, bold=True), fill=CYAN)
        funnel = [
            ("Stage 1 · Fast Screening", "Dozens of metals via ΔE_rxn / E_ads(N) + BEP scaling", 680, BLUE),
            ("Stage 2 · CI-NEB Barriers", "Draw activation energy hills on top hits with DFTB+", 580, CYAN),
            ("Stage 3 · DFT Validation", "Re-optimize top candidates with spin-polarized PBE/RPBE", 480, PURPLE),
            ("Stage 4 · ΔG‡(T) & Rate", "Add ZPE + entropy corrections → Eyring rate k(T)", 380, GREEN),
        ]
        fy = 198
        for title_f, desc_f, bw, col in funnel:
            bx = 420 - bw // 2
            d.rounded_rectangle([bx, fy, bx + bw, fy + 84], radius=14, fill=(13, 21, 38), outline=col, width=3)
            tw = d.textlength(title_f, font=font(19, bold=True))
            d.text((420 - tw / 2, fy + 14), title_f, font=font(19, bold=True), fill=col)
            dw = d.textlength(desc_f, font=font(14))
            d.text((420 - dw / 2, fy + 48), desc_f, font=font(14), fill=TEXT)
            fy += 108

        # Right card: Branding & credits
        draw_card(d, (828, 104, W - 40, 648), fill=(15, 25, 46), outline=CYAN, lw=2)
        img.paste(LOGO_LG, (1034 - 78, 148), LOGO_LG)
        lines = [
            ("PIEAS", 28, True, TEXT),
            ("Thermal-Fluid Systems Lab", 20, True, CYAN),
            ("Pakistan Institute of Engineering", 15, False, MUTED),
            ("and Applied Sciences, Islamabad", 15, False, MUTED),
            ("", 10, False, MUTED),
            ("Developed by:", 14, False, MUTED),
            ("Syed Shah Jehan Gillani", 18, True, CYAN),
            ("", 8, False, MUTED),
            ("Thank you for watching!", 21, True, ORANGE),
        ]
        ly = 318
        for txt, sz, bold, col in lines:
            if not txt:
                ly += sz
                continue
            fnt = font(sz, bold=bold)
            lw = d.textlength(txt, font=fnt)
            d.text((1034 - lw / 2, ly), txt, font=fnt, fill=col)
            ly += sz + 12

    return img


def render_scene(sc: dict, sc_idx: int, total_scenes: int, total_dur: float) -> Path:
    out_mp4 = SCENES_MP4 / f"{sc['id']}.mp4"
    dur = sc["scene_dur"]
    n_frames = max(1, int(round(dur * FPS)))

    # FFmpeg command: raw RGB24 frames via stdin + padded audio MP3 -> H.264 MP4
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", sc["audio_path"],
        "-af", f"apad=whole_dur={dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(n_frames):
        t_local = fi / FPS
        frame = render_scene_frame(sc, sc_idx, total_scenes, t_local, sc["start"] + t_local, total_dur)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed on {sc['id']} with code {rc}")
    print(f"  Rendered {sc['id']:28s} ({n_frames:4d} frames, {dur:5.2f} s) -> {out_mp4.name}")
    return out_mp4


def main():
    scenes = TIMINGS["scenes"]
    total_dur = TIMINGS["total_dur"]
    part_files = []
    for i, sc in enumerate(scenes):
        part_files.append(render_scene(sc, i, len(scenes), total_dur))

    concat_txt = VIDEO_DIR / "concat.txt"
    with open(concat_txt, "w") as f:
        for p in part_files:
            f.write(f"file '{p}'\n")

    final_mp4 = BASE / "results/PIEAS_TFSL_DFTB_Catalyst_Screening.mp4"
    subprocess.check_call([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", "-movflags", "+faststart",
        str(final_mp4),
    ])
    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"\nDONE! Final video: {final_mp4} ({size_mb:.2f} MB, {total_dur/60:.2f} min)")


if __name__ == "__main__":
    main()
