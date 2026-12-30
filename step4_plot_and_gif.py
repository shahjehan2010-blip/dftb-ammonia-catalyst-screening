"""Step 4: Generate static energy profile PNG, animated GIF, and JSON coords for HTML animation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.interpolate import PchipInterpolator
from ase.io import read

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
STRUCT_DIR = BASE_DIR / "structures"
OUT_DIR = BASE_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = BASE_DIR / "work/step3_cineb/cineb_summary.json"

with open(SUMMARY_PATH) as f:
    summary = json.load(f)

images = read(str(STRUCT_DIR / "cineb_final.traj"), index=":")
s_norm = np.array(summary["path_coord_norm"])
rel_e = np.array(summary["rel_energies_eV"])
d_nn = np.array(summary["d_NN_A"])
h_nfe = np.array(summary["height_N_above_Fe_A"])
ts_idx = summary["ts_index"]

# Smooth monotone cubic interpolation for visual curve
s_fine = np.linspace(0, 1, 240)
e_interp = PchipInterpolator(s_norm, rel_e)
d_interp = PchipInterpolator(s_norm, d_nn)
h_interp = PchipInterpolator(s_norm, h_nfe)

# 1. Static publication-quality figure
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]})
fig.patch.set_facecolor("white")

ax1.plot(s_fine, e_interp(s_fine), color="#2563eb", lw=2.4, label="MEP (PCHIP spline)")
ax1.scatter(s_norm, rel_e, s=65, color="#1d4ed8", edgecolor="white", linewidth=1.2, zorder=5, label="CI-NEB images")
ax1.scatter([s_norm[ts_idx]], [rel_e[ts_idx]], s=120, color="#dc2626", marker="*", zorder=6,
            label=f"TS (Img {ts_idx}): $E_a$ = {summary['Ea_forward_eV']:.2f} eV")

ax1.annotate(
    f"IS: N₂*\n0.00 eV",
    (s_norm[0], rel_e[0]), xytext=(0.02, 0.72), textcoords="data",
    fontsize=9.5, color="#1e293b", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.0),
)
ax1.annotate(
    f"TS: $E_a^{{fwd}}$ = {summary['Ea_forward_eV']:.2f} eV\n({summary['Ea_forward_kJmol']:.1f} kJ/mol)",
    (s_norm[ts_idx], rel_e[ts_idx]), xytext=(0.48, rel_e[ts_idx] + 0.15),
    fontsize=9.5, color="#b91c1c", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
)
ax1.annotate(
    f"FS: 2N*\n{rel_e[-1]:.2f} eV",
    (s_norm[-1], rel_e[-1]), xytext=(0.82, rel_e[-1] - 0.95),
    fontsize=9.5, color="#0f766e", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
)

ax1.set_ylabel("Relative Energy, ΔE (eV)", fontsize=11, fontweight="bold")
ax1.set_title("DFTB+ CI-NEB: N₂* → 2N* Dissociation on Fe(100) (trans3d-0-1 + mio-1-1)", fontsize=11.5, fontweight="bold", pad=10)
ax1.set_ylim(-0.35, rel_e[ts_idx] + 0.85)
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", frameon=True, fontsize=9)

ax2.plot(s_fine, d_interp(s_fine), color="#0d9488", lw=2.2, label="N–N distance d(N–N)")
ax2.scatter(s_norm, d_nn, s=42, color="#0f766e", zorder=5)
ax2.plot(s_fine, h_interp(s_fine), color="#d97706", lw=2.2, ls="--", label="N height above Fe(100)")
ax2.scatter(s_norm, h_nfe, s=42, color="#b45309", zorder=5)
ax2.axvline(s_norm[ts_idx], color="#dc2626", ls=":", lw=1.2, alpha=0.7)
ax2.set_xlabel("Normalized Reaction Coordinate", fontsize=11, fontweight="bold")
ax2.set_ylabel("Distance (Å)", fontsize=11, fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.35)
ax2.legend(loc="center left", frameon=True, fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "energy_profile.png", dpi=180)
plt.close(fig)

# 2. Export compact JSON coordinates for interactive HTML widget
pos_arr = np.array([img.get_positions() for img in images])  # (7, 14, 3)
symbols = images[0].get_chemical_symbols()
cell = images[0].cell.lengths().tolist()

export_data = {
    "symbols": symbols,
    "cell": [round(x, 4) for x in cell],
    "s_norm": [round(float(x), 4) for x in s_norm],
    "rel_e": [round(float(x), 4) for x in rel_e],
    "d_nn": [round(float(x), 4) for x in d_nn],
    "h_nfe": [round(float(x), 4) for x in h_nfe],
    "ts_idx": int(ts_idx),
    "positions": np.round(pos_arr, 4).tolist(),
}
with open(OUT_DIR / "animation_data.json", "w") as f:
    json.dump(export_data, f)

# 3. Animated GIF: Side view + Top view + Live Energy Profile
n_frames = 56
# Ping-pong smoothly from 0 -> 1 -> 0 with slight pause at ends
t_fwd = np.linspace(0, 1, n_frames // 2)
t_all = np.concatenate([t_fwd, t_fwd[::-1]])

fig = plt.figure(figsize=(10.5, 4.6), dpi=110)
fig.patch.set_facecolor("#ffffff")
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.35], wspace=0.28)
ax_side = fig.add_subplot(gs[0, 0])
ax_top = fig.add_subplot(gs[0, 1])
ax_eng = fig.add_subplot(gs[0, 2])

ax_eng.plot(s_fine, e_interp(s_fine), color="#2563eb", lw=2.2)
ax_eng.scatter(s_norm, rel_e, s=38, color="#1d4ed8", alpha=0.65, zorder=4)
ax_eng.scatter([s_norm[ts_idx]], [rel_e[ts_idx]], s=95, color="#dc2626", marker="*", zorder=5)
dot_eng, = ax_eng.plot([], [], "o", color="#f97316", markersize=10, markeredgecolor="#7c2d12", markeredgewidth=1.4, zorder=6)
ax_eng.set_xlim(-0.04, 1.04)
ax_eng.set_ylim(-0.35, rel_e[ts_idx] + 0.75)
ax_eng.set_xlabel("Reaction Coordinate", fontsize=9.5, fontweight="bold")
ax_eng.set_ylabel("ΔE (eV)", fontsize=9.5, fontweight="bold")
ax_eng.set_title("Energy Profile", fontsize=10.5, fontweight="bold")
ax_eng.grid(True, ls="--", alpha=0.3)

def interp_pos(u):
    # Piecewise linear interpolation between NEB images along s_norm
    idx = np.searchsorted(s_norm, u, side="right") - 1
    idx = int(np.clip(idx, 0, len(images) - 2))
    denom = max(s_norm[idx + 1] - s_norm[idx], 1e-9)
    alpha = (u - s_norm[idx]) / denom
    return (1 - alpha) * pos_arr[idx] + alpha * pos_arr[idx + 1]

def update(frame):
    u = float(t_all[frame])
    p = interp_pos(u)
    fe_p = p[:12]
    n_p = p[12:]
    cur_e = float(e_interp(u))
    cur_d = float(d_interp(u))

    # Side view (x vs z)
    ax_side.clear()
    ax_side.set_title("Side View (x–z)", fontsize=10.5, fontweight="bold")
    ax_side.scatter(fe_p[:, 0], fe_p[:, 2], s=320, color="#94a3b8", edgecolor="#334155", lw=1.2, zorder=2, label="Fe")
    # Bond line between N atoms if intact/breaking
    if cur_d < 2.25:
        lw_bond = max(0.8, 3.8 * (1.0 - (cur_d - 1.1) / 1.3))
        ls_bond = "-" if cur_d < 1.6 else "--"
        ax_side.plot(n_p[:, 0], n_p[:, 2], color="#1e40af", lw=lw_bond, ls=ls_bond, zorder=3)
    ax_side.scatter(n_p[:, 0], n_p[:, 2], s=230, color="#2563eb", edgecolor="#1e3a8a", lw=1.3, zorder=4, label="N")
    ax_side.set_xlim(-0.7, 6.4)
    ax_side.set_ylim(5.3, 11.7)
    ax_side.set_xlabel("x (Å)", fontsize=9.5)
    ax_side.set_ylabel("z (Å)", fontsize=9.5)
    ax_side.set_aspect("equal", adjustable="box")
    ax_side.grid(True, ls=":", alpha=0.3)

    # Top view (x vs y) showing periodic cell
    ax_top.clear()
    ax_top.set_title("Top View (x–y)", fontsize=10.5, fontweight="bold")
    top_fe = fe_p[8:12]
    mid_fe = fe_p[4:8]
    ax_top.plot([0, cell[0], cell[0], 0, 0], [0, 0, cell[1], cell[1], 0], color="#cbd5e1", lw=1.2, ls="--")
    ax_top.scatter(mid_fe[:, 0], mid_fe[:, 1], s=240, color="#cbd5e1", edgecolor="#64748b", lw=0.9, zorder=1)
    ax_top.scatter(top_fe[:, 0], top_fe[:, 1], s=320, color="#94a3b8", edgecolor="#334155", lw=1.2, zorder=2)
    if cur_d < 2.25:
        lw_bond = max(0.8, 3.8 * (1.0 - (cur_d - 1.1) / 1.3))
        ls_bond = "-" if cur_d < 1.6 else "--"
        ax_top.plot(n_p[:, 0], n_p[:, 1], color="#1e40af", lw=lw_bond, ls=ls_bond, zorder=3)
    ax_top.scatter(n_p[:, 0], n_p[:, 1], s=230, color="#2563eb", edgecolor="#1e3a8a", lw=1.3, zorder=4)
    ax_top.set_xlim(-0.7, 6.4)
    ax_top.set_ylim(-0.7, 6.4)
    ax_top.set_xlabel("x (Å)", fontsize=9.5)
    ax_top.set_ylabel("y (Å)", fontsize=9.5)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.grid(True, ls=":", alpha=0.3)

    dot_eng.set_data([u], [cur_e])
    fig.suptitle(
        f"N₂* → 2N* on Fe(100)  |  s = {u:.2f}  |  d(N–N) = {cur_d:.2f} Å  |  ΔE = {cur_e:.2f} eV",
        fontsize=11.5, fontweight="bold", y=0.98,
    )
    return dot_eng,

anim = FuncAnimation(fig, update, frames=n_frames, interval=85, blit=False)
anim.save(OUT_DIR / "n2_dissociation_fe100.gif", writer=PillowWriter(fps=12))
plt.close(fig)

print("Generated:")
print(" -", OUT_DIR / "energy_profile.png")
print(" -", OUT_DIR / "n2_dissociation_fe100.gif")
print(" -", OUT_DIR / "animation_data.json")
