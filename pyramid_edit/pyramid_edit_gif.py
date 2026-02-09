import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline

# ---- Grid for distributions ----
x_grid, y_grid = np.mgrid[-3:16:.05, -2:16:.05]
pos = np.dstack((x_grid, y_grid))

# Three distributions (matching FlowEdit layout)
# Orange: source video (bottom left)
src_dist = multivariate_normal([2.0, 2.0], [[3.5, 1.2], [1.2, 2.5]])
Z_src = src_dist.pdf(pos)
levels_src = np.linspace(Z_src.max() * 0.05, Z_src.max(), 8)

# Green: target video (bottom right)
tar_dist = multivariate_normal([10.0, 2.0], [[3.5, -1.2], [-1.2, 2.5]])
Z_tar = tar_dist.pdf(pos)
levels_tar = np.linspace(Z_tar.max() * 0.05, Z_tar.max(), 8)

# Blue: Gaussian noise (top center)
noise_dist = multivariate_normal([6.0, 12.5], [[3.0, 0], [0, 1.8]])
Z_noise = noise_dist.pdf(pos)
levels_noise = np.linspace(Z_noise.max() * 0.05, Z_noise.max(), 8)

# ---- Stage boundaries (y coordinates) ----
stage2_top = 4.5     # Stage 2 / Stage 1 boundary
stage1_top = 7.5     # Stage 1 / Stage 0 boundary
stage0_top = 10.5    # Stage 0 / noise boundary

# ---- Key points (FlowEdit-like layout) ----
# Source side - noising goes UP (left arc)
X1_src = np.array([2.0, 2.5])           # source video start
Xe2_src = np.array([3.0, 5.5])          # crosses into Stage 1
Xe1_src = np.array([4.2, 8.8])          # crosses into Stage 0
X0_noise = np.array([5.8, 12.0])        # noise point

# Edit side - denoising goes DOWN (right arc)
Xe1_edit = np.array([8.0, 8.8])         # Stage 0
Xe2_edit = np.array([9.2, 5.5])         # Stage 1
X1_edit = np.array([10.0, 2.5])         # target video end

# Edit trajectory in Stage 2
Xtk_edit = np.array([8.5, 2.8])         # intermediate edit point

# ---- Noising trajectory (FlowEdit-style arc from bottom-left to top-center) ----
noise_knots_x = [X1_src[0], 2.2, Xe2_src[0], 3.5, Xe1_src[0], 5.0, X0_noise[0]]
noise_knots_y = [X1_src[1], 3.8, Xe2_src[1], 7.2, Xe1_src[1], 10.8, X0_noise[1]]
t_n = np.linspace(0, 1, len(noise_knots_x))
cs_nx = CubicSpline(t_n, noise_knots_x)
cs_ny = CubicSpline(t_n, noise_knots_y)
t_fine = np.linspace(0, 1, 300)
noise_cx = cs_nx(t_fine)
noise_cy = cs_ny(t_fine)

# ---- Denoising trajectory (FlowEdit-style arc from top-center to bottom-right) ----
denoise_knots_x = [X0_noise[0], 7.0, Xe1_edit[0], 8.8, Xe2_edit[0], 10.0, X1_edit[0]]
denoise_knots_y = [X0_noise[1], 10.8, Xe1_edit[1], 7.2, Xe2_edit[1], 3.8, X1_edit[1]]
t_d = np.linspace(0, 1, len(denoise_knots_x))
cs_dx = CubicSpline(t_d, denoise_knots_x)
cs_dy = CubicSpline(t_d, denoise_knots_y)
denoise_cx = cs_dx(t_fine)
denoise_cy = cs_dy(t_fine)

# ---- Edit trajectory in Stage 2 (blue) ----
edit_knots_x = [X1_src[0], 4.0, 6.0, 7.5, Xtk_edit[0]]
edit_knots_y = [X1_src[1], 2.8, 3.2, 3.0, Xtk_edit[1]]
t_e = np.linspace(0, 1, len(edit_knots_x))
cs_ex = CubicSpline(t_e, edit_knots_x)
cs_ey = CubicSpline(t_e, edit_knots_y)
edit_cx = cs_ex(t_fine)
edit_cy = cs_ey(t_fine)

# ---- Animation setup ----
# Step 1 (0-19):    Three regions + stage boundaries
# Step 2 (20-64):   Noising trajectory (up): X1_src -> Xe2_src (↓ds) -> Xe1_src (↓ds) -> X0
# Step 3 (65-114):  Denoising trajectory (down): X0 -> Xe1_edit (↑us) -> Xe2_edit (↑us) -> X1_edit
# Step 4 (115-149): Edit trajectory in Stage 2 (blue)
# Step 5 (150-184): Emphasize full path
# Hold (185-209)
total_frames = 210

fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('white')

def dot(ax, pt, color='#333333', size=10, **kw):
    ax.plot(pt[0], pt[1], 'o', color=color, markersize=size,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5, **kw)

def arrow(ax, start, end, color, lw=3, ms=22, **kw):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                mutation_scale=ms), zorder=4, **kw)

def draw_distributions(ax, alpha):
    """Draw three distribution regions (FlowEdit style)."""
    ax.contourf(x_grid, y_grid, Z_src, levels=levels_src,
                cmap='Oranges', alpha=0.8 * alpha, extend='neither')
    ax.contourf(x_grid, y_grid, Z_tar, levels=levels_tar,
                cmap='Greens', alpha=0.8 * alpha, extend='neither')
    ax.contourf(x_grid, y_grid, Z_noise, levels=levels_noise,
                cmap='Blues', alpha=0.8 * alpha, extend='neither')

    ax.text(6.0, 14.2, r'$\mathcal{N}(0, 1)$',
            fontsize=28, fontweight='bold', ha='center', alpha=alpha)
    ax.text(2.0, -0.5, 'Source Video',
            fontsize=20, fontweight='bold', ha='center', alpha=alpha, color='#CC6600')
    ax.text(10.0, -0.5, 'Target Video',
            fontsize=20, fontweight='bold', ha='center', alpha=alpha, color='#227722')

def draw_stages(ax, alpha):
    """Draw stage boundary lines and labels."""
    for y, col in [(stage2_top, '#888888'), (stage1_top, '#888888'), (stage0_top, '#888888')]:
        ax.axhline(y, color=col, linewidth=1.5, linestyle='--', alpha=0.5 * alpha,
                   xmin=0.05, xmax=0.95, zorder=1)

    # Stage labels (right side)
    ax.text(13.5, (0 + stage2_top) / 2, 'Stage 2\n(high-res)',
            fontsize=14, fontweight='bold', ha='center', va='center', alpha=alpha, color='#555555')
    ax.text(13.5, (stage2_top + stage1_top) / 2, 'Stage 1\n(mid-res)',
            fontsize=14, fontweight='bold', ha='center', va='center', alpha=alpha, color='#555555')
    ax.text(13.5, (stage1_top + stage0_top) / 2, 'Stage 0\n(low-res)',
            fontsize=14, fontweight='bold', ha='center', va='center', alpha=alpha, color='#555555')

def draw_downsample_label(ax, y, side='left', alpha=1.0):
    if side == 'left':
        x = 1.0
        label = r'$\downarrow$ downsample'
        color = '#CC6600'
    else:
        x = 11.5
        label = r'$\uparrow$ upsample'
        color = '#227722'
    ax.text(x, y + 0.3, label, fontsize=12, fontweight='bold', color=color,
            ha='center', va='center', alpha=alpha,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow',
                      edgecolor=color, alpha=0.7 * alpha))

def animate(frame):
    ax.clear()
    ax.set_xlim(-2.5, 15)
    ax.set_ylim(-1.5, 15.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor('white')

    # ---- Step 1: Three regions + stage boundaries (frames 0-19) ----
    alpha1 = min(1.0, (frame + 1) / 12)
    draw_distributions(ax, alpha1)
    draw_stages(ax, alpha1)

    # ---- Step 2: Noising trajectory going UP (frames 20-64) ----
    if frame >= 20:
        prog = min(1.0, (frame - 20) / 36)

        # Source start point
        dot(ax, X1_src, color='#CC6600')
        ax.text(X1_src[0] - 1.8, X1_src[1] + 0.3,
                r'$X_1^{src}$', fontsize=22, fontweight='bold')

        # Draw noising trajectory progressively
        n_pts = max(2, int(prog * len(noise_cx)))
        ax.plot(noise_cx[:n_pts], noise_cy[:n_pts],
                color='#555555', linewidth=1.5, zorder=3)
        if n_pts >= 5:
            arrow(ax, (noise_cx[n_pts-5], noise_cy[n_pts-5]),
                  (noise_cx[n_pts-1], noise_cy[n_pts-1]),
                  color='#555555', lw=1.5, ms=18)

        # Xe2_src + downsample label at Stage 2/1 boundary (~30%)
        if prog > 0.28:
            a2 = min(1.0, (prog - 0.28) / 0.15)
            dot(ax, Xe2_src, color='#333333', alpha=a2)
            ax.text(Xe2_src[0] - 2.0, Xe2_src[1] + 0.3,
                    r'$X_{e_2}^{src}$', fontsize=20, fontweight='bold', alpha=a2)
            draw_downsample_label(ax, stage2_top, side='left', alpha=a2)

        # Xe1_src + downsample label at Stage 1/0 boundary (~58%)
        if prog > 0.55:
            a3 = min(1.0, (prog - 0.55) / 0.15)
            dot(ax, Xe1_src, color='#333333', alpha=a3)
            ax.text(Xe1_src[0] - 2.0, Xe1_src[1] + 0.3,
                    r'$X_{e_1}^{src}$', fontsize=20, fontweight='bold', alpha=a3)
            draw_downsample_label(ax, stage1_top, side='left', alpha=a3)

        # X0_noise when done
        if prog >= 1.0:
            dot(ax, X0_noise, color='black')
            ax.text(X0_noise[0] - 1.5, X0_noise[1] + 0.5,
                    r'$X_0$', fontsize=22, fontweight='bold', color='black')

    # ---- Step 3: Denoising trajectory going DOWN (frames 65-114) ----
    if frame >= 65:
        # Keep full noising trajectory faded
        ax.plot(noise_cx, noise_cy, color='#555555', linewidth=2.5, zorder=3, alpha=0.4)
        arrow(ax, (noise_cx[-5], noise_cy[-5]), (noise_cx[-1], noise_cy[-1]),
              color='#555555', lw=2, ms=16)
        dot(ax, X0_noise, color='black')
        ax.text(X0_noise[0] - 1.5, X0_noise[1] + 0.5,
                r'$X_0$', fontsize=22, fontweight='bold', color='black')

        prog = min(1.0, (frame - 65) / 40)

        # Denoising trajectory
        n_pts = max(2, int(prog * len(denoise_cx)))
        ax.plot(denoise_cx[:n_pts], denoise_cy[:n_pts],
                color='#227722', linewidth=1.5, zorder=3)
        if n_pts >= 5:
            arrow(ax, (denoise_cx[n_pts-5], denoise_cy[n_pts-5]),
                  (denoise_cx[n_pts-1], denoise_cy[n_pts-1]),
                  color='#227722', lw=3, ms=18)

        # Xe1_edit + upsample at Stage 0/1 boundary (~25%)
        if prog > 0.22:
            a2 = min(1.0, (prog - 0.22) / 0.15)
            dot(ax, Xe1_edit, color='#333333', alpha=a2)
            ax.text(Xe1_edit[0] + 0.5, Xe1_edit[1] + 0.3,
                    r'$X_{e_1}^{edit}$', fontsize=20, fontweight='bold', alpha=a2)
            draw_downsample_label(ax, stage1_top, side='right', alpha=a2)

        # Xe2_edit + upsample at Stage 1/2 boundary (~55%)
        if prog > 0.52:
            a3 = min(1.0, (prog - 0.52) / 0.15)
            dot(ax, Xe2_edit, color='#333333', alpha=a3)
            ax.text(Xe2_edit[0] + 0.5, Xe2_edit[1] + 0.3,
                    r'$X_{e_2}^{edit}$', fontsize=20, fontweight='bold', alpha=a3)
            draw_downsample_label(ax, stage2_top, side='right', alpha=a3)

        # X1_edit at end
        if prog >= 1.0:
            dot(ax, X1_edit, color='#227722')
            ax.text(X1_edit[0] + 0.5, X1_edit[1] + 0.3,
                    r'$X_1^{edit}$', fontsize=22, fontweight='bold')

    # ---- Step 4: Edit trajectory in Stage 2 (blue) (frames 115-149) ----
    if frame >= 115:
        # Keep previous trajectories faded
        ax.plot(noise_cx, noise_cy, color='#555555', linewidth=2, zorder=3, alpha=0.3)
        ax.plot(denoise_cx, denoise_cy, color='#227722', linewidth=2, zorder=3, alpha=0.3)

        prog = min(1.0, (frame - 115) / 25)
        n_pts = max(2, int(prog * len(edit_cx)))
        ax.plot(edit_cx[:n_pts], edit_cy[:n_pts],
                color='#3355CC', linewidth=3, zorder=6)
        if n_pts >= 5:
            arrow(ax, (edit_cx[n_pts-5], edit_cy[n_pts-5]),
                  (edit_cx[n_pts-1], edit_cy[n_pts-1]),
                  color='#3355CC', lw=3, ms=22)

        dot(ax, X1_src, color='#CC6600', size=12)

        if prog >= 1.0:
            dot(ax, Xtk_edit, color='#333333', size=12)
            ax.text(Xtk_edit[0] + 0.3, Xtk_edit[1] - 0.8,
                    r'$X_{t_k}^{edit}$', fontsize=20, fontweight='bold', color='#3355CC')

    # ---- Step 5: Emphasize full path (frames 150-184) ----
    if frame >= 150:
        prog = min(1.0, (frame - 150) / 20)

        # All trajectories
        ax.plot(noise_cx, noise_cy, color='#555555', linewidth=2.5, zorder=3, alpha=0.6)
        arrow(ax, (noise_cx[-5], noise_cy[-5]), (noise_cx[-1], noise_cy[-1]),
              color='#555555', lw=2, ms=16)
        ax.plot(denoise_cx, denoise_cy, color='#227722', linewidth=2.5, zorder=3, alpha=0.6)
        arrow(ax, (denoise_cx[-5], denoise_cy[-5]), (denoise_cx[-1], denoise_cy[-1]),
              color='#227722', lw=2, ms=16)
        ax.plot(edit_cx, edit_cy, color='#3355CC', linewidth=4, zorder=6)
        arrow(ax, (edit_cx[-5], edit_cy[-5]), (edit_cx[-1], edit_cy[-1]),
              color='#3355CC', lw=4, ms=22)

        # Downsample / upsample labels
        draw_downsample_label(ax, stage2_top, side='left')
        draw_downsample_label(ax, stage1_top, side='left')
        draw_downsample_label(ax, stage1_top, side='right')
        draw_downsample_label(ax, stage2_top, side='right')

    # ---- Persistent labels during steps 2-3 ----
    if 38 <= frame < 115:
        dot(ax, Xe2_src, color='#333333')
        ax.text(Xe2_src[0] - 2.0, Xe2_src[1] + 0.3,
                r'$X_{e_2}^{src}$', fontsize=20, fontweight='bold')
    if 50 <= frame < 115:
        dot(ax, Xe1_src, color='#333333')
        ax.text(Xe1_src[0] - 2.0, Xe1_src[1] + 0.3,
                r'$X_{e_1}^{src}$', fontsize=20, fontweight='bold')

    plt.tight_layout()

anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
anim.save('pyramid_edit/pyramid_edit.gif', writer=PillowWriter(fps=7), dpi=150)
plt.close()
print('Saved pyramid_edit/pyramid_edit.gif')
