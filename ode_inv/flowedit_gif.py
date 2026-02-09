import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline

# ---- Precompute all data ----
x_grid, y_grid = np.mgrid[-3:14:.05, -2:15:.05]
pos = np.dstack((x_grid, y_grid))

# Three distributions
src_dist = multivariate_normal([1.5, 2], [[3.5, 1.5], [1.5, 3.0]])
Z_src = src_dist.pdf(pos)
levels_src = np.linspace(Z_src.max() * 0.05, Z_src.max(), 8)

tar_dist = multivariate_normal([9.5, 2], [[3.5, -1.5], [-1.5, 3.0]])
Z_tar = tar_dist.pdf(pos)
levels_tar = np.linspace(Z_tar.max() * 0.05, Z_tar.max(), 8)

noise_dist = multivariate_normal([5.5, 11.5], [[2.5, 0], [0, 2.5]])
Z_noise = noise_dist.pdf(pos)
levels_noise = np.linspace(Z_noise.max() * 0.05, Z_noise.max(), 8)

# ---- Key points ----
Zhat_0_src = np.array([2.0, 3.0])
Z1_FE = Zhat_0_src.copy()               # SAME POINT
epsilon = np.array([4.8, 11.5])          # noise point in N(0,I)
t_interp = 0.5
Zhat_t_src = (1 - t_interp) * Zhat_0_src + t_interp * epsilon

Zt_FE = np.array([5.5, 2.8])
Z0_FE = np.array([9.5, 2.8])

# Parallelogram law: Zhat_t_tar = Zt_FE + (Zhat_t_src - Zhat_0_src)
displacement = Zhat_t_src - Zhat_0_src
Zhat_t_tar = Zt_FE + displacement

# Velocities
V_src = np.array([0.2, -2.0])
V_tar = np.array([1.5, -1.8])
V_delta = V_tar - V_src

# Z_{t+1}^FE = Zt_FE + V_delta (next point after applying delta)
Zt1_FE = Zt_FE + V_delta

# Common start point for vector comparison
common_pt = np.array([5.0, 6.0])

# FE trajectory curve: Z1_FE -> Z0_FE (passing through Zt_FE and Zt1_FE)
fe_knots_x = [Z1_FE[0], 3.5, Zt_FE[0], Zt1_FE[0], 8.2, Z0_FE[0]]
fe_knots_y = [Z1_FE[1], 2.6, Zt_FE[1], Zt1_FE[1], 2.9, Z0_FE[1]]
t_fe = np.linspace(0, 1, len(fe_knots_x))
cs_fe_x = CubicSpline(t_fe, fe_knots_x)
cs_fe_y = CubicSpline(t_fe, fe_knots_y)
t_fine = np.linspace(0, 1, 200)
fe_curve_x = cs_fe_x(t_fine)
fe_curve_y = cs_fe_y(t_fine)

# ---- Animation setup ----
# Step 1 (frames 0-19):     Three regions
# Step 2 (frames 20-49):    Zhat_0^src, ε, interpolation, Zhat_t^src
# Step 3 (frames 50-69):    Z1_FE(=Zhat_0^src), Zt_FE, FE arrow
# Step 4 (frames 70-99):    Parallelogram -> Zhat_t_tar
# Step 5a (frames 100-124): V_src (green) + V_tar (red) at original positions
# Step 5b (frames 125-154): Move both vectors to common start point
# Step 6a (frames 155-174): Show V_delta (orange) at common point
# Step 6b (frames 175-204): Slide V_delta to Zt_FE (orange)
# Step 6b (frames 175-214): Slide V_delta to Zt_FE -> Z_{t+1}^FE
# Step 7 (frames 215-249):  Full FE trajectory emphasized
# Hold   (frames 250-269)
total_frames = 270

fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('white')

def draw_distributions(ax, alpha):
    ax.contourf(x_grid, y_grid, Z_src, levels=levels_src,
                cmap='Oranges', alpha=0.8 * alpha, extend='neither')
    ax.contourf(x_grid, y_grid, Z_tar, levels=levels_tar,
                cmap='Greens', alpha=0.8 * alpha, extend='neither')
    ax.contourf(x_grid, y_grid, Z_noise, levels=levels_noise,
                cmap='Blues', alpha=0.8 * alpha, extend='neither')
    ax.text(5.5, 14.0, r'$\mathcal{N}(0, I)$',
            fontsize=30, fontweight='bold', ha='center', alpha=alpha)
    ax.text(5.5, 13.2, 'Gaussian Noise',
            fontsize=20, fontweight='bold', ha='center', alpha=alpha, color='#3355AA')
    ax.text(1.5, -0.5, 'Source Image',
            fontsize=20, fontweight='bold', ha='center', alpha=alpha, color='#CC6600')
    ax.text(9.5, -0.5, 'Target Image',
            fontsize=20, fontweight='bold', ha='center', alpha=alpha, color='#227722')

def dot(ax, pt, color='#333333', size=10, **kw):
    ax.plot(pt[0], pt[1], 'o', color=color, markersize=size,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5, **kw)

def arrow(ax, start, end, color, lw=3, ms=22, **kw):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                mutation_scale=ms), zorder=4, **kw)

def draw_parallelogram(ax, alpha=0.6):
    ax.plot([Zhat_0_src[0], Zhat_t_src[0]], [Zhat_0_src[1], Zhat_t_src[1]],
            color='gray', linewidth=2, linestyle='--', alpha=alpha, zorder=2)
    ax.plot([Zhat_0_src[0], Zt_FE[0]], [Zhat_0_src[1], Zt_FE[1]],
            color='gray', linewidth=2, linestyle='--', alpha=alpha, zorder=2)
    ax.plot([Zt_FE[0], Zhat_t_tar[0]], [Zt_FE[1], Zhat_t_tar[1]],
            color='gray', linewidth=2, linestyle='--', alpha=alpha, zorder=2)
    ax.plot([Zhat_t_src[0], Zhat_t_tar[0]], [Zhat_t_src[1], Zhat_t_tar[1]],
            color='gray', linewidth=2, linestyle='--', alpha=alpha, zorder=2)
    pgon = plt.Polygon([Zhat_0_src, Zhat_t_src, Zhat_t_tar, Zt_FE],
                       alpha=0.12 * (alpha / 0.6), color='gray', zorder=1)
    ax.add_patch(pgon)

def draw_step2_persistent(ax):
    dot(ax, Zhat_0_src, color='#333333')
    ax.text(Zhat_0_src[0] - 1.5, Zhat_0_src[1] + 0.6,
            r'$\hat{Z}_0^{src}$', fontsize=24, fontweight='bold')
    dot(ax, epsilon, color='#3355AA')
    ax.text(epsilon[0] + 0.4, epsilon[1] + 0.3, r'$\epsilon$',
            fontsize=24, fontweight='bold', color='#3355AA')
    ax.plot([Zhat_0_src[0], epsilon[0]], [Zhat_0_src[1], epsilon[1]],
            color='lightblue', linewidth=2, alpha=0.7, zorder=2)
    dot(ax, Zhat_t_src, color='#333333')
    ax.text(Zhat_t_src[0] - 1.8, Zhat_t_src[1] + 0.5,
            r'$\hat{Z}_t^{src}$', fontsize=24, fontweight='bold')

def draw_step3_persistent(ax):
    dot(ax, Z1_FE, color='#333388')
    ax.text(Z1_FE[0] - 0.8, Z1_FE[1] - 1.0,
            r'$Z_1^{FE}$', fontsize=24, fontweight='bold', color='#3355AA')
    arrow(ax, Z1_FE, Zt_FE, color='#4466CC', lw=3)
    dot(ax, Zt_FE, color='#333388')
    ax.text(Zt_FE[0] - 0.3, Zt_FE[1] - 1.0,
            r'$Z_t^{FE}$', fontsize=24, fontweight='bold', color='#3355AA')

def draw_step4_persistent(ax, alpha=0.6):
    draw_parallelogram(ax, alpha)
    dot(ax, Zhat_t_tar, color='#333333')
    ax.text(Zhat_t_tar[0] + 0.4, Zhat_t_tar[1] + 0.5,
            r'$\hat{Z}_t^{tar}$', fontsize=24, fontweight='bold')

def lerp(a, b, t):
    return a + t * (b - a)

def animate(frame):
    ax.clear()
    ax.set_xlim(-2.5, 13)
    ax.set_ylim(-1.5, 15)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor('white')

    # ---- Step 1: Distributions ----
    alpha = min(1.0, (frame + 1) / 12)
    draw_distributions(ax, alpha)

    # ---- Step 2: Interpolation (frames 20-49) ----
    if frame >= 20:
        prog = min(1.0, (frame - 20) / 20)

        dot(ax, Zhat_0_src, color='#333333')
        ax.text(Zhat_0_src[0] - 1.5, Zhat_0_src[1] + 0.6,
                r'$\hat{Z}_0^{src}$', fontsize=24, fontweight='bold')

        if prog > 0.2:
            a2 = min(1.0, (prog - 0.2) / 0.3)
            dot(ax, epsilon, color='#3355AA', alpha=a2)
            ax.text(epsilon[0] + 0.4, epsilon[1] + 0.3, r'$\epsilon$',
                    fontsize=24, fontweight='bold', color='#3355AA', alpha=a2)

        if prog > 0.4:
            a3 = min(1.0, (prog - 0.4) / 0.2)
            ax.plot([Zhat_0_src[0], epsilon[0]], [Zhat_0_src[1], epsilon[1]],
                    color='lightblue', linewidth=2, alpha=0.7 * a3, zorder=2)

        if prog > 0.6:
            a4 = min(1.0, (prog - 0.6) / 0.3)
            dot(ax, Zhat_t_src, color='#333333', alpha=a4)
            ax.text(Zhat_t_src[0] - 1.8, Zhat_t_src[1] + 0.5,
                    r'$\hat{Z}_t^{src}$', fontsize=24, fontweight='bold', alpha=a4)

    # ---- Step 3: Z1_FE, Zt_FE (frames 50-69) ----
    if frame >= 50:
        prog = min(1.0, (frame - 50) / 15)

        dot(ax, Z1_FE, color='#333388')
        ax.text(Z1_FE[0] - 0.8, Z1_FE[1] - 1.0,
                r'$Z_1^{FE}$', fontsize=24, fontweight='bold', color='#3355AA')

        if prog > 0.3:
            a2 = min(1.0, (prog - 0.3) / 0.4)
            end_pt = Z1_FE + a2 * (Zt_FE - Z1_FE)
            arrow(ax, Z1_FE, end_pt, color='#4466CC', lw=3)

        if prog >= 1.0:
            dot(ax, Zt_FE, color='#333388')
            ax.text(Zt_FE[0] - 0.3, Zt_FE[1] - 1.0,
                    r'$Z_t^{FE}$', fontsize=24, fontweight='bold', color='#3355AA')

    # ---- Step 4: Parallelogram (frames 70-99) ----
    if frame >= 70:
        prog = min(1.0, (frame - 70) / 22)

        if prog > 0.0:
            a1 = min(1.0, prog / 0.3)
            ax.plot([Zhat_0_src[0], Zhat_t_src[0]], [Zhat_0_src[1], Zhat_t_src[1]],
                    color='gray', linewidth=2, linestyle='--', alpha=0.6 * a1, zorder=2)
            ax.plot([Zhat_0_src[0], Zt_FE[0]], [Zhat_0_src[1], Zt_FE[1]],
                    color='gray', linewidth=2, linestyle='--', alpha=0.6 * a1, zorder=2)

        if prog > 0.3:
            a2 = min(1.0, (prog - 0.3) / 0.3)
            ax.plot([Zt_FE[0], Zhat_t_tar[0]], [Zt_FE[1], Zhat_t_tar[1]],
                    color='gray', linewidth=2, linestyle='--', alpha=0.6 * a2, zorder=2)
            ax.plot([Zhat_t_src[0], Zhat_t_tar[0]], [Zhat_t_src[1], Zhat_t_tar[1]],
                    color='gray', linewidth=2, linestyle='--', alpha=0.6 * a2, zorder=2)

        if prog > 0.5:
            a3 = min(1.0, (prog - 0.5) / 0.2)
            pgon = plt.Polygon([Zhat_0_src, Zhat_t_src, Zhat_t_tar, Zt_FE],
                               alpha=0.12 * a3, color='gray', zorder=1)
            ax.add_patch(pgon)

        if prog > 0.7:
            a4 = min(1.0, (prog - 0.7) / 0.3)
            dot(ax, Zhat_t_tar, color='#333333', alpha=a4)
            ax.text(Zhat_t_tar[0] + 0.4, Zhat_t_tar[1] + 0.5,
                    r'$\hat{Z}_t^{tar}$', fontsize=24, fontweight='bold', alpha=a4)

    # ---- Step 5a: V_src & V_tar at original positions (frames 100-124) ----
    if frame >= 100:
        draw_step4_persistent(ax)

        prog = min(1.0, (frame - 100) / 18)

        if prog > 0.0:
            a1 = min(1.0, prog / 0.4)
            arrow(ax, Zhat_t_src, Zhat_t_src + V_src * a1, color='green', lw=3)
            if a1 > 0.5:
                ax.text(Zhat_t_src[0] - 2.0, Zhat_t_src[1] - 0.8,
                        r'$V_t^{src}$', fontsize=24, fontweight='bold', color='green',
                        alpha=min(1.0, (a1 - 0.5) / 0.5))
                ax.text(Zhat_t_src[0] - 2.5, Zhat_t_src[1] - 1.6,
                        'src prompt', fontsize=16, fontstyle='italic', color='green',
                        alpha=min(1.0, (a1 - 0.5) / 0.5))

        if prog > 0.5:
            a2 = min(1.0, (prog - 0.5) / 0.4)
            arrow(ax, Zhat_t_tar, Zhat_t_tar + V_tar * a2, color='red', lw=3)
            if a2 > 0.5:
                ax.text(Zhat_t_tar[0] + 1.8, Zhat_t_tar[1] - 0.3,
                        r'$V_t^{tar}$', fontsize=24, fontweight='bold', color='red',
                        alpha=min(1.0, (a2 - 0.5) / 0.5))
                ax.text(Zhat_t_tar[0] + 1.8, Zhat_t_tar[1] - 1.1,
                        'tar prompt', fontsize=16, fontstyle='italic', color='red',
                        alpha=min(1.0, (a2 - 0.5) / 0.5))

    # ---- Step 5b: Move both vectors to common start (frames 125-154) ----
    if frame >= 125:
        draw_step4_persistent(ax)
        prog = min(1.0, (frame - 125) / 22)

        # Interpolate start positions from original to common_pt
        src_start = lerp(Zhat_t_src, common_pt, prog)
        tar_start = lerp(Zhat_t_tar, common_pt, prog)

        arrow(ax, src_start, src_start + V_src, color='green', lw=3)
        ax.text(src_start[0] + V_src[0] - 0.5, src_start[1] + V_src[1] - 0.5,
                r'$V_t^{src}$', fontsize=22, fontweight='bold', color='green')

        arrow(ax, tar_start, tar_start + V_tar, color='red', lw=3)
        ax.text(tar_start[0] + V_tar[0] + 0.3, tar_start[1] + V_tar[1] - 0.3,
                r'$V_t^{tar}$', fontsize=22, fontweight='bold', color='red')

        # When converged, show V_delta
        if prog >= 1.0:
            dot(ax, common_pt, color='#333333', size=8)

    # ---- Step 6a: Show V_delta at common point (frames 155-174) ----
    if frame >= 155:
        draw_step4_persistent(ax)
        prog = min(1.0, (frame - 155) / 15)

        # Both vectors at common_pt
        arrow(ax, common_pt, common_pt + V_src, color='green', lw=3)
        ax.text(common_pt[0] + V_src[0] - 0.5, common_pt[1] + V_src[1] - 0.5,
                r'$V_t^{src}$', fontsize=22, fontweight='bold', color='green')
        arrow(ax, common_pt, common_pt + V_tar, color='red', lw=3)
        ax.text(common_pt[0] + V_tar[0] + 0.3, common_pt[1] + V_tar[1] - 0.3,
                r'$V_t^{tar}$', fontsize=22, fontweight='bold', color='red')
        dot(ax, common_pt, color='#333333', size=8)

        # V_delta: from tip of V_src to tip of V_tar (orange)
        src_tip = common_pt + V_src
        tar_tip = common_pt + V_tar
        if prog > 0.0:
            a1 = min(1.0, prog / 0.6)
            arrow(ax, src_tip, lerp(src_tip, tar_tip, a1), color='darkorange', lw=3)
            if a1 > 0.4:
                mid = (src_tip + tar_tip) / 2
                ax.text(mid[0] - 0.2, mid[1] + 0.5,
                        r'$V_t^{\Delta}$', fontsize=24, fontweight='bold', color='darkorange',
                        alpha=min(1.0, (a1 - 0.4) / 0.4))

    # ---- Step 6b: Slide V_delta to Zt_FE -> lands at Z_{t+1}^FE (frames 175-214) ----
    if frame >= 175:
        draw_step4_persistent(ax, alpha=0.4)
        prog = min(1.0, (frame - 175) / 28)

        # Fade out the comparison vectors
        fade = max(0.0, 1.0 - prog * 1.5)
        if fade > 0:
            arrow(ax, common_pt, common_pt + V_src, color='green', lw=2)
            arrow(ax, common_pt, common_pt + V_tar, color='red', lw=2)

        # V_delta sliding from common_pt+V_src to Zt_FE
        src_tip = common_pt + V_src
        delta_start = lerp(src_tip, Zt_FE, prog)
        delta_end = delta_start + V_delta
        arrow(ax, delta_start, delta_end, color='darkorange', lw=3)

        mid = delta_start + V_delta * 0.5
        ax.text(mid[0] - 0.3, mid[1] - 0.8,
                r'$V_t^{\Delta}$', fontsize=24, fontweight='bold', color='darkorange')

        # When arrived at Zt_FE, show Z_{t+1}^FE at the tip
        if prog >= 1.0:
            dot(ax, Zt_FE, color='#333388', size=12)
            dot(ax, Zt1_FE, color='#333388', size=12)
            ax.text(Zt1_FE[0] + 0.3, Zt1_FE[1] + 0.3,
                    r'$Z_{t+1}^{FE}$', fontsize=24, fontweight='bold', color='#3355AA')

    # ---- Step 7: Full FE trajectory (frames 215-249) ----
    if frame >= 215:
        draw_step4_persistent(ax, alpha=0.3)

        # Keep V_delta at Zt_FE
        arrow(ax, Zt_FE, Zt1_FE, color='darkorange', lw=3)
        mid_fe = (Zt_FE + Zt1_FE) / 2
        # ax.text(mid_fe[0] - 0.3, mid_fe[1] - 0.8,
        #         r'$V_t^{\Delta}$', fontsize=22, fontweight='bold', color='darkorange')
        dot(ax, Zt1_FE, color='#333388', size=10)
        # ax.text(Zt1_FE[0] + 0.3, Zt1_FE[1] + 0.5,
        #         r'$Z_{t+1}^{FE}$', fontsize=22, fontweight='bold', color='#3355AA')

        # Faded src/tar arrows
        arrow(ax, Zhat_t_src, Zhat_t_src + V_src, color='green', lw=2)
        arrow(ax, Zhat_t_tar, Zhat_t_tar + V_tar, color='red', lw=2)

        prog = min(1.0, (frame - 215) / 25)
        n_pts = max(2, int(prog * len(fe_curve_x)))
        ax.plot(fe_curve_x[:n_pts], fe_curve_y[:n_pts],
                color='#4466CC', linewidth=4, zorder=6)

        if n_pts >= 5:
            arrow(ax, (fe_curve_x[n_pts-4], fe_curve_y[n_pts-4]),
                  (fe_curve_x[n_pts-1], fe_curve_y[n_pts-1]),
                  color='#4466CC', lw=4, ms=24)

        dot(ax, Z1_FE, color='#333388', size=12)
        ax.text(Z1_FE[0] - 0.8, Z1_FE[1] - 1.0,
                r'$Z_1^{FE}$', fontsize=26, fontweight='bold', color='#3355AA')

        if prog >= 1.0:
            dot(ax, Z0_FE, color='#333388', size=12)
            ax.text(Z0_FE[0] + 0.3, Z0_FE[1] - 1.0,
                    r'$Z_0^{FE}$', fontsize=26, fontweight='bold', color='#3355AA')

    # ---- Persistent elements for intermediate steps ----
    if 35 <= frame < 215:
        draw_step2_persistent(ax)
    if 60 <= frame < 215:
        draw_step3_persistent(ax)

    plt.tight_layout()

anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
anim.save('ode_inv/flowedit.gif', writer=PillowWriter(fps=7), dpi=150)
plt.close()
print('Saved ode_inv/flowedit.gif')
