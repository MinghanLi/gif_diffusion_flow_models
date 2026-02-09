import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline

# ---- Precompute all data ----
x_grid, y_grid = np.mgrid[-4:14:.05, -2:14:.05]
pos = np.dstack((x_grid, y_grid))

# Three distributions
# Green: source image distribution (bottom left)
green_dist = multivariate_normal([2, 2.5], [[3.5, 1.5], [1.5, 3.0]])
Z_green = green_dist.pdf(pos)
levels_green = np.linspace(Z_green.max() * 0.05, Z_green.max(), 8)

# Red: target image distribution (bottom right)
red_dist = multivariate_normal([9, 2.5], [[3.5, -1.5], [-1.5, 3.0]])
Z_red = red_dist.pdf(pos)
levels_red = np.linspace(Z_red.max() * 0.05, Z_red.max(), 8)

# Blue: Gaussian noise N(0, I) (top center)
blue_dist = multivariate_normal([5.5, 11], [[2.0, 0], [0, 2.0]])
Z_blue = blue_dist.pdf(pos)
levels_blue = np.linspace(Z_blue.max() * 0.05, Z_blue.max(), 8)

# Key points
Z0_src = np.array([2.5, 3.0])
Zt_src = np.array([3.8, 7.5])
Z1_src = np.array([5.2, 10.5])

Z1_tar = np.array([5.2, 10.5])
Zt_tar = np.array([7.2, 7.5])
Z0_tar = np.array([8.8, 3.0])

# Noising trajectory: Z0_src -> Z1_src (curved path going up-left)
src_knots_x = [Z0_src[0], 2.8, Zt_src[0], 4.8, Z1_src[0]]
src_knots_y = [Z0_src[1], 5.0, Zt_src[1], 9.5, Z1_src[1]]
t_src = np.linspace(0, 1, len(src_knots_x))
cs_src_x = CubicSpline(t_src, src_knots_x)
cs_src_y = CubicSpline(t_src, src_knots_y)
t_fine = np.linspace(0, 1, 200)
src_curve_x = cs_src_x(t_fine)
src_curve_y = cs_src_y(t_fine)

# Denoising trajectory: Z1_tar -> Z0_tar (curved path going down-right)
tar_knots_x = [Z1_tar[0], 6.2, Zt_tar[0], 8.5, Z0_tar[0]]
tar_knots_y = [Z1_tar[1], 9.5, Zt_tar[1], 5.0, Z0_tar[1]]
t_tar = np.linspace(0, 1, len(tar_knots_x))
cs_tar_x = CubicSpline(t_tar, tar_knots_x)
cs_tar_y = CubicSpline(t_tar, tar_knots_y)
tar_curve_x = cs_tar_x(t_fine)
tar_curve_y = cs_tar_y(t_fine)

# ---- Animation setup ----
# Step 1 (frames 0-24):   Distributions fade in
# Step 2 (frames 25-64):  Noising trajectory Z0_src -> Z1_src
# Step 3 (frames 65-104): Denoising trajectory Z1_tar -> Z0_tar
# Hold   (frames 105-124): Final frame
total_frames = 125

fig, ax = plt.subplots(figsize=(10, 9))
fig.patch.set_facecolor('white')

def animate(frame):
    ax.clear()
    ax.set_xlim(-3, 13)
    ax.set_ylim(-1.5, 14)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor('white')

    # ---- Step 1: Distributions (frames 0-24) ----
    if frame >= 0:
        alpha = min(1.0, (frame + 1) / 15)

        ax.contourf(x_grid, y_grid, Z_green, levels=levels_green,
                    cmap='Oranges', alpha=0.85 * alpha, extend='neither')
        ax.contourf(x_grid, y_grid, Z_red, levels=levels_red,
                    cmap='Greens', alpha=0.85 * alpha, extend='neither')
        ax.contourf(x_grid, y_grid, Z_blue, levels=levels_blue,
                    cmap='Blues', alpha=0.85 * alpha, extend='neither')

        # Region labels
        ax.text(5.5, 13.0, r'$\mathcal{N}(0, I)$',
                fontsize=28, fontweight='bold', ha='center', alpha=alpha)
        ax.text(2, 0.5, 'Source Image',
                fontsize=22, fontweight='bold', ha='center', alpha=alpha, color='#CC6600')
        ax.text(9, 0.5, 'Target Image',
                fontsize=22, fontweight='bold', ha='center', alpha=alpha, color='#227722')
        ax.text(5.5, 12.2, 'Gaussian Noise',
                fontsize=22, fontweight='bold', ha='center', alpha=alpha, color='#3355AA')

    # ---- Step 2: Noising trajectory Z0_src -> Z1_src (frames 25-64) ----
    if frame >= 25:
        prog = min(1.0, (frame - 25) / 35)
        n_pts = max(2, int(prog * len(src_curve_x)))

        # Draw trajectory
        ax.plot(src_curve_x[:n_pts], src_curve_y[:n_pts],
                color='#555555', linewidth=3, zorder=3)

        # Arrow at the tip
        if n_pts >= 3:
            ax.annotate('', xy=(src_curve_x[n_pts-1], src_curve_y[n_pts-1]),
                        xytext=(src_curve_x[n_pts-3], src_curve_y[n_pts-3]),
                        arrowprops=dict(arrowstyle='->', color='#555555',
                                        lw=3, mutation_scale=20), zorder=4)

        # Z0_src point and label
        ax.plot(*Z0_src, 'o', color='#444444', markersize=10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Z0_src[0] - 1.2, Z0_src[1] + 0.5, r'$Z_0^{src}$',
                fontsize=24, fontweight='bold')

        # Zt_src (show after partial progress)
        if prog > 0.4:
            a2 = min(1.0, (prog - 0.4) / 0.2)
            ax.plot(*Zt_src, 'o', color='#444444', markersize=10,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=a2)
            ax.text(Zt_src[0] - 1.8, Zt_src[1] + 0.3, r'$Z_t^{src}$',
                    fontsize=24, fontweight='bold', alpha=a2)

        # Z1_src (show when fully drawn)
        if prog >= 1.0:
            ax.plot(*Z1_src, 'o', color='#444444', markersize=10,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)
            ax.text(Z1_src[0] - 1.5, Z1_src[1] + 0.5, r'$Z_1^{src}$',
                    fontsize=24, fontweight='bold')

    # ---- Step 3: Denoising trajectory Z1_tar -> Z0_tar (frames 65-104) ----
    if frame >= 65:
        # Keep full noising trajectory visible
        ax.plot(src_curve_x, src_curve_y, color='#555555', linewidth=3, zorder=3)
        ax.annotate('', xy=(src_curve_x[-1], src_curve_y[-1]),
                    xytext=(src_curve_x[-3], src_curve_y[-3]),
                    arrowprops=dict(arrowstyle='->', color='#555555',
                                    lw=3, mutation_scale=20), zorder=4)

        # All source labels
        ax.plot(*Z0_src, 'o', color='#444444', markersize=10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Z0_src[0] - 1.2, Z0_src[1] + 0.5, r'$Z_0^{src}$',
                fontsize=24, fontweight='bold')
        ax.plot(*Zt_src, 'o', color='#444444', markersize=10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Zt_src[0] - 1.8, Zt_src[1] + 0.3, r'$Z_t^{src}$',
                fontsize=24, fontweight='bold')
        ax.plot(*Z1_src, 'o', color='#444444', markersize=10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Z1_src[0] - 1.5, Z1_src[1] + 0.5, r'$Z_1^{src}$',
                fontsize=24, fontweight='bold')

        # Denoising trajectory
        prog = min(1.0, (frame - 65) / 35)
        n_pts = max(2, int(prog * len(tar_curve_x)))

        ax.plot(tar_curve_x[:n_pts], tar_curve_y[:n_pts],
                color='#555555', linewidth=3, zorder=3)

        if n_pts >= 3:
            ax.annotate('', xy=(tar_curve_x[n_pts-1], tar_curve_y[n_pts-1]),
                        xytext=(tar_curve_x[n_pts-3], tar_curve_y[n_pts-3]),
                        arrowprops=dict(arrowstyle='->', color='#555555',
                                        lw=3, mutation_scale=20), zorder=4)

        # Z1_tar
        ax.plot(*Z1_tar, 'o', color='#444444', markersize=10,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Z1_tar[0] + 0.3, Z1_tar[1] + 0.5, r'$Z_1^{tar}$',
                fontsize=24, fontweight='bold')

        # Zt_tar
        if prog > 0.4:
            a2 = min(1.0, (prog - 0.4) / 0.2)
            ax.plot(*Zt_tar, 'o', color='#444444', markersize=10,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=a2)
            ax.text(Zt_tar[0] + 0.3, Zt_tar[1] + 0.3, r'$Z_t^{tar}$',
                    fontsize=24, fontweight='bold', alpha=a2)

        # Z0_tar
        if prog >= 1.0:
            ax.plot(*Z0_tar, 'o', color='#444444', markersize=10,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)
            ax.text(Z0_tar[0] + 0.3, Z0_tar[1] + 0.5, r'$Z_0^{tar}$',
                    fontsize=24, fontweight='bold')

    # Between steps 2 and 3 (frames 25-64), keep showing source labels at completion
    elif frame >= 25:
        pass  # already handled above in step 2 block

    plt.tight_layout()

anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
anim.save('ode_inv/ode_inv.gif', writer=PillowWriter(fps=7), dpi=150)
plt.close()
print('Saved ode_inv/ode_inv.gif')
