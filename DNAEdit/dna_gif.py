import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline
from matplotlib.animation import FuncAnimation, PillowWriter

def plot_dna_gif():
    # --- Precompute all data ---
    x, y = np.mgrid[-3:22:.05, -4:17:.05]
    pos = np.dstack((x, y))

    noise_dist = multivariate_normal([7, 11], [[6, 0], [0, 2.0]])
    Z_noise = noise_dist.pdf(pos)
    levels_noise = np.linspace(Z_noise.max() * 0.05, Z_noise.max(), 10)

    img_dist = multivariate_normal([6, 1.5], [[6, 0], [0, 2.0]])
    Z_img = img_dist.pdf(pos)
    levels_img = np.linspace(Z_img.max() * 0.05, Z_img.max(), 10)

    # S flow curve
    flow_knots_x = [1.5, 3.5, 5.5, 7.5, 10.0]
    flow_knots_y = [10.5, 12.0, 11.0, 10.0, 11.5]
    t_knots = np.linspace(0, 1, len(flow_knots_x))
    cs_x = CubicSpline(t_knots, flow_knots_x)
    cs_y = CubicSpline(t_knots, flow_knots_y)

    ST = np.array([cs_x(0.0), cs_y(0.0)])
    St1 = np.array([cs_x(0.35), cs_y(0.35)])
    St = np.array([cs_x(0.75), cs_y(0.75)])
    S0 = np.array([cs_x(1.0), cs_y(1.0)])

    # Z points
    Zt = np.array([6.4, 6.5])
    Zt1 = np.array([5.5, 3.5])
    ZT = np.array([5.95, 0.5])
    Zt_star = St1 + 0.55 * (Zt1 - St1)
    Zt1p = Zt_star + (Zt1 - Zt)

    # --- Animation setup ---
    # Step 1 (frames 0-14):   Distributions fade in
    # Step 2 (frames 15-29):  Z_T, Z_{t+1}, S_T, S_{t+1} appear
    # Step 3 (frames 30-44):  Gray line S_{t+1} -> Z_{t+1}
    # Step 4 (frames 45-64):  Z_t* interpolated on gray line, cyan arrow v_t^Linear
    # Step 5 (frames 65-79):  Green arrow v_t^Src
    # Step 6 (frames 80-99):  Magenta arrow Zt1p->Zt1, parallelogram, Z_t, magenta arrow Zt*->Zt
    # Step 7 (frames 100-124): (t+1)/T * Δv_t^DNA arrow S_{t+1}->S_t by similar triangles
    # Step 8 (frames 125-154): Dashed trajectory S_T -> S_0 with star at S_0
    # Hold  (frames 155-179): Final frame
    total_frames = 180

    # Precompute full S curve for step 8
    t_fine = np.linspace(0, 1, 200)
    curve_x = cs_x(t_fine)
    curve_y = cs_y(t_fine)

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor('white')

    def draw_legend(ax):
        legend_x, legend_y = 12.5, 2.5
        box = mpatches.FancyBboxPatch((legend_x + 0.12, legend_y - 3.8), 8.5, 4.5,
                                       boxstyle="round,pad=0.2", facecolor='white',
                                       edgecolor='gray', linewidth=1)
        ax.add_patch(box)
        arrow_row_y = legend_y - 0.1
        arrow_items = [
            (r'$v_t^{Src}$', 'green'),
            (r'$v_t^{Linear}$', 'cyan'),
            (r'$\Delta v_t^{DNA}$', 'magenta'),
        ]
        for j, (text, color) in enumerate(arrow_items):
            ax_x = legend_x + j * 2.7 if j <= 1 else legend_x + j * 3.0
            ax.annotate('', xy=(ax_x + 1.0, arrow_row_y), xytext=(ax_x, arrow_row_y),
                        arrowprops=dict(arrowstyle='->', color=color, lw=2))
            ax.text(ax_x + 1.2, arrow_row_y, text, fontsize=14, va='center')
        dot_items = [
            ('Ideal noise target', 'cyan', '*'),
            ('Moving noise points', 'magenta', 'o'),
            ('Random start', 'orange', 'o'),
            ('Noisy latent trajectory', 'cyan', 'o'),
            ('Reference image', 'yellowgreen', 'o'),
        ]
        for i, (text, color, marker) in enumerate(dot_items):
            ly = arrow_row_y - 0.7 - i * 0.65
            if marker == '*':
                ax.plot(legend_x + 0.5, ly, marker='*', markersize=18, color=color,
                        markeredgecolor='teal', markeredgewidth=1)
            else:
                ax.plot(legend_x + 0.5, ly, 'o', color=color, markersize=10,
                        markeredgecolor='black', markeredgewidth=0.5)
            ax.text(legend_x + 1.3, ly, text, fontsize=16, va='center')

    def animate(frame):
        ax.clear()
        ax.set_xlim(-3, 22)
        ax.set_ylim(-4, 17)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_facecolor('white')

        # Step 1: Distributions (frames 0-14)
        if frame >= 0:
            alpha = min(1.0, (frame + 1) / 15)
            ax.contourf(x, y, Z_noise, levels=levels_noise, cmap='Blues', alpha=0.7 * alpha, extend='neither')
            ax.contourf(x, y, Z_img, levels=levels_img, cmap='Oranges', alpha=0.7 * alpha, extend='neither')
            ax.text(-1, 13.5, 'Gaussian Noise\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center', alpha=alpha)
            ax.text(-1, 3.5, 'Image\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center', alpha=alpha)

        # Step 2: Z_T, Z_{t+1}, S_T, S_{t+1} (frames 15-29)
        if frame >= 15:
            alpha = min(1.0, (frame - 14) / 10)
            # S_T
            ax.plot(ST[0], ST[1], 'o', color='orange', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=alpha)
            ax.text(ST[0] - 0.5, ST[1] + 0.5, '$S_T$', fontsize=20, fontweight='bold', alpha=alpha)
            # S_{t+1}
            ax.plot(St1[0], St1[1], 'o', color='magenta', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=alpha)
            ax.text(St1[0] - 0.3, St1[1] + 0.4, '$S_{t+1}$', fontsize=20, fontweight='bold', alpha=alpha)
            # Z_T
            ax.plot(ZT[0], ZT[1], 'o', color='yellowgreen', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=alpha)
            ax.text(ZT[0] - 0.5, ZT[1] - 0.7, '$Z_T$', fontsize=20, fontweight='bold', alpha=alpha)
            # Z_{t+1}
            ax.plot(Zt1[0], Zt1[1], 'o', color='cyan', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=alpha)
            ax.text(Zt1[0] + 0.4, Zt1[1] - 0.3, '$Z_{t+1}$', fontsize=20, fontweight='bold', alpha=alpha)

        # Step 3: Gray line S_{t+1} -> Z_{t+1} (frames 30-44)
        if frame >= 30:
            prog = min(1.0, (frame - 29) / 15)
            end_pt = St1 + prog * (Zt1 - St1)
            ax.plot([St1[0], end_pt[0]], [St1[1], end_pt[1]], color='gray', linewidth=2, alpha=0.6, zorder=1)

        # Step 4: Z_t* appears on gray line, cyan arrow v_t^Linear (frames 45-64)
        if frame >= 45:
            alpha = min(1.0, (frame - 44) / 10)
            # Full gray line
            ax.plot([St1[0], Zt1[0]], [St1[1], Zt1[1]], color='gray', linewidth=2, alpha=0.6, zorder=1)
            # Z_t* dot
            ax.plot(Zt_star[0], Zt_star[1], 'o', color='cyan', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=alpha)
            ax.text(Zt_star[0] - 1.3, Zt_star[1] + 0.2, '$Z_t^*$', fontsize=20, fontweight='bold', alpha=alpha)
            # Cyan arrow: Z_t* -> Z_{t+1}
            if frame >= 50:
                a2 = min(1.0, (frame - 49) / 10)
                ax.annotate('', xy=(Zt1[0], Zt1[1]), xytext=(Zt_star[0], Zt_star[1]),
                            arrowprops=dict(arrowstyle='->', color='cyan', lw=3, mutation_scale=20, alpha=a2))
                mid_cyan = (Zt_star + Zt1) / 2
                ax.text(mid_cyan[0] - 0.5, mid_cyan[1] - 0.2, r'$v_t^{Linear}$',
                        fontsize=18, color='cyan', fontweight='bold', alpha=a2)

        # Step 5: Green arrow v_t^Src (frames 65-79)
        if frame >= 65:
            alpha = min(1.0, (frame - 64) / 10)
            ax.annotate('', xy=(Zt1p[0], Zt1p[1]), xytext=(Zt_star[0], Zt_star[1]),
                        arrowprops=dict(arrowstyle='->', color='green', lw=3, mutation_scale=20, alpha=alpha))
            mid_green = (Zt_star + Zt1p) / 2
            ax.text(mid_green[0] - 1.2, mid_green[1], r'$v_t^{Src}$',
                    fontsize=18, color='green', fontweight='bold', alpha=alpha)

        # Step 6: Magenta difference, parallelogram, Z_t (frames 80-99)
        if frame >= 80:
            alpha = min(1.0, (frame - 79) / 10)
            # Magenta arrow Zt1p -> Zt1 (difference)
            ax.annotate('', xy=(Zt1[0], Zt1[1]), xytext=(Zt1p[0], Zt1p[1]),
                        arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20, alpha=alpha))
            # Gray parallelogram
            triangle = plt.Polygon([Zt_star, Zt, Zt1], alpha=0.2 * alpha, color='gray', zorder=1)
            ax.add_patch(triangle)
            # Magenta arrow Z_t* -> Z_t
            if frame >= 88:
                a2 = min(1.0, (frame - 87) / 8)
                ax.annotate('', xy=(Zt[0], Zt[1]), xytext=(Zt_star[0], Zt_star[1]),
                            arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20, alpha=a2))
                # Z_t point
                ax.plot(Zt[0], Zt[1], 'o', color='magenta', markersize=12,
                        markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=a2)
                ax.text(Zt[0] + 0.4, Zt[1] + 0.2, '$Z_t$', fontsize=20, fontweight='bold', alpha=a2)
                # Residual offset label
                ax.text(6.2, 6.2, 'Residual Offset\n' + r'$\Delta x_t^{DNA}$',
                        fontsize=16, color='red', fontweight='bold', ha='center', rotation=-30, alpha=a2)

        # Step 7: Similar triangles -> S_t (frames 100-124)
        if frame >= 100:
            alpha = min(1.0, (frame - 99) / 10)
            # Gray line S_t -> Z_{t+1} (similar triangle correspondence)
            ax.annotate('', xy=(Zt1[0], Zt1[1]), xytext=(St[0], St[1]),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=2.5, alpha=0.6 * alpha, mutation_scale=20), zorder=1)
            # Magenta arrow S_{t+1} -> S_t
            if frame >= 108:
                a2 = min(1.0, (frame - 107) / 10)
                ax.annotate('', xy=(St[0], St[1]), xytext=(St1[0], St1[1]),
                            arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20, alpha=a2))
                mid_st = (St1 + St) / 2
                ax.text(mid_st[0] - 0.35, mid_st[1] - 0.35,
                        r'$\frac{t+1}{T}\Delta v_t^{DNA}$',
                        fontsize=20, color='magenta', rotation=-30, fontweight='bold', alpha=a2)
                # S_t point
                ax.plot(St[0], St[1], 'o', color='magenta', markersize=12,
                        markeredgecolor='black', markeredgewidth=0.5, zorder=5, alpha=a2)
                ax.text(St[0] + 0.3, St[1] - 0.4, '$S_t$', fontsize=20, fontweight='bold', alpha=a2)

        # Step 8: Dashed trajectory S_T -> S_0 with star (frames 125-154)
        if frame >= 125:
            prog = min(1.0, (frame - 124) / 20)
            n_pts = max(2, int(prog * len(curve_x)))
            ax.plot(curve_x[:n_pts], curve_y[:n_pts], color='purple', linestyle='dashed',
                    linewidth=2, zorder=2)
            # S_0 star marker at the end when fully drawn
            if prog >= 1.0:
                alpha = min(1.0, (frame - 144) / 10)
                ax.annotate('', xy=(curve_x[-1], curve_y[-1]),
                            xytext=(curve_x[-5], curve_y[-5]),
                            arrowprops=dict(arrowstyle='->', color='purple', lw=2), zorder=3)
                ax.plot(S0[0], S0[1], marker='*', markersize=24, color='cyan',
                        markeredgecolor='teal', markeredgewidth=1.5, zorder=5, alpha=alpha)
                ax.text(S0[0] + 0.35, S0[1] + 0.3, '$S_0$', fontsize=20, fontweight='bold', alpha=alpha)

        # Legend (always visible after step 1)
        if frame >= 15:
            draw_legend(ax)

    anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
    anim.save('DNAEdit/dna_animated.gif', writer=PillowWriter(fps=7), dpi=150)
    plt.close()

if __name__ == "__main__":
    plot_dna_gif()
