import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from scipy.stats import multivariate_normal
from matplotlib.colors import LinearSegmentedColormap

def plot_dna_diagram():
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(-2, 18)
    ax.set_ylim(-2, 14)
    ax.set_aspect('equal')
    ax.axis('off')

    # --- Background distributions ---
    x, y = np.mgrid[-2:17:.05, -2:14:.05]
    pos = np.dstack((x, y))

    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Gaussian Noise distribution (top, pink)
    noise_dist = multivariate_normal([7, 11], [[8, 0], [0, 2.5]])
    Z_noise = noise_dist.pdf(pos)
    levels_noise = np.linspace(Z_noise.max() * 0.05, Z_noise.max(), 10)
    ax.contourf(x, y, Z_noise, levels=levels_noise, cmap='Blues', alpha=0.7, extend='neither')

    # Image distribution (bottom, blue/purple)
    img_dist = multivariate_normal([6, 1.5], [[8, 0], [0, 2.5]])
    Z_img = img_dist.pdf(pos)
    levels_img = np.linspace(Z_img.max() * 0.05, Z_img.max(), 10)
    ax.contourf(x, y, Z_img, levels=levels_img, cmap='Oranges', alpha=0.7, extend='neither')

    # Distribution labels
    ax.text(-1, 13.5, 'Gaussian Noise\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center')
    ax.text(-1, 3.5, 'Image\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center')

    # --- Key points ---
    # Define smooth flow curve from S_T to S_0 using cubic spline
    from scipy.interpolate import CubicSpline
    import matplotlib.path as mpath

    # Control points for the S flow curve (S_T -> S_0)
    flow_knots_x = [1.5, 3.5, 5.5, 7.5, 10.0]
    flow_knots_y = [10.5, 12.0, 11.0, 10.0, 11.5]
    t_knots = np.linspace(0, 1, len(flow_knots_x))
    cs_x = CubicSpline(t_knots, flow_knots_x)
    cs_y = CubicSpline(t_knots, flow_knots_y)

    # Sample the full curve
    t_fine = np.linspace(0, 1, 200)
    curve_x = cs_x(t_fine)
    curve_y = cs_y(t_fine)

    # Pick S_T, S_{t+1}, S_t, S_0 on the curve
    ST = np.array([cs_x(0.0), cs_y(0.0)])
    St1 = np.array([cs_x(0.35), cs_y(0.35)])
    St = np.array([cs_x(0.75), cs_y(0.75)])
    S0 = np.array([cs_x(1.0), cs_y(1.0)])

    # Z trajectory (image space, bottom)
    Zt = np.array([6.4, 6.5])
    Zt1 = np.array([5.5, 3.5])
    ZT = np.array([5.95, 0.5])
    # Zt_star lies on the line between S_{t+1} and Z_{t+1}
    Zt_star = St1 + 0.55 * (Zt1 - St1)

    # --- Dashed curved path S_T -> S_0 ---
    ax.plot(curve_x, curve_y, color='purple', linestyle='dashed', linewidth=2, zorder=2)
    # Arrowhead at S_0 end
    ax.annotate('', xy=(curve_x[-1], curve_y[-1]),
                xytext=(curve_x[-5], curve_y[-5]),
                arrowprops=dict(arrowstyle='->', color='purple', lw=2), zorder=3)

    # --- Delta v_t^DNA arrow (magenta, S_t+1 -> S_t) ---
    ax.annotate('', xy=(St[0], St[1]), xytext=(St1[0], St1[1]),
                arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20))
    mid_st = (St1 + St) / 2
    ax.text(mid_st[0]-0.35, mid_st[1] - 0.35, r'$\frac{t+1}{T}\Delta v_t^{DNA}$', 
            fontsize=20, color='magenta', rotation=-30, fontweight='bold')

    # --- S points (magenta dots) ---
    for pt, label, offset in [(S0, '$S_0$', (0.35, 0.3)),
                               (St, '$S_t$', (0.3, -0.4)),
                               (St1, '$S_{t+1}$', (-0.3, 0.4)),
                               (ST, '$S_T$', (-0.5, 0.3))]:
        if label == '$S_0$':
            # Star marker for ideal point
            ax.plot(pt[0], pt[1], marker='*', markersize=24, color='cyan',
                    markeredgecolor='teal', markeredgewidth=1.5, zorder=5)
        elif label == '$S_T$':
            ax.plot(pt[0], pt[1], 'o', color='orange', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        else:
            ax.plot(pt[0], pt[1], 'o', color='magenta', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(pt[0] + offset[0], pt[1] + offset[1], label, fontsize=20, fontweight='bold')

    # --- Z points (light blue dots) ---
    for pt, label, offset in [(Zt_star, '$Z_t^*$', (-1.0, 0.2)),
                               (Zt, '$Z_t$', (0.4, 0.2)),
                               (Zt1, '$Z_{t+1}$', (0.4, -0.3)),
                               (ZT, '$Z_T$', (-0.5, -0.7))]:
        if label == '$Z_T$':
            dot_color = 'yellowgreen'
        elif label == '$Z_t$':
            dot_color = 'magenta'
        else:
            dot_color = 'cyan'
        ax.plot(pt[0], pt[1], 'o', color=dot_color, markersize=12,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        
        ax.text(pt[0] + offset[0], pt[1] + offset[1], label, fontsize=20, fontweight='bold')

    # --- Arrows connecting S points to Z points (gray) ---
    for s_pt, z_pt in [(St, Zt1), (St1, ZT)]:
        ax.annotate('', xy=(z_pt[0], z_pt[1]), xytext=(s_pt[0], s_pt[1]),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=2.5,
                    alpha=0.6, mutation_scale=20), zorder=1)

    # --- Gray shaded parallelogram (Zt_star, Zt, Zt1) ---
    triangle = plt.Polygon([Zt_star, Zt, Zt1], alpha=0.2, color='gray', zorder=1)
    ax.add_patch(triangle)

    # --- Cyan arrow: Zt_star -> Zt1 with label ---
    ax.annotate('', xy=(Zt1[0], Zt1[1]), xytext=(Zt_star[0], Zt_star[1]),
                arrowprops=dict(arrowstyle='->', color='cyan', lw=3, mutation_scale=20))
    mid_cyan = (Zt_star + Zt1) / 2
    ax.text(mid_cyan[0] - 0.8, mid_cyan[1]-0.2, r'$v_t^{Linear}$', fontsize=18, color='cyan', fontweight='bold')

    # --- Green arrow: Zt_star -> Zt1p (parallel to Zt->Zt1) with label ---
    Zt1p = Zt_star + (Zt1 - Zt)
    ax.annotate('', xy=(Zt1p[0], Zt1p[1]), xytext=(Zt_star[0], Zt_star[1]),
                arrowprops=dict(arrowstyle='->', color='green', lw=3, mutation_scale=20))
    mid_green = (Zt_star + Zt1p) / 2
    ax.text(mid_green[0] - 1.2, mid_green[1], r'$v_t^{Src}$', fontsize=18, color='green', fontweight='bold')

    # --- Dashed line connecting end of green arrow (Zt1p) to end of cyan arrow (Zt1) ---
    ax.plot([Zt1p[0], Zt1[0]], [Zt1p[1], Zt1[1]], color='magenta', linewidth=3, alpha=0.6, zorder=1)
    ax.annotate('', xy=(Zt1[0], Zt1[1]), xytext=(Zt1p[0], Zt1p[1]),
                arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20))


    # --- Magenta arrow: Zt_star -> Zt (delta v_t^DNA) ---
    ax.annotate('', xy=(Zt[0], Zt[1]), xytext=(Zt_star[0], Zt_star[1]),
                arrowprops=dict(arrowstyle='->', color='magenta', lw=3, mutation_scale=20))

    # --- Residual Offset label (red curly brace area) ---
    ax.text(6.2, 6.2, 'Residual Offset\n' + r'$\Delta x_t^{DNA}$',
            fontsize=16, color='red', fontweight='bold', ha='center',
            rotation=-30)

    # --- Legend ---
    legend_x, legend_y = 10.5, 3.5
    box = mpatches.FancyBboxPatch((legend_x + 0.12, legend_y - 3.8), 6.7, 4.5,
                                   boxstyle="round,pad=0.2", facecolor='white',
                                   edgecolor='gray', linewidth=1)
    ax.add_patch(box)

    # Arrow legends in a single row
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

    # Dot legends below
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

    plt.tight_layout()
    plt.savefig('DNAEdit/dna_generated.png', dpi=300, bbox_inches='tight', pad_inches=0.1)

if __name__ == "__main__":
    plot_dna_diagram()
