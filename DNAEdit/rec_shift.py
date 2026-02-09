import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline
from PIL import Image
import io

def draw_base(ax, fig):
    """Draw everything shared by both frames. Returns computed objects needed by frame 2."""
    ax.set_xlim(-2, 18)
    ax.set_ylim(-2, 14)
    ax.set_aspect('equal')
    ax.axis('off')

    # --- Background distributions ---
    x, y = np.mgrid[-2:17:.05, -2:14:.05]
    pos = np.dstack((x, y))

    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Gaussian Noise distribution (top)
    noise_dist = multivariate_normal([7, 11], [[8, 0], [0, 2.5]])
    Z_noise = noise_dist.pdf(pos)
    levels_noise = np.linspace(Z_noise.max() * 0.05, Z_noise.max(), 10)
    ax.contourf(x, y, Z_noise, levels=levels_noise, cmap='Blues', alpha=0.7, extend='neither')

    # Image distribution (bottom)
    img_dist = multivariate_normal([6, 1.5], [[8, 0], [0, 2.5]])
    Z_img = img_dist.pdf(pos)
    levels_img = np.linspace(Z_img.max() * 0.05, Z_img.max(), 10)
    ax.contourf(x, y, Z_img, levels=levels_img, cmap='Oranges', alpha=0.7, extend='neither')

    # Distribution labels
    ax.text(-1, 13.5, 'Gaussian Noise\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center')
    ax.text(-1, 3.5, 'Image\nDistribution', fontsize=20, fontweight='bold', va='top', ha='center')

    # --- S flow curve (S_T -> S_0) ---
    flow_knots_x = [1.5, 3.5, 5.5, 7.5, 10.0]
    flow_knots_y = [10.5, 12.0, 11.0, 10.0, 11.5]
    t_knots = np.linspace(0, 1, len(flow_knots_x))
    cs_x = CubicSpline(t_knots, flow_knots_x)
    cs_y = CubicSpline(t_knots, flow_knots_y)

    t_fine = np.linspace(0, 1, 200)
    curve_x = cs_x(t_fine)
    curve_y = cs_y(t_fine)

    ST = np.array([cs_x(0.0), cs_y(0.0)])
    S0 = np.array([cs_x(1.0), cs_y(1.0)])

    # Dashed curved path S_T -> S_0
    # ax.plot(curve_x, curve_y, color='purple', linestyle='dashed', linewidth=0.5, zorder=2)
    # ax.annotate('', xy=(curve_x[-1], curve_y[-1]),
    #             xytext=(curve_x[-5], curve_y[-5]),
    #             arrowprops=dict(arrowstyle='->', color='purple', lw=2), zorder=3)

    # S points
    for pt, label, offset in [(S0, '$S_0$', (0.35, 0.3)),
                               (ST, '$S_T$', (-0.5, 0.3))]:
        if label == '$S_0$':
            ax.plot(pt[0], pt[1], marker='*', markersize=24, color='cyan',
                    markeredgecolor='teal', markeredgewidth=1.5, zorder=5)
        elif label == '$S_T$':
            ax.plot(pt[0], pt[1], 'o', color='orange', markersize=12,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(pt[0] + offset[0], pt[1] + offset[1], label, fontsize=20, fontweight='bold')

    # Z_T point in image distribution (source image)
    ZT = np.array([3.0, 1.0])
    ax.plot(ZT[0], ZT[1], 'o', color='yellowgreen', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ZT[0] - 0.5, ZT[1] - 0.7, '$Z_T$', fontsize=20, fontweight='bold')

    # Legend
    legend_x, legend_y = 10.5, 3.5
    dot_items = [
        ('Ideal noise target', 'cyan', '*'),
        ('Random noise start', 'orange', 'o'),
        ('Source image', 'yellowgreen', 'o'),
        ('Noisy latent', 'cyan', 'o'),
        ('Reconstructed image', 'coral', 'o'),
    ]
    box_h = 0.7 + len(dot_items) * 0.65
    box = mpatches.FancyBboxPatch((legend_x + 0.12, legend_y - box_h), 6.7, box_h,
                                   boxstyle="round,pad=0.2", facecolor='white',
                                   edgecolor='gray', linewidth=1)
    ax.add_patch(box)

    arrow_row_y = legend_y - 0.1
    for i, (text, color, marker) in enumerate(dot_items):
        ly = arrow_row_y - 0.7 - i * 0.65
        if marker == '*':
            ax.plot(legend_x + 0.5, ly, marker='*', markersize=18, color=color,
                    markeredgecolor='teal', markeredgewidth=1)
        else:
            ax.plot(legend_x + 0.5, ly, 'o', color=color, markersize=10,
                    markeredgecolor='black', markeredgewidth=0.5)
        ax.text(legend_x + 1.3, ly, text, fontsize=16, va='center')

    return ST, ZT


def get_z_flow_curve(ST, ZT):
    """Compute the Z_T -> S_T flow curve and Z_t location."""
    zflow_knots_x = [ZT[0], 2.5, 1.8, 1.5, ST[0]]
    zflow_knots_y = [ZT[1], 3.5, 6.5, 8.5, ST[1]]
    zt_knots = np.linspace(0, 1, len(zflow_knots_x))
    zcs_x = CubicSpline(zt_knots, zflow_knots_x)
    zcs_y = CubicSpline(zt_knots, zflow_knots_y)

    zt_fine = np.linspace(0, 1, 200)
    zcurve_x = zcs_x(zt_fine)
    zcurve_y = zcs_y(zt_fine)

    zt_param = 0.5
    Zt = np.array([zcs_x(zt_param), zcs_y(zt_param)])
    return zcurve_x, zcurve_y, Zt


def draw_flow_partial(ax, zcurve_x, zcurve_y, Zt, progress):
    """Draw the flow line up to `progress` (0..1). Show Z_t when line passes it."""
    n = len(zcurve_x)
    end = max(2, int(progress * n))
    ax.plot(zcurve_x[:end], zcurve_y[:end], color='gray', linestyle='solid', linewidth=2.5, zorder=2)
    # Arrowhead at the leading tip
    tip = min(end, n - 1)
    tail = max(0, tip - 10)
    ax.annotate('', xy=(zcurve_x[tip], zcurve_y[tip]),
                xytext=(zcurve_x[tail], zcurve_y[tail]),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2.5, mutation_scale=25), zorder=3)

    # Show Z_t once the line has reached the midpoint
    zt_index = n // 2
    if end >= zt_index:
        ax.plot(Zt[0], Zt[1], 'o', color='cyan', markersize=12,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(Zt[0] + 0.4, Zt[1] + 0.2, '$Z_t$', fontsize=20, fontweight='bold')


def get_rec_flow_curve(ST, ZT_rec):
    """Compute the S_T -> Z_T^rec reconstructed flow curve."""
    rflow_knots_x = [ST[0], 2.0, 3.5, 5.5, ZT_rec[0]]
    rflow_knots_y = [ST[1], 8.5, 5.5, 3.0, ZT_rec[1]]
    rt_knots = np.linspace(0, 1, len(rflow_knots_x))
    rcs_x = CubicSpline(rt_knots, rflow_knots_x)
    rcs_y = CubicSpline(rt_knots, rflow_knots_y)

    rt_fine = np.linspace(0, 1, 200)
    rcurve_x = rcs_x(rt_fine)
    rcurve_y = rcs_y(rt_fine)
    return rcurve_x, rcurve_y


def draw_rec_flow_partial(ax, rcurve_x, rcurve_y, ZT_rec, progress):
    """Draw the reconstructed flow line up to `progress` (0..1). Show Z_T^rec at end."""
    n = len(rcurve_x)
    end = max(2, int(progress * n))
    ax.plot(rcurve_x[:end], rcurve_y[:end], color='coral', linestyle='solid', linewidth=2.5, zorder=2)
    # Arrowhead at the leading tip
    tip = min(end, n - 1)
    tail = max(0, tip - 10)
    ax.annotate('', xy=(rcurve_x[tip], rcurve_y[tip]),
                xytext=(rcurve_x[tail], rcurve_y[tail]),
                arrowprops=dict(arrowstyle='->', color='coral', lw=2.5, mutation_scale=25), zorder=3)

    # Show Z_T^rec once the line reaches the end
    if progress >= 1.0:
        ax.plot(ZT_rec[0], ZT_rec[1], 'o', color='coral', markersize=12,
                markeredgecolor='black', markeredgewidth=0.5, zorder=5)
        ax.text(ZT_rec[0] + 0.4, ZT_rec[1] - 0.5, r'$Z_T^{rec}$', fontsize=20, fontweight='bold')


def get_ideal_reverse_curve(zcurve_x, zcurve_y):
    """Ideal reverse path: just the forward flow reversed (S_T -> Z_T)."""
    return zcurve_x[::-1].copy(), zcurve_y[::-1].copy()


def draw_rec_error(ax, ZT, ZT_rec, ideal_x, ideal_y, rcurve_x, rcurve_y):
    """Draw ideal vs actual paths, growing error arrows, and reconstruction error."""
    n = len(ideal_x)

    # Draw ideal reverse path (faint green dashed)
    ax.plot(ideal_x, ideal_y, color='green', linestyle='dashed', linewidth=2, alpha=0.5, zorder=2)
    ax.annotate('', xy=(ideal_x[-1], ideal_y[-1]),
                xytext=(ideal_x[-5], ideal_y[-5]),
                arrowprops=dict(arrowstyle='->', color='green', lw=2, alpha=0.5, mutation_scale=20), zorder=3)
    # Label the ideal path
    mid_idx = n // 3
    ax.text(ideal_x[mid_idx] - 1.5, ideal_y[mid_idx], 'Ideal\nreverse',
            fontsize=14, color='green', alpha=0.7, fontstyle='italic', ha='center')

    # Growing red error arrows at intermediate points
    n_r = len(rcurve_x)
    sample_params = [0.25, 0.45, 0.65, 0.85]
    for k, t in enumerate(sample_params):
        i_ideal = int(t * (n - 1))
        i_actual = int(t * (n_r - 1))
        ix, iy = ideal_x[i_ideal], ideal_y[i_ideal]
        ax_pt, ay_pt = rcurve_x[i_actual], rcurve_y[i_actual]
        # Red arrow from ideal to actual (growing error)
        ax.annotate('', xy=(ax_pt, ay_pt), xytext=(ix, iy),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2,
                                    mutation_scale=15, alpha=0.8), zorder=6)
        # Small epsilon labels that grow
        if k == 1:
            ax.text((ix + ax_pt) / 2 + 0.3, (iy + ay_pt) / 2,
                    r'$V(Z_t) \approx V(Z_{t+1})$' + '\n' + r'$+ \epsilon_t$',
                    fontsize=12, color='red', ha='left', va='center', fontstyle='italic')

    # Final large reconstruction error arrow
    mid = (ZT + ZT_rec) / 2
    ax.annotate('', xy=(ZT_rec[0], ZT_rec[1]), xytext=(ZT[0], ZT[1]),
                arrowprops=dict(arrowstyle='<->', color='red', lw=3, mutation_scale=20), zorder=6)
    ax.text(mid[0], mid[1] + 0.6, r'$\sum \epsilon_t$ = Large Reconstruction Error',
            fontsize=16, color='red', fontweight='bold', ha='center', zorder=6)


def fig_to_image(fig):
    """Render a matplotlib figure to a PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    img = Image.open(buf).convert('RGBA')
    return img


def plot_dna_diagram():
    frames = []
    durations = []

    # --- Frame 1: base only (hold for 1.5s) ---
    fig1, ax1 = plt.subplots(figsize=(10, 12))
    draw_base(ax1, fig1)
    plt.tight_layout()
    frames.append(fig_to_image(fig1))
    durations.append(1500)
    plt.close(fig1)

    # Pre-compute curves once
    fig_tmp, ax_tmp = plt.subplots(figsize=(10, 12))
    ST, ZT = draw_base(ax_tmp, fig_tmp)
    plt.close(fig_tmp)
    zcurve_x, zcurve_y, Zt = get_z_flow_curve(ST, ZT)
    ZT_rec = np.array([8.0, 1.5])
    rcurve_x, rcurve_y = get_rec_flow_curve(ST, ZT_rec)
    ideal_x, ideal_y = get_ideal_reverse_curve(zcurve_x, zcurve_y)

    n_steps = 20

    # --- Step 2: forward flow Z_T -> S_T ---
    for i in range(1, n_steps + 1):
        progress = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        draw_flow_partial(ax, zcurve_x, zcurve_y, Zt, progress)
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)

    # Hold after forward flow completes
    durations[-1] = 1500

    # --- Step 3: reconstructed flow S_T -> Z_T^rec ---
    for i in range(1, n_steps + 1):
        progress = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        # Keep the completed forward flow
        draw_flow_partial(ax, zcurve_x, zcurve_y, Zt, 1.0)
        # Animate the reconstructed flow
        draw_rec_flow_partial(ax, rcurve_x, rcurve_y, ZT_rec, progress)
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)

    # Hold after reconstructed flow completes
    durations[-1] = 1500

    # --- Step 4: show reconstruction error between Z_T and Z_T^rec ---
    fig, ax = plt.subplots(figsize=(10, 12))
    draw_base(ax, fig)
    draw_flow_partial(ax, zcurve_x, zcurve_y, Zt, 1.0)
    draw_rec_flow_partial(ax, rcurve_x, rcurve_y, ZT_rec, 1.0)
    draw_rec_error(ax, ZT, ZT_rec, ideal_x, ideal_y, rcurve_x, rcurve_y)
    plt.tight_layout()
    frames.append(fig_to_image(fig))
    durations.append(3000)
    plt.close(fig)

    # Save as GIF
    frames_rgb = [f.convert('RGB') for f in frames]
    frames_rgb[0].save(
        'DNAEdit/rec_shift.gif',
        save_all=True,
        append_images=frames_rgb[1:],
        duration=durations,
        loop=0,
    )

if __name__ == "__main__":
    plot_dna_diagram()
