import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline
from PIL import Image
import io

def draw_base(ax, fig):
    """Draw everything shared by all frames. Returns ST, ZT."""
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

    # S_T point
    flow_knots_x = [1.5, 3.5, 5.5, 7.5, 10.0]
    flow_knots_y = [10.5, 12.0, 11.0, 10.0, 11.5]
    t_knots = np.linspace(0, 1, len(flow_knots_x))
    cs_x = CubicSpline(t_knots, flow_knots_x)
    cs_y = CubicSpline(t_knots, flow_knots_y)
    ST = np.array([cs_x(0.0), cs_y(0.0)])

    ax.plot(ST[0], ST[1], 'o', color='orange', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ST[0] - 0.5, ST[1] + 0.4, '$S_T$', fontsize=20, fontweight='bold')

    # Z_T point in image distribution (source image)
    ZT = np.array([3.0, 1.0])
    ax.plot(ZT[0], ZT[1], 'o', color='yellowgreen', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ZT[0] - 0.5, ZT[1] - 0.7, '$Z_T$', fontsize=20, fontweight='bold')

    # Legend
    legend_x, legend_y = 10.5, 3.5
    dot_items = [
        ('Random noise start', 'orange', 'o'),
        ('Source image', 'yellowgreen', 'o'),
        ('Noisy latent', 'cyan', 'o'),
    ]
    box_h = 0.5 + len(dot_items) * 0.65
    box = mpatches.FancyBboxPatch((legend_x + 0.12, legend_y - box_h), 6.7, box_h,
                                   boxstyle="round,pad=0.2", facecolor='white',
                                   edgecolor='gray', linewidth=1)
    ax.add_patch(box)

    arrow_row_y = legend_y - 0.1
    for i, (text, color, marker) in enumerate(dot_items):
        ly = arrow_row_y - 0.7 - i * 0.65
        ax.plot(legend_x + 0.5, ly, 'o', color=color, markersize=10,
                markeredgecolor='black', markeredgewidth=0.5)
        ax.text(legend_x + 1.3, ly, text, fontsize=16, va='center')

    return ST, ZT


def get_flow_curve(ZT, ST):
    """Compute the Z_T -> S_T forward flow curve and Z_t midpoint."""
    zflow_knots_x = [ZT[0], 2.5, 1.8, 1.5, ST[0]]
    zflow_knots_y = [ZT[1], 3.5, 6.5, 8.5, ST[1]]
    zt_knots = np.linspace(0, 1, len(zflow_knots_x))
    zcs_x = CubicSpline(zt_knots, zflow_knots_x)
    zcs_y = CubicSpline(zt_knots, zflow_knots_y)

    zt_fine = np.linspace(0, 1, 200)
    cx = zcs_x(zt_fine)
    cy = zcs_y(zt_fine)

    Zt = np.array([zcs_x(0.5), zcs_y(0.5)])
    return cx, cy, Zt


def draw_curve_partial(ax, cx, cy, progress, color, lw=2.5):
    """Draw a curve up to progress (0..1) with arrowhead at tip."""
    n = len(cx)
    end = max(2, int(progress * n))
    ax.plot(cx[:end], cy[:end], color=color, linestyle='solid', linewidth=lw, zorder=2)
    tip = min(end, n - 1)
    tail = max(0, tip - 10)
    ax.annotate('', xy=(cx[tip], cy[tip]), xytext=(cx[tail], cy[tail]),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                mutation_scale=25), zorder=3)


def draw_zt(ax, Zt):
    ax.plot(Zt[0], Zt[1], 'o', color='cyan', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(Zt[0] + 0.4, Zt[1] + 0.2, '$Z_t$', fontsize=20, fontweight='bold')


def fig_to_image(fig):
    """Render a matplotlib figure to a PIL Image."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    return img


def plot_perfect_diagram():
    frames = []
    durations = []

    # Pre-compute curves once
    fig_tmp, ax_tmp = plt.subplots(figsize=(10, 12))
    ST, ZT = draw_base(ax_tmp, fig_tmp)
    plt.close(fig_tmp)

    fwd_x, fwd_y, Zt = get_flow_curve(ZT, ST)
    # Perfect reverse: just the forward curve reversed (S_T -> Z_T)
    rev_x, rev_y = fwd_x[::-1].copy(), fwd_y[::-1].copy()

    n_steps = 20

    # --- Step 1: base only (hold) ---
    fig, ax = plt.subplots(figsize=(10, 12))
    draw_base(ax, fig)
    plt.tight_layout()
    frames.append(fig_to_image(fig))
    durations.append(1500)
    plt.close(fig)

    # --- Step 2: forward flow Z_T -> S_T (image to noise) ---
    for i in range(1, n_steps + 1):
        p = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        draw_curve_partial(ax, fwd_x, fwd_y, p, 'gray')
        if p >= 0.5:
            draw_zt(ax, Zt)
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)
    durations[-1] = 1500

    # --- Step 3: perfect reverse flow S_T -> Z_T (noise back to image) ---
    for i in range(1, n_steps + 1):
        p = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        # Keep completed forward flow
        draw_curve_partial(ax, fwd_x, fwd_y, 1.0, 'gray')
        draw_zt(ax, Zt)
        # Animate reverse flow (green = perfect)
        draw_curve_partial(ax, rev_x, rev_y, p, 'green')
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)
    durations[-1] = 1000

    # --- Step 4: final frame with checkmark label ---
    fig, ax = plt.subplots(figsize=(10, 12))
    draw_base(ax, fig)
    draw_curve_partial(ax, fwd_x, fwd_y, 1.0, 'gray')
    draw_zt(ax, Zt)
    draw_curve_partial(ax, rev_x, rev_y, 1.0, 'green')
    ax.text(ZT[0] + 1.5, ZT[1] + 0.5, 'Perfect Reconstruction',
            fontsize=18, color='green', fontweight='bold', ha='left',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='green', alpha=0.9))
    plt.tight_layout()
    frames.append(fig_to_image(fig))
    durations.append(3000)
    plt.close(fig)

    # Save as GIF
    frames[0].save(
        'DNAEdit/rec_perfect.gif',
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    print(f'Saved rec_perfect.gif ({len(frames)} frames)')


if __name__ == "__main__":
    plot_perfect_diagram()
