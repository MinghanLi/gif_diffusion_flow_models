import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from scipy.stats import multivariate_normal
from scipy.interpolate import CubicSpline
from PIL import Image
import io


def draw_base(ax, fig):
    """Draw distributions, points, legend. Returns ST, ZT, ZT_tar."""
    ax.set_xlim(-2, 18)
    ax.set_ylim(-2, 14)
    ax.set_aspect('equal')
    ax.axis('off')

    x, y = np.mgrid[-2:17:.05, -2:14:.05]
    pos = np.dstack((x, y))

    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Gaussian Noise distribution (top, blue)
    noise_dist = multivariate_normal([7, 11], [[8, 0], [0, 2.5]])
    Z_noise = noise_dist.pdf(pos)
    ax.contourf(x, y, Z_noise,
                levels=np.linspace(Z_noise.max()*0.05, Z_noise.max(), 10),
                cmap='Blues', alpha=0.7, extend='neither')

    # Source image distribution (bottom-left, orange)
    img_dist = multivariate_normal([4, 1.5], [[4, 0], [0, 2.0]])
    Z_img = img_dist.pdf(pos)
    ax.contourf(x, y, Z_img,
                levels=np.linspace(Z_img.max()*0.05, Z_img.max(), 10),
                cmap='Oranges', alpha=0.7, extend='neither')

    # Target image distribution (bottom-right, red)
    tar_dist = multivariate_normal([12, 1.5], [[4, 0], [0, 2.0]])
    Z_tar = tar_dist.pdf(pos)
    ax.contourf(x, y, Z_tar,
                levels=np.linspace(Z_tar.max()*0.05, Z_tar.max(), 10),
                cmap='Reds', alpha=0.6, extend='neither')

    # Distribution labels
    ax.text(-1, 13.5, 'Gaussian Noise\nDistribution',
            fontsize=20, fontweight='bold', va='top', ha='center')
    ax.text(-0.5, 3.5, 'Source Image\nDistribution',
            fontsize=18, fontweight='bold', va='top', ha='center')
    ax.text(15.5, 3.5, 'Target Image\nDistribution',
            fontsize=18, fontweight='bold', va='top', ha='center', color='darkred')

    # S_T
    flow_knots_x = [1.5, 3.5, 5.5, 7.5, 10.0]
    flow_knots_y = [10.5, 12.0, 11.0, 10.0, 11.5]
    t_knots = np.linspace(0, 1, len(flow_knots_x))
    cs_x = CubicSpline(t_knots, flow_knots_x)
    cs_y = CubicSpline(t_knots, flow_knots_y)
    ST = np.array([cs_x(0.0), cs_y(0.0)])

    ax.plot(*ST, 'o', color='orange', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ST[0] - 0.5, ST[1] + 0.4, '$S_T$', fontsize=20, fontweight='bold')

    # Z_T (source image)
    ZT = np.array([3.0, 1.0])
    ax.plot(*ZT, 'o', color='yellowgreen', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ZT[0] - 0.5, ZT[1] - 0.7, '$Z_T$', fontsize=20, fontweight='bold')

    # Z_T^tar (target edited image)
    ZT_tar = np.array([12.0, 1.0])
    ax.plot(*ZT_tar, 'o', color='red', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(ZT_tar[0] - 0.3, ZT_tar[1] - 0.7, r'$Z_T^{tar}$',
            fontsize=20, fontweight='bold', color='darkred')

    # Legend
    legend_x, legend_y = 11.0, 8.0
    dot_items = [
        ('Random noise start', 'orange', 'o'),
        ('Source image', 'yellowgreen', 'o'),
        ('Target edited image', 'red', 'o'),
        ('Noisy latent', 'cyan', 'o'),
    ]
    box_h = 0.5 + len(dot_items) * 0.65
    box = mpatches.FancyBboxPatch((legend_x + 0.12, legend_y - box_h), 6.7, box_h,
                                   boxstyle="round,pad=0.2", facecolor='white',
                                   edgecolor='gray', linewidth=1)
    ax.add_patch(box)
    for i, (text, color, marker) in enumerate(dot_items):
        ly = legend_y - 0.5 - i * 0.65
        ax.plot(legend_x + 0.5, ly, 'o', color=color, markersize=10,
                markeredgecolor='black', markeredgewidth=0.5)
        ax.text(legend_x + 1.3, ly, text, fontsize=15, va='center')

    return ST, ZT, ZT_tar


def _make_curve(knots_x, knots_y, n=200):
    t = np.linspace(0, 1, len(knots_x))
    cx = CubicSpline(t, knots_x)
    cy = CubicSpline(t, knots_y)
    tf = np.linspace(0, 1, n)
    return cx(tf), cy(tf)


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
    ax.plot(*Zt, 'o', color='cyan', markersize=12,
            markeredgecolor='black', markeredgewidth=0.5, zorder=5)
    ax.text(Zt[0] + 0.4, Zt[1] + 0.2, '$Z_t$', fontsize=20, fontweight='bold')


def fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def plot_edit_diagram():
    frames, durations = [], []

    # Pre-compute
    fig_tmp, ax_tmp = plt.subplots(figsize=(10, 12))
    ST, ZT, ZT_tar = draw_base(ax_tmp, fig_tmp)
    plt.close(fig_tmp)

    # Forward: Z_T -> S_T
    fwd_x, fwd_y = _make_curve(
        [ZT[0], 2.5, 1.8, 1.5, ST[0]],
        [ZT[1], 3.5, 6.5, 8.5, ST[1]])
    Zt_idx = len(fwd_x) // 2
    Zt = np.array([fwd_x[Zt_idx], fwd_y[Zt_idx]])

    # Perfect reverse: S_T -> Z_T
    rev_x, rev_y = fwd_x[::-1].copy(), fwd_y[::-1].copy()

    # Editing trajectory: S_T -> Z_T^tar (guided by target prompt)
    edit_x, edit_y = _make_curve(
        [ST[0], 3.0, 6.0, 9.5, ZT_tar[0]],
        [ST[1], 8.0, 5.0, 2.5, ZT_tar[1]])

    n_steps = 20

    # --- Step 1: base (hold) ---
    fig, ax = plt.subplots(figsize=(10, 12))
    draw_base(ax, fig)
    plt.tight_layout()
    frames.append(fig_to_image(fig))
    durations.append(1500)
    plt.close(fig)

    # --- Step 2: forward flow Z_T -> S_T ---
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

    # --- Step 3: perfect reverse S_T -> Z_T ---
    for i in range(1, n_steps + 1):
        p = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        draw_curve_partial(ax, fwd_x, fwd_y, 1.0, 'gray')
        draw_zt(ax, Zt)
        draw_curve_partial(ax, rev_x, rev_y, p, 'green')
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)
    durations[-1] = 1500

    # --- Step 4: editing trajectory S_T -> Z_T^tar ---
    for i in range(1, n_steps + 1):
        p = i / n_steps
        fig, ax = plt.subplots(figsize=(10, 12))
        draw_base(ax, fig)
        draw_curve_partial(ax, fwd_x, fwd_y, 1.0, 'gray')
        draw_zt(ax, Zt)
        draw_curve_partial(ax, rev_x, rev_y, 1.0, 'green')
        draw_curve_partial(ax, edit_x, edit_y, p, 'red', lw=3)
        plt.tight_layout()
        frames.append(fig_to_image(fig))
        durations.append(100)
        plt.close(fig)
    durations[-1] = 1000

    # --- Step 5: final with label ---
    fig, ax = plt.subplots(figsize=(10, 12))
    draw_base(ax, fig)
    draw_curve_partial(ax, fwd_x, fwd_y, 1.0, 'gray')
    draw_zt(ax, Zt)
    draw_curve_partial(ax, rev_x, rev_y, 1.0, 'green')
    draw_curve_partial(ax, edit_x, edit_y, 1.0, 'red', lw=3)
    # Label on editing trajectory
    mid_idx = len(edit_x) // 2
    ax.text(edit_x[mid_idx] + 1.0, edit_y[mid_idx] + 0.3,
            'Target Prompt\nGuidance',
            fontsize=18, color='darkred', fontweight='bold', ha='left',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='red', alpha=0.9))
    plt.tight_layout()
    frames.append(fig_to_image(fig))
    durations.append(3000)
    plt.close(fig)

    # Save GIF
    frames[0].save(
        'DNAEdit/rec_edit.gif',
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    print(f'Saved rec_edit.gif ({len(frames)} frames)')


if __name__ == "__main__":
    plot_edit_diagram()
