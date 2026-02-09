import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from matplotlib.animation import FuncAnimation, PillowWriter

def plot_flow_matching_gif():
    # 1. Setup the coordinate grid
    x, y = np.mgrid[-6:11:.05, -2:10:.05]
    pos = np.dstack((x, y))

    # 2. Define Source Distribution (p) - Standard Gaussian
    p_dist = multivariate_normal([-3, 3], [[1.5, 0], [0, 1.5]])
    Z_p = p_dist.pdf(pos)

    # 3. Define Target Distribution (q) - Mixture of Gaussians
    q_dist1 = multivariate_normal([6, 6], [[0.8, 0.5], [0.5, 2.0]])
    q_dist2 = multivariate_normal([7, 1], [[2.0, -0.3], [-0.3, 0.8]])
    Z_q = 0.5 * q_dist1.pdf(pos) + 0.5 * q_dist2.pdf(pos)

    # 4. Create the figure
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(-6, 11)
    ax.set_ylim(-2, 10)
    ax.set_aspect('equal')
    ax.axis('off')

    # Animation phases:
    # Phase 1 (frames 0-14):  Source p fades in + label p
    # Phase 2 (frames 15-29): Target q fades in + label q
    # Phase 3 (frames 30-49): Arrow from X0 to X1 + labels
    # Phase 4 (frames 50-69): Hold final frame
    total_frames = 70

    def animate(frame):
        ax.clear()
        ax.set_xlim(-6, 11)
        ax.set_ylim(-2, 10)
        ax.set_aspect('equal')
        ax.axis('off')

        # Phase 1: Source p (frames 0-14)
        if frame >= 0:
            alpha_p = min(1.0, (frame + 1) / 15)
            ax.contour(x, y, Z_p, levels=6, cmap='Blues', linewidths=1.5, alpha=alpha_p)
            ax.contourf(x, y, Z_p, levels=6, cmap='Blues', alpha=0.8 * alpha_p)
            ax.text(-4, 1, '$p$', fontsize=25, fontweight='bold', alpha=alpha_p)

        # Phase 2: Target q (frames 15-29)
        if frame >= 15:
            alpha_q = min(1.0, (frame - 14) / 15)
            ax.contourf(x, y, Z_q, levels=12, cmap='Oranges', alpha=0.8 * alpha_q)
            ax.text(8, 4, '$q$', fontsize=25, fontweight='bold', alpha=alpha_q)

        # Phase 3: Piecewise-linear winding trajectory X0->X1 (frames 30-49)
        if frame >= 30:
            alpha_arrow = min(1.0, (frame - 29) / 10)
            # Waypoints: short straight segments that form a winding path
            # Generate 25 waypoints along a winding path
            n_wp = 25
            t_wp = np.linspace(0, 1, n_wp)
            wp_x = -3.5 + t_wp * (5.8 - (-3.5)) + 1.5 * np.sin(3 * np.pi * t_wp)
            wp_y = 3.0 + t_wp * (3.5 - 3.0) + 0.5 * np.sin(4 * np.pi * t_wp) + 0.8 * np.sin(3 * np.pi * t_wp)
            # Fix start and end exactly
            wp_x[0], wp_y[0] = -3.5, 3.0
            wp_x[-1], wp_y[-1] = 5.8, 3.5
            waypoints = np.column_stack([wp_x, wp_y])
            # Draw progressively during frames 30-49
            progress = min(1.0, (frame - 29) / 20)
            n_segs = len(waypoints) - 1
            segs_to_draw = progress * n_segs
            full_segs = int(segs_to_draw)
            frac = segs_to_draw - full_segs
            # Draw full segments
            for s in range(min(full_segs, n_segs)):
                ax.plot([waypoints[s, 0], waypoints[s+1, 0]],
                        [waypoints[s, 1], waypoints[s+1, 1]],
                        color='black', linewidth=2, alpha=alpha_arrow, zorder=4)
                ax.plot(waypoints[s, 0], waypoints[s, 1], 'o', color='black',
                        markersize=5, alpha=alpha_arrow, zorder=5)
            # Draw partial next segment
            if full_segs < n_segs and frac > 0:
                mid_x = waypoints[full_segs, 0] + frac * (waypoints[full_segs+1, 0] - waypoints[full_segs, 0])
                mid_y = waypoints[full_segs, 1] + frac * (waypoints[full_segs+1, 1] - waypoints[full_segs, 1])
                ax.plot([waypoints[full_segs, 0], mid_x],
                        [waypoints[full_segs, 1], mid_y],
                        color='black', linewidth=2, alpha=alpha_arrow, zorder=4)
                ax.plot(waypoints[full_segs, 0], waypoints[full_segs, 1], 'o', color='black',
                        markersize=5, alpha=alpha_arrow, zorder=5)
            # Arrowhead at the last drawn point
            if progress >= 1.0:
                ax.annotate('', xy=(waypoints[-1, 0], waypoints[-1, 1]),
                            xytext=(waypoints[-2, 0], waypoints[-2, 1]),
                            arrowprops=dict(arrowstyle="->", lw=2, color='black',
                            alpha=alpha_arrow), zorder=4)
                ax.plot(waypoints[-1, 0], waypoints[-1, 1], 'o', color='black',
                        markersize=8, alpha=alpha_arrow, zorder=5)
            # X0 dot (always visible once phase starts)
            ax.plot(waypoints[0, 0], waypoints[0, 1], 'o', color='black',
                    markersize=8, zorder=5, alpha=alpha_arrow)
            ax.text(1.0, 3.8, '$x_t$', fontsize=20, alpha=alpha_arrow)
            ax.text(-4.4, 2.8, '$X_0$', fontsize=20, alpha=alpha_arrow)
            ax.text(6.2, 3.0, '$X_1$', fontsize=20, alpha=alpha_arrow)

    anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
    anim.save('diffusion_models_conceptual.gif', writer=PillowWriter(fps=7), dpi=150)
    plt.close()

if __name__ == "__main__":
    plot_flow_matching_gif()
