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

        # Phase 3: Arrow X0->X1 + labels (frames 30-49)
        if frame >= 30:
            alpha_arrow = min(1.0, (frame - 29) / 10)
            ax.annotate('', xy=(5.8, 3.5), xytext=(-3.5, 3),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2",
                        lw=2, color='black', alpha=alpha_arrow))
            ax.plot(-3.5, 3, 'o', color='black', markersize=8, zorder=5, alpha=alpha_arrow)
            ax.plot(5.8, 3.5, 'o', color='black', markersize=8, zorder=5, alpha=alpha_arrow)
            ax.plot(1.5, 2.4, 'o', color='black', markersize=8, zorder=5, alpha=alpha_arrow)
            ax.text(1.5, 3.0, '$X_t$', fontsize=20, alpha=alpha_arrow)
            ax.text(-4.4, 2.8, '$X_0$', fontsize=20, alpha=alpha_arrow)
            ax.text(6.2, 3.0, '$X_1$', fontsize=20, alpha=alpha_arrow)

    anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
    anim.save('rectified_flow_conceptual.gif', writer=PillowWriter(fps=7), dpi=150)
    plt.close()

if __name__ == "__main__":
    plot_flow_matching_gif()
