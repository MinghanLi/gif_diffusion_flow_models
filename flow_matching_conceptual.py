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

    # 4. Pre-generate flow line data (fixed seed for reproducibility)
    np.random.seed(42)
    flow_lines = []
    for i in range(15):
        start = np.random.multivariate_normal([-3, 3], [[0.5, 0], [0, 0.5]])
        if i < 8:
            end = np.random.multivariate_normal([6, 6], [[0.4, 0.5], [0.5, 1.0]])
        else:
            end = np.random.multivariate_normal([7, 1], [[1.0, -0.3], [-0.3, 0.4]])
        t = np.linspace(0, 1, 100)
        path_x = (1 - t) * start[0] + t * end[0]
        path_y = (1 - t) * start[1] + t * end[1]
        flow_lines.append((start, end, path_x, path_y))

    # 5. Create the figure
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(-6, 11)
    ax.set_ylim(-2, 10)
    ax.set_aspect('equal')
    ax.axis('off')

    # Animation phases:
    # Phase 1 (frames 0-14):  Source p fades in + label p
    # Phase 2 (frames 15-29): Target q fades in + label q
    # Phase 3 (frames 30-59): Flow lines draw progressively
    # Phase 4 (frames 60-79): Arrow from X0 to X1 + labels
    # Phase 5 (frames 80-99): Hold final frame
    total_frames = 100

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

        # Phase 3: Flow lines (frames 30-59)
        if frame >= 30:
            progress = min(1.0, (frame - 29) / 30)
            n_lines = int(progress * len(flow_lines))
            line_progress = (progress * len(flow_lines)) - int(progress * len(flow_lines))
            for i in range(min(n_lines, len(flow_lines))):
                start, end, path_x, path_y = flow_lines[i]
                ax.plot(path_x, path_y, color='gray', alpha=0.4, linewidth=1, zorder=1)
                ax.plot(start[0], start[1], 'o', color='#3776ab', markersize=4, alpha=0.6, zorder=2)
                ax.plot(end[0], end[1], 'o', color='gray', markersize=4, alpha=0.6, zorder=2)
            # Partially draw the next line
            if n_lines < len(flow_lines) and line_progress > 0:
                start, end, path_x, path_y = flow_lines[n_lines]
                pts = int(line_progress * len(path_x))
                if pts > 1:
                    ax.plot(path_x[:pts], path_y[:pts], color='gray', alpha=0.4, linewidth=1, zorder=1)
                    ax.plot(start[0], start[1], 'o', color='#3776ab', markersize=4, alpha=0.6, zorder=2)

        # Phase 4: Arrow X0->X1 + labels (frames 60-79)
        if frame >= 60:
            alpha_arrow = min(1.0, (frame - 59) / 10)
            ax.annotate('', xy=(5.8, 3.5), xytext=(-3.5, 3),
                        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.2",
                        lw=2, color='black', alpha=alpha_arrow))
            ax.plot(-3.5, 3, 'o', color='black', markersize=8, zorder=5, alpha=alpha_arrow)
            ax.plot(5.8, 3.5, 'o', color='black', markersize=8, zorder=5, alpha=alpha_arrow)
            ax.text(2.5, 3.2, '$u_t^{\\theta}(x)$', fontsize=20, alpha=alpha_arrow)
            ax.text(-4.4, 2.8, '$X_0$', fontsize=20, alpha=alpha_arrow)
            ax.text(6.2, 3.0, '$X_1$', fontsize=20, alpha=alpha_arrow)

    anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
    anim.save('flow_matching_conceptual.gif', writer=PillowWriter(fps=7), dpi=150)
    plt.close()

if __name__ == "__main__":
    plot_flow_matching_gif()
