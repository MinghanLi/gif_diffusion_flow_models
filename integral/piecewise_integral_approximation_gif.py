import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---- 1) Define function on [0, 1] ----
def f(x):
    return (0.4*np.sin(6*np.pi*x) + 0.25*np.cos(4*np.pi*x)
            + 0.15*np.sin(10*np.pi*x) + 0.3*x + 0.4)

mode = "trapezoid"  # "left", "right", "mid", "trapezoid"

x_dense = np.linspace(0, 1, 2000)
y_dense = f(x_dense)

# ---- 2) Precompute data for both N=4 and N=8 ----
Ns = [4, 32]
partitions = {}
for N in Ns:
    xp = np.linspace(0, 1, N + 1)
    yp = f(xp)
    areas = []
    cumulative = 0.0
    for i in range(N):
        a, b = xp[i], xp[i+1]
        dx = b - a
        if mode == "trapezoid":
            cumulative += 0.5 * (yp[i] + yp[i+1]) * dx
        elif mode == "left":
            cumulative += f(a) * dx
        elif mode == "right":
            cumulative += f(b) * dx
        else:
            cumulative += f(0.5*(a+b)) * dx
        areas.append(cumulative)
    partitions[N] = {'x': xp, 'y': yp, 'areas': areas,
                     'colors': plt.cm.Set2(np.linspace(0, 1, N))}

# ---- 3) Animation ----
frames_per_step_1 = 8   # frames per step for N=4
frames_per_step_2 = 3   # frames per step for N=32 (faster)
hold_final = 12
transition_frames = 10

# Phase 1: N=4 (curve intro + 4 trapezoids + hold)
phase1_frames = (Ns[0] + 1) * frames_per_step_1 + hold_final
# Phase 2: transition
# Phase 3: N=32 (curve intro + 32 trapezoids + hold)
phase3_frames = (Ns[1] + 1) * frames_per_step_2 + hold_final

total_frames = phase1_frames + transition_frames + phase3_frames

fig, ax = plt.subplots(figsize=(10, 5))

def draw_frame(ax, N, step):
    """Draw one frame for a given N and step (-1 = curve only)."""
    data = partitions[N]
    xp, yp, areas, colors = data['x'], data['y'], data['areas'], data['colors']

    # Always draw the true function curve
    ax.plot(x_dense, y_dense, linewidth=2, color='tab:blue', label="Target function f(x)")

    # Draw completed trapezoids
    for i in range(step + 1):
        a, b = xp[i], xp[i+1]
        ya, yb = yp[i], yp[i+1]

        if mode == "trapezoid":
            ax.fill_between([a, b], [0, 0], [ya, yb], alpha=0.3, color=colors[i])
        elif mode in ["left", "right", "mid"]:
            if mode == "left":
                yi = f(a)
            elif mode == "right":
                yi = f(b)
            else:
                yi = f(0.5*(a+b))
            ax.fill_between([a, b], [0, 0], [yi, yi], alpha=0.3, color=colors[i])
            ax.plot([a, b], [yi, yi], linewidth=1, color=colors[i])

    # Draw piecewise linear approximation up to current step
    if mode == "trapezoid" and step >= 0:
        ax.plot(xp[:step+2], yp[:step+2], linestyle="--", linewidth=2,
                color='tab:orange', label="Piecewise linear (trapezoid)")

    # Vertical partition lines for revealed segments
    if step >= 0:
        for i in range(step + 2):
            ax.axvline(xp[i], linewidth=0.8, alpha=0.25)

    # Cosmetics
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.2, 1.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Piecewise Approximation as an Integral Process (mode: {mode}, N={N})")
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0])

    if step >= 0:
        area_text = f"Approx. ∫₀¹ f(x) dx ≈ {areas[step]:.4f}"
    else:
        area_text = "Approx. ∫₀¹ f(x) dx ≈ ..."
    ax.text(0.02, 0.98, area_text, transform=ax.transAxes, va="top", fontsize=11)

    ax.legend(loc="upper right")

def animate(frame):
    ax.clear()

    if frame < phase1_frames:
        # Phase 1: N=4
        N = Ns[0]
        step = frame // frames_per_step_1 - 1
        step = max(-1, min(step, N - 1))
        draw_frame(ax, N, step)
    elif frame < phase1_frames + transition_frames:
        # Transition: show curve only with refinement message
        ax.plot(x_dense, y_dense, linewidth=2, color='tab:blue', label="Target function f(x)")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.2, 1.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Piecewise Approximation as an Integral Process (mode: {mode})")
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0])
        ax.text(0.5, 0.5, "Now refining: N = 4 → N = 32",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=16, fontweight='bold', color='tab:red',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', edgecolor='tab:red'))
        ax.legend(loc="upper right")
    else:
        # Phase 3: N=32
        N = Ns[1]
        local_frame = frame - phase1_frames - transition_frames
        step = local_frame // frames_per_step_2 - 1
        step = max(-1, min(step, N - 1))
        draw_frame(ax, N, step)

    plt.tight_layout()

anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
anim.save('piecewise_integral_approximation.gif', writer=PillowWriter(fps=5), dpi=150)
plt.close()
print('Saved piecewise_integral_approximation.gif')
