import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---- 1) Define a near-linear function on [0, 1] (flow models) ----
def f(x):
    return 0.8 * x + 0.1 * np.sin(2 * np.pi * x) + 0.2

# ---- 2) Settings ----
N = 4
mode = "trapezoid"  # "left", "right", "mid", "trapezoid"

x_dense = np.linspace(0, 1, 2000)
y_dense = f(x_dense)

x = np.linspace(0, 1, N + 1)
y = f(x)

# Precompute cumulative area for each step
areas = []
cumulative = 0.0
for i in range(N):
    a, b = x[i], x[i+1]
    dx = b - a
    if mode == "trapezoid":
        cumulative += 0.5 * (y[i] + y[i+1]) * dx
    elif mode == "left":
        cumulative += f(a) * dx
    elif mode == "right":
        cumulative += f(b) * dx
    else:  # mid
        cumulative += f(0.5*(a+b)) * dx
    areas.append(cumulative)

# ---- 3) Animation ----
frames_per_step = 8
hold_final = 12
total_frames = (N + 1) * frames_per_step + hold_final

fig, ax = plt.subplots(figsize=(10, 5))

colors = plt.cm.Set2(np.linspace(0, 1, N))

def animate(frame):
    ax.clear()

    # How many trapezoids to show
    step = frame // frames_per_step - 1  # -1 so first chunk is curve only
    step = max(-1, min(step, N - 1))

    # Always draw the true function curve
    ax.plot(x_dense, y_dense, linewidth=2, color='tab:blue', label="Target function f(x)")

    # Draw completed trapezoids
    for i in range(step + 1):
        a, b = x[i], x[i+1]
        ya, yb = y[i], y[i+1]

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
        ax.plot(x[:step+2], y[:step+2], linestyle="--", linewidth=2,
                color='tab:orange', label="Piecewise linear (trapezoid)")

    # Vertical partition lines for revealed segments
    if step >= 0:
        for i in range(step + 2):
            ax.axvline(x[i], linewidth=0.8, alpha=0.25)

    # Cosmetics
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Piecewise Approximation — Near-Linear (Flow Models) (mode: {mode}, N={N})")
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0])

    if step >= 0:
        area_text = f"Approx. ∫₀¹ f(x) dx ≈ {areas[step]:.4f}"
    else:
        area_text = "Approx. ∫₀¹ f(x) dx ≈ ..."
    ax.text(0.02, 0.98, area_text, transform=ax.transAxes, va="top", fontsize=11)

    ax.legend(loc="upper right")
    plt.tight_layout()

anim = FuncAnimation(fig, animate, frames=total_frames, interval=150)
anim.save('piecewise_integral_approximation_linear.gif', writer=PillowWriter(fps=5), dpi=150)
plt.close()
print('Saved piecewise_integral_approximation_linear.gif')
