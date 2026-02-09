import numpy as np
import matplotlib.pyplot as plt

# ---- 1) Define a "complex" function on [0, 1] ----
def f(x):
    return (0.4*np.sin(6*np.pi*x) + 0.25*np.cos(4*np.pi*x)
            + 0.15*np.sin(10*np.pi*x) + 0.3*x + 0.4)

# ---- 2) Visualization settings ----
N = 4  # number of sub-intervals for piecewise approximation / integral
mode = "trapezoid"  # "left", "right", "mid", "trapezoid"

# Dense curve for the true function
x_dense = np.linspace(0, 1, 2000)
y_dense = f(x_dense)

# Partition points in [0,1]
x = np.linspace(0, 1, N + 1)

# ---- 3) Build piecewise approximation and "integral" area ----
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x_dense, y_dense, linewidth=2, label="Target function f(x)")

approx_area = 0.0

if mode in ["left", "right", "mid"]:
    for i in range(N):
        a, b = x[i], x[i+1]
        dx = b - a

        if mode == "left":
            xi = a
        elif mode == "right":
            xi = b
        else:  # "mid"
            xi = 0.5*(a+b)

        yi = f(xi)
        approx_area += yi * dx

        # Draw rectangle area (Riemann sum)
        ax.fill_between([a, b], [0, 0], [yi, yi], alpha=0.25, step="post")
        # Draw the top edge of the rectangle
        ax.plot([a, b], [yi, yi], linewidth=1)

    # Also draw vertical partition lines
    for xi in x:
        ax.axvline(xi, linewidth=0.8, alpha=0.25)

elif mode == "trapezoid":
    # Trapezoidal rule = piecewise linear approximation
    y = f(x)
    for i in range(N):
        a, b = x[i], x[i+1]
        dx = b - a
        ya, yb = y[i], y[i+1]
        approx_area += 0.5*(ya + yb)*dx

        # Fill trapezoid area under the piecewise-linear segment
        ax.fill_between([a, b], [0, 0], [ya, yb], alpha=0.25)

    # Plot the piecewise-linear approximation explicitly
    ax.plot(x, y, linestyle="--", linewidth=2, label="Piecewise linear (trapezoid)")

    for xi in x:
        ax.axvline(xi, linewidth=0.8, alpha=0.25)

# ---- 4) Cosmetics ----
ax.set_xlim(0, 1)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Piecewise Approximation as an Integral Process (mode: {mode}, N={N})")
ax.text(0.02, 0.98, f"Approx. ∫₀¹ f(x) dx ≈ {approx_area:.4f}",
        transform=ax.transAxes, va="top")

ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0])
ax.legend()
plt.tight_layout()
plt.show()
plt.savefig('piecewise_integral_approximation.png')