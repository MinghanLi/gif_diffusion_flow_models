import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def add_gaussian_noise_levels(name):
    img = np.array(Image.open(f'{name}.png').convert('RGB')) / 255.0

    # Generate fixed black & white Gaussian noise
    bw_noise = np.random.normal(0.5, 0.25, img.shape[:2])
    bw_noise = np.clip(bw_noise, 0, 1)
    bw_noise = np.stack([bw_noise] * 3, axis=-1)

    ts = [0, 0.29, 0.43, 0.57, 0.71, 0.86, 1]

    # Save individual images
    for i, t in enumerate(ts):
        blended = (1 - t) * img + t * bw_noise
        blended = np.clip(blended, 0, 1)
        Image.fromarray((blended * 255).astype(np.uint8)).save(f'{name}_t{i}_{t:.2f}.png')

    # Merged image (t: 0 -> 1)
    fig, axes = plt.subplots(1, len(ts), figsize=(3 * len(ts), 3))
    for i, t in enumerate(ts):
        individual = Image.open(f'{name}_t{i}_{t:.2f}.png')
        axes[i].imshow(individual)
        axes[i].set_title(f'$t = {t:.2f}$', fontsize=12)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(f'{name}_gaussian_noise.png', dpi=200, bbox_inches='tight')

    # Merged image with reversed order (t: 1 -> 0)
    ts_rev = list(reversed(ts))
    fig2, axes2 = plt.subplots(1, len(ts_rev), figsize=(3 * len(ts_rev), 3))
    for i, t in enumerate(ts_rev):
        idx = ts.index(t)
        individual = Image.open(f'{name}_t{idx}_{t:.2f}.png')
        axes2[i].imshow(individual)
        axes2[i].set_title(f'$t = {t:.2f}$', fontsize=12)
        axes2[i].axis('off')

    plt.tight_layout()
    plt.savefig(f'{name}_gaussian_noise_rev.png', dpi=200, bbox_inches='tight')

if __name__ == "__main__":
    add_gaussian_noise_levels('tiger')
    add_gaussian_noise_levels('cat')
