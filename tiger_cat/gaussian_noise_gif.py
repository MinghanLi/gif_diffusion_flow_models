import numpy as np
from PIL import Image, ImageDraw, ImageFont


def create_gaussian_noise_gif(name):
    img = np.array(Image.open(f'{name}.png').convert('RGB')) / 255.0

    # Generate fixed black & white Gaussian noise (same as original)
    bw_noise = np.random.normal(0.5, 0.25, img.shape[:2])
    bw_noise = np.clip(bw_noise, 0, 1)
    bw_noise = np.stack([bw_noise] * 3, axis=-1)

    ts = [0, 0.29, 0.43, 0.57, 0.71, 0.86, 1]
    n = len(ts)

    # Precompute all blended PIL images
    blended_imgs = []
    for t in ts:
        blended = (1 - t) * img + t * bw_noise
        blended = np.clip(blended, 0, 1)
        blended_imgs.append(Image.fromarray((blended * 255).astype(np.uint8)))

    # Layout constants
    cell_w, cell_h = blended_imgs[0].size
    pad = 10
    label_h = 30
    title_h = 40
    canvas_w = n * cell_w + (n + 1) * pad
    canvas_h = title_h + label_h + cell_h + pad * 2

    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        font_label = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except OSError:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()

    def make_frame(visible_indices, ts_values, title):
        """Create a single frame with the given visible images."""
        frame = Image.new('RGB', (canvas_w, canvas_h), 'white')
        draw = ImageDraw.Draw(frame)

        # Title
        bbox = draw.textbbox((0, 0), title, font=font_title)
        tw = bbox[2] - bbox[0]
        draw.text(((canvas_w - tw) // 2, 8), title, fill='black', font=font_title)

        # Draw each visible image with its label
        for slot, (img_idx, t_val) in enumerate(zip(visible_indices, ts_values)):
            x = pad + slot * (cell_w + pad)
            y_img = title_h + label_h

            label = f't = {t_val:.2f}'
            lbbox = draw.textbbox((0, 0), label, font=font_label)
            lw = lbbox[2] - lbbox[0]
            draw.text((x + (cell_w - lw) // 2, title_h + 5), label, fill='black', font=font_label)

            frame.paste(blended_imgs[img_idx], (x, y_img))

        return frame

    def save_gif(frames, durations, filename):
        frames[0].save(
            filename,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
        )
        print(f'Saved {filename}')

    hold_duration = 1200  # ms hold at end

    # --- Forward GIF: adding noise, t = 0 -> 1 ---
    forward_frames = []
    for step in range(n):
        vis_idx = list(range(step + 1))
        vis_ts = ts[:step + 1]
        forward_frames.append(make_frame(vis_idx, vis_ts, 'Forward (Adding Noise)'))

    fwd_durations = [500] * n
    fwd_durations[-1] = hold_duration
    save_gif(forward_frames, fwd_durations, f'{name}_gaussian_noise.gif')

    # --- Reverse GIF: denoising, t = 1 -> 0 ---
    reverse_frames = []
    rev_indices = list(reversed(range(n)))
    rev_ts = list(reversed(ts))
    for step in range(n):
        vis_idx = rev_indices[:step + 1]
        vis_ts = rev_ts[:step + 1]
        reverse_frames.append(make_frame(vis_idx, vis_ts, 'Reverse (Denoising)'))

    rev_durations = [500] * n
    rev_durations[-1] = hold_duration
    save_gif(reverse_frames, rev_durations, f'{name}_gaussian_noise_rev.gif')


if __name__ == "__main__":
    create_gaussian_noise_gif('tiger')
    create_gaussian_noise_gif('cat')
