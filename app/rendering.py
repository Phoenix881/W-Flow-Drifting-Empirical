"""In-memory scientific plots and model output encoding."""
import base64
import io
import math
import subprocess

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
import torch

from src.synthetic import ring

COLORS = {"wflow": "#116b78", "drifting": "#a74925", "target": "#62738c"}
NAMES = {"wflow": "W-Flow", "drifting": "Drifting", "target": "Target distribution"}


def media(content, kind):
    return f"data:{kind};base64," + base64.b64encode(content).decode("ascii")


def scatter(entry, generated, count, seed):
    c = entry.config
    target = ring(c["dimension"], c["minority_mass"])
    real, classes = target.sample(count, torch.Generator().manual_seed(seed ^ 0x52ED))
    panels = [("target", real), *generated]
    limit = max(5.5, math.ceil(max(float(x[:, :2].abs().max()) for _, x in panels) * 2) / 2)
    fig = Figure(figsize=(3.55 * len(panels), 3.65), dpi=115, layout="constrained", facecolor="#ffffff")
    for (name, cloud), ax in zip(panels, fig.subplots(1, len(panels), squeeze=False)[0]):
        points = cloud.numpy()
        ax.set_title(NAMES[name], fontsize=12, color=COLORS[name], loc="left", fontweight="bold")
        if name == "target":
            mask = classes.numpy() >= 6
            ax.scatter(points[~mask,0], points[~mask,1], s=6, color=COLORS[name], alpha=.45, linewidths=0)
            ax.scatter(points[mask,0], points[mask,1], s=8, color="#b13f74", alpha=.55, linewidths=0)
        else:
            ax.scatter(points[:,0], points[:,1], s=6, color=COLORS[name], alpha=.45, linewidths=0)
        for index, (x, y) in enumerate(target.centers[:, :2].tolist()):
            color = "#b13f74" if index in (6, 7) else "#8694aa"
            radius = target.sigma * math.sqrt(-2 * math.log(1 - c["protocol"]["gate_quantile"]))
            ax.add_patch(Circle((x,y), radius, edgecolor=color, linewidth=1, linestyle="--", fill=False))
            ax.plot(x, y, marker="+", color=color, markersize=6)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="Coordinate 1", ylabel="Coordinate 2")
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    out = io.BytesIO()
    FigureCanvasAgg(fig).print_png(out)
    return media(out.getvalue(), "image/png")


def tile(data, cols):
    n, h, w = data.shape
    rows = math.ceil(n / cols)
    grid = np.zeros((rows*h, cols*w), dtype=np.uint8)
    for i, sample in enumerate(data):
        y, x = divmod(i, cols)
        grid[y*h:(y+1)*h, x*w:(x+1)*w] = sample
    return grid


def images(draws):
    raw = (255 * draws[:,0]).round().byte().numpy()
    grid = tile(raw, min(8, max(1, math.ceil(math.sqrt(len(raw))))))
    image = Image.fromarray(grid)
    out = io.BytesIO()
    image.save(out, "PNG")
    return {"image": media(out.getvalue(), "image/png")}


def video(draws, source_fps, stride):
    raw = (draws * 255).round().byte().numpy()
    cols = min(4, len(raw))
    frames = np.stack([tile(raw[:, index], cols) for index in range(raw.shape[1])])
    height, width = frames.shape[1:]
    fps = source_fps / stride
    gif = io.BytesIO()
    ims = [Image.fromarray(frame) for frame in frames]
    ims[0].save(gif, "GIF", save_all=True, append_images=ims[1:], loop=0,
                duration=round(1000 / fps), disposal=2)
    output = {"gif": media(gif.getvalue(), "image/gif"), "fps": fps,
              "span_seconds": (len(ims)-1) / fps}
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        process = subprocess.run(
            [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
             "-pixel_format", "gray", "-video_size", f"{width}x{height}", "-framerate", str(fps),
             "-i", "pipe:0", "-threads", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "16", "-movflags", "frag_keyframe+empty_moov+default_base_moof",
             "-f", "mp4", "pipe:1"],
            input=frames.tobytes(), capture_output=True, check=True, timeout=10,
        )
        output["video"] = media(process.stdout, "video/mp4")
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError):
        pass  # The player always has a GIF made from the same frames.
    return output
