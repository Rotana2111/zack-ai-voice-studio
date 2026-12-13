"""Generate crisp multi-resolution studio application icon (ICO + PNG) for ZACK AI VOICE STUDIO."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def generate_studio_icon(assets_dir: Path) -> tuple[Path, Path]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark studio tile background with subtle indigo border
    pad = 24
    radius = 104
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(15, 20, 34, 255),
        outline=(99, 102, 241, 255),
        width=16,
    )

    # Inner glowing studio ring
    draw.rounded_rectangle(
        [pad + 26, pad + 26, size - pad - 26, size - pad - 26],
        radius=radius - 20,
        fill=(22, 29, 49, 255),
        outline=(34, 211, 238, 120),
        width=6,
    )

    # 7-bar stylized AI audio waveform gradient (indigo -> violet -> cyan)
    bars = [
        (118, 120, (99, 102, 241, 255)),
        (164, 210, (124, 92, 255, 255)),
        (210, 290, (110, 125, 255, 255)),
        (256, 336, (56, 189, 248, 255)),
        (302, 276, (34, 211, 238, 255)),
        (348, 196, (56, 189, 248, 255)),
        (394, 118, (99, 102, 241, 255)),
    ]
    bar_w = 26
    cy = size // 2
    for cx, h, color in bars:
        x0 = cx - bar_w // 2
        y0 = cy - h // 2
        x1 = cx + bar_w // 2
        y1 = cy + h // 2
        draw.rounded_rectangle([x0, y0, x1, y1], radius=bar_w // 2, fill=color)

    # Small cyan AI spark dot in top-right corner
    draw.ellipse([362, 86, 404, 128], fill=(34, 211, 238, 255))

    png_path = assets_dir / "zack_studio.png"
    ico_path = assets_dir / "zack_studio.ico"
    img.save(png_path, format="PNG")
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return ico_path, png_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    ico, png = generate_studio_icon(root / "app" / "assets")
    print(f"Generated icon: {ico} ({ico.stat().st_size} bytes) & {png}")
