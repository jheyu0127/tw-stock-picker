"""Generate Android launcher mipmap icons from desktop/build/icon.png."""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ICON = ROOT / "desktop" / "build" / "icon.png"
RES_DIR = ROOT / "mobile" / "android" / "app" / "src" / "main" / "res"

LEGACY_SIZES = {
    "mipmap-mdpi": 48,
    "mipmap-hdpi": 72,
    "mipmap-xhdpi": 96,
    "mipmap-xxhdpi": 144,
    "mipmap-xxxhdpi": 192,
}

FOREGROUND_SIZES = {
    "mipmap-mdpi": 108,
    "mipmap-hdpi": 162,
    "mipmap-xhdpi": 216,
    "mipmap-xxhdpi": 324,
    "mipmap-xxxhdpi": 432,
}

if not SRC_ICON.exists():
    raise FileNotFoundError(f"Source icon not found: {SRC_ICON}")

base = Image.open(SRC_ICON).convert("RGBA")

for folder, size in LEGACY_SIZES.items():
    out_dir = RES_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    resized = base.resize((size, size), Image.Resampling.LANCZOS)
    resized.save(out_dir / "ic_launcher.png", "PNG")
    resized.save(out_dir / "ic_launcher_round.png", "PNG")

for folder, size in FOREGROUND_SIZES.items():
    out_dir = RES_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    # Place icon centered inside the adaptive icon safe zone (68%)
    inner = int(size * 0.68)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    resized = base.resize((inner, inner), Image.Resampling.LANCZOS)
    offset = (size - inner) // 2
    canvas.paste(resized, (offset, offset), resized)
    canvas.save(out_dir / "ic_launcher_foreground.png", "PNG")

print("Android launcher icons generated successfully.")
