"""CLI helper to download and verify TTS, STT (Whisper), VAD (Silero), and Translation models locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import AppSettings
from app.engines.model_manager import ModelManager


def main() -> int:
    parser = argparse.ArgumentParser(description="Download AI models for ZACK AI VOICE STUDIO v2.0")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["voxcpm2"],
        help=(
            "Model IDs to download: voxcpm2 kokoro cosyvoice3 f5_tts xtts_v2 piper_tts qwen3_tts "
            "zonos3_mini whisper_base whisper_large_v3 silero_vad nllb_200_600m (or 'all')"
        ),
    )
    parser.add_argument("--update", action="store_true", help="Force re-download/update existing weights")
    args = parser.parse_args()

    settings = AppSettings.load(ROOT)
    mm = ModelManager(settings)

    all_ids = [e.engine_id for e in mm.list_engines()] + [m.model_id for m in mm.list_auxiliary_models()]
    targets = all_ids if "all" in args.engines else args.engines
    for mid in targets:
        print(f"[Model Installer] Downloading {mid}...")
        try:
            path = mm.download_model(
                mid,
                progress_cb=lambda pct, msg: print(f"  {pct}% - {msg}"),
                force_update=args.update,
            )
            print(f"[Model Installer] Ready at: {path}")
        except Exception as exc:
            print(f"[Model Installer] Failed for {mid}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
