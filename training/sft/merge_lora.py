"""Export a LoRA SFT checkpoint as a standalone WeVisOne-VL model."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copy2

from peft import LoraConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from .model import MASK_DECODER_FILE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--base_model", help="Original backbone if it has moved since training.")
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser()
    output_dir = args.output_dir.expanduser()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error("--output_dir must be a new or empty directory")

    sidecar = checkpoint / MASK_DECODER_FILE
    if not sidecar.is_file():
        parser.error(f"missing {sidecar}")

    config = LoraConfig.from_pretrained(checkpoint)
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model or config.base_model_name_or_path,
        dtype="auto",
    )
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = PeftModel.from_pretrained(base, checkpoint, config=config, strict_adapter_check="error")
    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    copy2(sidecar, output_dir / MASK_DECODER_FILE)


if __name__ == "__main__":
    main()
