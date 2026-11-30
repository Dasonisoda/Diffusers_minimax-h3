"""Save the runner's existing FP16 video-VAE representation without its FP32 original.

CPU-only, cached inputs only. Audio VAE is deliberately NOT converted.
Usage: venv/bin/python scripts/prepare_h3_light_vae.py --output experiments/vae_fp16
"""
import argparse
import json
from pathlib import Path
import shutil

import torch
from diffusers import AutoencoderKLMiniMaxH3
from huggingface_hub import hf_hub_download
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if shutil.disk_usage(output.parent).free < 8_000_000_000:
        raise RuntimeError("At least 8GB free space required")
    config = Path(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json", local_files_only=True))
    model = AutoencoderKLMiniMaxH3.from_pretrained(str(config.parent), local_files_only=True,
                                                torch_dtype=torch.float32)
    before = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    # This is the same explicit cast as H3_VIDEO_VAE_FP16, not a new quantizer.
    model.to(torch.float16)
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(output), safe_serialization=True, max_shard_size="2GB")
    expected = model.state_dict()
    seen = set()
    for shard in sorted(output.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                tensor = reader.get_tensor(key)
                if key in seen or not torch.equal(tensor, expected[key]):
                    raise RuntimeError(f"Serialization mismatch: {key}")
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise RuntimeError(f"Non-finite FP16 tensor: {key}")
                seen.add(key)
    if seen != set(expected):
        raise RuntimeError("Missing serialized tensors")
    report = {"source": str(config.parent), "original_tensor_bytes": before,
              "saved_bytes": sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
              "verified_tensors": len(seen), "fp16_roundtrip_bit_equal": True,
              "audio_vae_converted": False}
    (output / "conversion.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
