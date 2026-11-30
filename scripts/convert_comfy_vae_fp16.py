"""ComfyUI 形式の MiniMax-H3 映像 VAE(fp16、1 ファイル 5.21GB。unsloth/MiniMax-H3-GGUF や Comfy-Org/MiniMax-H3 の
`vae/minimax_h3_video_vae_fp16.safetensors`)を、本プロジェクトが読む diffusers 形式(`AutoencoderKLMiniMaxH3`)の
ディレクトリに変換する(2026-11-30)。公式 fp32(10.42GB)を落として `scripts/prepare_h3_light_vae.py` で写す代わりに、
公開済みの fp16 を 5.21GB だけ取って使うため(`H3_VIDEO_VAE_DIR` で指す)。

鍵の対応(unsloth の fp16 と、公式 fp32 を fp16 に写したもの(prepared)を全テンソルで突き合わせて確定):
  - decoder.x_embedder.*                      -> decoder.proj_in.*
  - decoder.transformer_blocks.N.attn.to_qkv  -> attn.to_q / to_k / to_v。並びはヘッドごとに [q, k, v] が交互
                                                 (view(heads, 3, head_dim, in) → permute(1, 0, 2, 3))。単純な 3 分割ではない
  - decoder.transformer_blocks.N.attn.to_out  -> attn.to_out.0
  - decoder.transformer_blocks.N.ff.w1        -> ff.net.0.proj。出力次元の前半・後半を入れ替える(gate/up の順が逆)。bias も
  - decoder.transformer_blocks.N.ff.w2        -> ff.net.2
  - encoder.down.N.block.M.*                  -> encoder.down_blocks.N.resnets.M.*(nin_shortcut -> conv_shortcut)
  - encoder.down.N.downsample.conv.*          -> encoder.down_blocks.N.downsamplers.0.conv.*
  - decoder.mask_token(全ゼロ。diffusers は zeros_like で作る)、latents_mean / latents_std(config に持つ)は捨てる
  - それ以外(norm / scale / register_tokens / conv_in / conv_out / quant_conv …)は同名
config.json は公式リポジトリ(MiniMaxAI/MiniMax-H3 の vae/config.json、同意なし)から取る。

使い方(リポジトリ直下):
  venv/bin/python scripts/convert_comfy_vae_fp16.py --src <minimax_h3_video_vae_fp16.safetensors> --dst models/vae_fp16
  --compare <diffusers 形式のディレクトリ> で突き合わせ(prepared の写しと全テンソル一致するはず)。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("convert_kijai_w4a8", Path(__file__).with_name("convert_kijai_w4a8.py"))
_kijai = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kijai)
write_safetensors_streaming = _kijai.write_safetensors_streaming

OUT_FILE = "diffusion_pytorch_model.safetensors"
DROP = ("decoder.mask_token", "latents_mean", "latents_std")


def split_qkv(t: torch.Tensor, heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 QKV(ヘッドごとに [q, k, v] が交互、[heads * 3 * head_dim, ...])を q / k / v に分ける。"""
    rest = t.shape[1:]
    parts = t.reshape(heads, 3, head_dim, *rest).transpose(0, 1).reshape(3, heads * head_dim, *rest)
    return parts[0].contiguous(), parts[1].contiguous(), parts[2].contiguous()


def swap_halves(t: torch.Tensor) -> torch.Tensor:
    h = t.shape[0] // 2
    return torch.cat([t[h:], t[:h]], dim=0).contiguous()


def map_key(k: str) -> str | None:
    """ComfyUI の鍵 → diffusers の鍵(融合 QKV は呼び出し側で 3 つに分ける)。None は捨てる。"""
    if k in DROP:
        return None
    if k.startswith("decoder.x_embedder."):
        return "decoder.proj_in." + k.split(".", 2)[2]
    m = re.match(r"encoder\.down\.(\d+)\.block\.(\d+)\.(.+)", k)
    if m:
        rest = m.group(3).replace("nin_shortcut", "conv_shortcut")
        return f"encoder.down_blocks.{m.group(1)}.resnets.{m.group(2)}.{rest}"
    m = re.match(r"encoder\.down\.(\d+)\.downsample\.conv\.(.+)", k)
    if m:
        return f"encoder.down_blocks.{m.group(1)}.downsamplers.0.conv.{m.group(2)}"
    m = re.match(r"(decoder\.transformer_blocks\.\d+\.)(.+)", k)
    if m:
        base, rest = m.groups()
        if rest.startswith("attn.to_out."):
            return base + "attn.to_out.0." + rest.split(".", 2)[2]
        if rest.startswith("ff.w1."):
            return base + "ff.net.0.proj." + rest.split(".", 2)[2]
        if rest.startswith("ff.w2."):
            return base + "ff.net.2." + rest.split(".", 2)[2]
        return k
    return k


def plan(src: Path, config: dict) -> tuple[list, list[str]]:
    heads, head_dim = int(config["decoder_num_attention_heads"]), int(config["decoder_attention_head_dim"])
    f = safe_open(str(src), framework="pt", device="cpu")          # 書き終わるまで開いたまま(mmap)
    entries: dict = {}
    dropped: list[str] = []

    def put(key, make):
        assert key not in entries, f"二重書き込み: {key}"
        entries[key] = make

    for k in f.keys():
        if ".attn.to_qkv." in k:
            base, leaf = k.rsplit(".", 1)
            base = base.replace(".attn.to_qkv", "")
            for i, name in enumerate(("to_q", "to_k", "to_v")):
                put(f"{base}.attn.{name}.{leaf}", (lambda k=k, i=i: split_qkv(f.get_tensor(k), heads, head_dim)[i]))
            continue
        nk = map_key(k)
        if nk is None:
            dropped.append(k)
            continue
        if ".ff.net.0.proj." in nk:
            put(nk, (lambda k=k: swap_halves(f.get_tensor(k))))
        else:
            put(nk, (lambda k=k: f.get_tensor(k)))
    # 捨てる latents_mean / latents_std は config と同じ値のはず(違えば別のモデル)
    for name in ("latents_mean", "latents_std"):
        if name in f.keys() and not torch.allclose(f.get_tensor(name).float(), torch.tensor(config[name], dtype=torch.float32), atol=1e-3):
            raise RuntimeError(f"{name} が config.json と一致しません(別の VAE?)")
    return list(entries.items()), dropped


def expected_keys(config: dict) -> set[str]:
    """diffusers の AutoencoderKLMiniMaxH3 がこの config で持つ state_dict の鍵(meta で作るので RAM は使わない)。"""
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLMiniMaxH3

    with init_empty_weights():
        model = AutoencoderKLMiniMaxH3.from_config(config)
    return set(model.state_dict().keys())


def convert(src: Path, dst: Path, config_path: Path, source_meta: dict | None = None) -> Path:
    t0 = time.time()
    config = json.loads(config_path.read_text())
    entries, dropped = plan(src, config)
    got = {k for k, _ in entries}
    want = expected_keys({k: v for k, v in config.items() if not k.startswith("_")})
    if got != want:
        raise RuntimeError(f"鍵が diffusers と合いません: 足りない {sorted(want - got)[:5]} / 余分 {sorted(got - want)[:5]}")
    dst.mkdir(parents=True, exist_ok=True)
    out = dst / OUT_FILE
    nbytes = write_safetensors_streaming(entries, out, metadata={"format": "pt", "source": src.name})
    shutil.copyfile(config_path, dst / "config.json")
    (dst / "source.json").write_text(json.dumps({"source_file": src.name, "source_bytes": src.stat().st_size,
                                                 **(source_meta or {}), "tensors": len(entries), "dropped": dropped,
                                                 "converted_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"変換完了: {len(entries)} tensors, {nbytes / 1e9:.2f} GB -> {out}(捨てた {len(dropped)}: {dropped}、{time.time() - t0:.0f} 秒)")
    return out


def compare(out: Path, other_dir: Path) -> None:
    a = safe_open(str(out), framework="pt", device="cpu")
    b = {}
    for p in sorted(Path(other_dir).glob("*.safetensors")):
        g = safe_open(str(p), framework="pt", device="cpu")
        for k in g.keys():
            b[k] = g.get_tensor(k)
    ka = set(a.keys())
    print(f"鍵: {len(ka)} vs {len(b)}(片方だけ {len(ka - set(b))} / {len(set(b) - ka)})")
    equal, diff = 0, []
    for k in sorted(ka & set(b)):
        x, y = a.get_tensor(k), b[k]
        if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y):
            equal += 1
        else:
            diff.append(k)
    print(f"完全一致: {equal}/{len(ka & set(b))}  不一致の例: {diff[:5]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="ComfyUI 形式の fp16 映像 VAE(1 ファイル)")
    ap.add_argument("--dst", required=True, help="出力ディレクトリ(diffusers 形式。H3_VIDEO_VAE_DIR に指定する)")
    ap.add_argument("--config", default=None, help="vae/config.json(既定: MiniMaxAI/MiniMax-H3 から取る)")
    ap.add_argument("--source-revision", default="")
    ap.add_argument("--sha256", action="store_true")
    ap.add_argument("--compare", default=None, help="突き合わせる diffusers 形式のディレクトリ")
    a = ap.parse_args()
    if a.config:
        cfg = Path(a.config)
    else:
        from huggingface_hub import hf_hub_download

        cfg = Path(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json"))
    meta = {"source_revision": a.source_revision}
    if a.sha256:
        h = hashlib.sha256()
        with open(a.src, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 << 20), b""):
                h.update(chunk)
        meta["source_sha256"] = h.hexdigest()
    out = convert(Path(a.src), Path(a.dst), cfg, meta)
    if a.compare:
        compare(out, Path(a.compare))
