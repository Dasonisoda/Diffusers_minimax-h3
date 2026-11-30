"""Kijai/MiniMax-H3-experimental の w4a8_mixed(comfy_quant 形式)を、本プロジェクトの
pruned CKW4A8 キャッシュ形式(core/pruned.py の CKW4A8Linear 用、safetensors)へ変換する。

対象ファイル(2026-10-08 時点、両者は完全同一構造を header 突合で確認済み):
  - minimax_h3_fl2va_pruned_w4a8_mixed.safetensors  (base: t2va/fl2va 用、12.5GB)
  - minimax_h3_ref2va_pruned_w4a8_mixed.safetensors (ref2va 用、11.8GB。token_refiner が int8)

形式対応(自前キャッシュの実測から導出):
  - 量子化テンソル名: weight→qdata / weight_s_rel→s_rel / weight_s_channel→s_channel /
    weight_codebook→codebook(group16・codebook・convrot256 = 自前 CKW4A8Linear と同一)
  - 融合 QKV(qkv_proj [3*7168, ...])は out 次元の行3分割で to_q/to_k/to_v へ(無損失。
    codebook は分割後の3層で共有値を複製)。mlp.fc1/fc2 → ff.net.0.proj / ff.net.2。
  - blocks.N → transformer_blocks.N、token_refiner.blocks.N → token_refiner.refiner_blocks.N
    (refiner は bf16、同じ行3分割)。
  - ref2va 版の token_refiner は int8(行ごとの weight_scale [N,1])で、入力次元が ConvRot(group 256)で
    **回転済み**のまま格納されている(comfy_quant メタ {"format":"int8_tensorwise","convrot":true,
    "convrot_groupsize":256})。本プロジェクトの refiner は bf16 の無回転なので、行ごとに逆量子化してから
    Hadamard を掛け戻す(H は対称・直交で自己逆。remote code の `_hadamard` と同じ行列)。2026-11-30。
  - adaln_proj.linear.bias(折り込み済み定数項)→ adaln_proj.folded_bias(f32)。
    final_layer.adaln_proj.* → norm_out.*。adaln_t_table → time_embedder.table。
  - adaln_basis / adaln_mean は Kijai のファイルに存在しない(彼の折り込み分解の基底は
    非公開)。**forward では未使用**(remote code 上 LoRA 射影 project_adaln_lora 専用)
    なので multimodalart の adaln_affine.safetensors の値を載せる。⇒ この変換物には released(2688幅)
    AdaLN LoRA を射影できない(turbo LoRA の adaln_proj 因子はスキップする運用が前提)。
  - rope.inv_freq は本プロジェクトの remote code では動的生成のため破棄。
  - comfy_quant メタ blob(U8)は破棄(レイアウト情報は上記で固定)。

出力: <dst>/pruned_ck_w4a8_state.safetensors + config.json(multimodalart pruned の
transformer_ref/config.json を複製 — base/ref 同一アーキ)+ source.json(元ファイルの記録)。
safetensors はテンソルを 1 つずつ書く(全体を RAM に載せない。RAM 16GB の PC でも変換できる)。
core/runner.py の W4A8 経路(H3_W4A8_GROUP_EXPERIMENT)は safetensors だけのキャッシュを読める。
meta.json は書かない(ランナー側のロード経路が専用 env で明示される設計のため)。

使い方(リポジトリ直下で):
  venv/bin/python scripts/convert_kijai_w4a8.py --src <kijai .safetensors> --dst models/prequant/transformer_base_pruned_ck_w4a8
  venv/bin/python scripts/convert_kijai_w4a8.py --src <kijai ref2va .safetensors> --dst models/prequant/transformer_ref_pruned_ck_w4a8
  --compare <既存キャッシュの .safetensors か .pt> で変換結果を鍵ごとに突き合わせる(一致数、最大差、相関)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import pruned as pruned_mod  # noqa: E402

QKV_SPLIT = {"to_q": 0, "to_k": 1, "to_v": 2}
QUANT_SUFFIX = {
    "weight": "qdata",
    "weight_s_rel": "s_rel",
    "weight_s_channel": "s_channel",
    "weight_codebook": "codebook",
}
_ST_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.int8: "I8",
              torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.int32: "I32", torch.int64: "I64"}

Entry = tuple[str, Callable[[], torch.Tensor]]


def write_safetensors_streaming(entries: list[Entry], dst: Path, metadata: dict | None = None) -> int:
    """`entries` = [(鍵, テンソルを作る関数)] を safetensors に 1 つずつ書く。関数は 2 回呼ばれる(ヘッダ用に
    dtype / shape を取る回と、書く回)。一時ファイルに書いて置き換える。書いたバイト数を返す。"""
    header: dict = {}
    offset = 0
    for key, make in entries:
        t = make()
        nbytes = t.numel() * t.element_size()
        header[key] = {"dtype": _ST_DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        del t
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)                          # safetensors と同じく 8 バイト境界まで空白で詰める
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)
        for key, make in entries:
            t = make().contiguous()
            f.write(memoryview(t.view(-1).view(torch.uint8).numpy()))
            del t
    tmp.replace(dst)
    return 8 + len(raw) + offset


def _comfy_quant_meta(f, key: str) -> dict:
    """`<module>.comfy_quant`(U8 の JSON)を読む。無ければ空。"""
    if key not in f.keys():
        return {}
    raw = bytes(f.get_tensor(key).tolist())
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}


def dequantize_rotated_int8(q: torch.Tensor, scale: torch.Tensor, group: int, hadamard) -> torch.Tensor:
    """行ごとの int8(scale [N,1])を逆量子化し、入力次元の ConvRot(group ごとの Hadamard)を掛け戻して bf16 にする。"""
    w = q.to(torch.float32) * scale.to(torch.float32).reshape(-1, 1)
    shape = w.shape
    if shape[-1] % group:
        raise ValueError(f"{shape[-1]} は ConvRot の group {group} で割り切れません")
    h = hadamard(group, w.device, torch.float32)
    w = torch.matmul(w.reshape(-1, shape[-1] // group, group), h).reshape(shape)
    return w.to(torch.bfloat16)


def plan(src: Path, pruned_config_dir: Path, hadamard) -> tuple[list[Entry], list[str]]:
    """変換の計画 [(出力の鍵, 作る関数)] を立てる(データは読まない)。"""
    entries: dict[str, Callable[[], torch.Tensor]] = {}
    dropped: list[str] = []

    def put(key: str, make: Callable[[], torch.Tensor]):
        assert key not in entries, f"二重書き込み: {key}"
        entries[key] = make

    f = safe_open(str(src), framework="pt", device="cpu")       # 書き終わるまで開いたまま(mmap)
    keys = list(f.keys())
    scale_keys = {k for k in keys if k.endswith(".weight_scale")}
    comfy_keys = {k for k in keys if k.endswith(".comfy_quant")}

    def tensor(k: str) -> Callable[[], torch.Tensor]:
        return lambda: f.get_tensor(k)

    def refiner_weight(k: str) -> Callable[[], torch.Tensor]:
        """refiner の重み: bf16 ならそのまま、int8 + weight_scale(ConvRot 回転済み)なら逆量子化 + 逆回転。"""
        if f"{k}_scale" not in scale_keys:
            return tensor(k)
        meta = _comfy_quant_meta(f, k.rsplit(".", 1)[0] + ".comfy_quant")
        if meta.get("format") != "int8_tensorwise":
            raise RuntimeError(f"{k}: 未知の量子化形式 {meta}(int8_tensorwise + convrot だけ対応)")
        group = int(meta.get("convrot_groupsize", 256)) if meta.get("convrot") else 0

        def make():
            q, s = f.get_tensor(k), f.get_tensor(f"{k}_scale")
            if not group:
                return (q.to(torch.float32) * s.to(torch.float32).reshape(-1, 1)).to(torch.bfloat16)
            return dequantize_rotated_int8(q, s, group, hadamard)
        return make

    top = {
        "adaln_t_table": "time_embedder.table",
        "audio_patch_proj.weight": "audio_proj_in.weight",
        "audio_patch_proj.bias": "audio_proj_in.bias",
        "condition_proj.weight": "context_embedder.weight",
        "condition_proj.bias": "context_embedder.bias",
        "final_layer.adaln_proj.linear.weight": "norm_out.linear.weight",
        "final_layer.adaln_proj.linear.bias": "norm_out.folded_bias",
        "final_layer.norm.weight": "norm_out.norm.weight",
        "final_layer.audio_out.weight": "audio_proj_out.weight",
        "final_layer.audio_out.bias": "audio_proj_out.bias",
        "final_layer.video_out.weight": "proj_out.weight",
        "final_layer.video_out.bias": "proj_out.bias",
        "video_patch_proj.weight": "proj_in.weight",
        "video_patch_proj.bias": "proj_in.bias",
    }
    for k in keys:
        if k in comfy_keys or k == "rope.inv_freq":
            dropped.append(k)
            continue
        if k in scale_keys:
            continue                                      # 重み側で一緒に読む
        if k in top:
            nk = top[k]
            if nk == "norm_out.folded_bias":
                put(nk, (lambda k=k: f.get_tensor(k).to(torch.float32)))
            elif nk == "norm_out.linear.weight":
                put(nk, (lambda k=k: f.get_tensor(k).to(torch.bfloat16)))
            else:
                put(nk, tensor(k))
            continue
        parts = k.split(".")
        if parts[0] == "token_refiner":
            # token_refiner.blocks.N.xxx -> token_refiner.refiner_blocks.N.xxx(bf16)
            if parts[1] == "final_norm":
                put("token_refiner.final_norm.weight", tensor(k))
                continue
            assert parts[1] == "blocks", k
            idx, rest = parts[2], ".".join(parts[3:])
            base = f"token_refiner.refiner_blocks.{idx}"
            if rest == "attn.qkv_proj.weight":
                w = refiner_weight(k)
                for name, pos in QKV_SPLIT.items():
                    put(f"{base}.attn.{name}.weight", (lambda w=w, pos=pos: w().chunk(3, dim=0)[pos].contiguous()))
            elif rest == "attn.out_proj.weight":
                put(f"{base}.attn.to_out.0.weight", refiner_weight(k))
            elif rest in ("attn.q_norm.weight", "attn.k_norm.weight"):
                which = "norm_q" if "q_norm" in rest else "norm_k"
                put(f"{base}.attn.{which}.weight", tensor(k))
            elif rest == "mlp.fc1.weight":
                # GEGLU 融合の半分順が diffusers と逆(main blocks の量子化 fc1 と同じ取り違え。
                # multimodalart ref の refiner と相関比較で確定: as-is corr 0.0004 / 入替 0.9995)。
                w = refiner_weight(k)

                def swap(w=w):
                    t = w()
                    hh = t.shape[0] // 2
                    return torch.cat([t[hh:], t[:hh]], dim=0).contiguous()
                put(f"{base}.ff.net.0.proj.weight", swap)
            elif rest == "mlp.fc2.weight":
                put(f"{base}.ff.net.2.weight", refiner_weight(k))
            elif rest in ("norm1.weight", "norm2.weight"):
                put(f"{base}.{rest}", tensor(k))
            else:
                raise RuntimeError(f"未知の refiner キー: {k}")
            continue
        assert parts[0] == "blocks", f"未知のキー: {k}"
        idx = parts[1]
        base = f"transformer_blocks.{idx}"
        rest = ".".join(parts[2:])
        if rest.startswith("adaln_proj.linear."):
            if rest.endswith(".weight"):
                put(f"{base}.adaln_proj.linear.weight", (lambda k=k: f.get_tensor(k).to(torch.bfloat16)))
            else:  # bias = 折り込み済み定数項
                put(f"{base}.adaln_proj.folded_bias", (lambda k=k: f.get_tensor(k).to(torch.float32)))
            continue
        if rest in ("norm1.weight", "norm2.weight"):
            put(f"{base}.{rest}", tensor(k))
            continue
        if rest in ("attn.q_norm.weight", "attn.k_norm.weight"):
            which = "norm_q" if "q_norm" in rest else "norm_k"
            put(f"{base}.attn.{which}.weight", tensor(k))
            continue
        # 量子化テンソル(qkv_proj / out_proj / mlp.fc1 / mlp.fc2 × 4サフィックス)
        mod, suffix = rest.rsplit(".", 1)
        new_suffix = QUANT_SUFFIX[suffix]
        if mod == "attn.qkv_proj":
            if new_suffix == "codebook":
                for name in QKV_SPLIT:
                    put(f"{base}.attn.{name}.codebook", (lambda k=k: f.get_tensor(k).clone()))
            else:
                for name, pos in QKV_SPLIT.items():
                    put(f"{base}.attn.{name}.{new_suffix}", (lambda k=k, pos=pos: f.get_tensor(k).chunk(3, dim=0)[pos].contiguous()))
        elif mod == "attn.out_proj":
            put(f"{base}.attn.to_out.0.{new_suffix}", tensor(k))
        elif mod == "mlp.fc1":
            # Kijai の fc1 は GEGLU 融合の2半分が diffusers の ff.net.0.proj と逆順([up; gate] vs [gate; up])。
            # 出力次元 (dim 0) で半分を入れ替える。qdata [N,K/2] / s_rel [N,K/16] / s_channel [N] はいずれも
            # dim0=出力行。codebook [16] は行に依存しないのでそのまま。
            # (実機で特定: 入替え無しだと qdata 一致率 0.6%、入替えで 99.4% — s_channel は行エネルギーで
            #  入替えに無関係に相関 ~0.1 を示すためこの取り違えは s_channel 検証では検出できない。出力は全面ノイズ化する)
            if new_suffix == "codebook":
                put(f"{base}.ff.net.0.proj.codebook", tensor(k))
            else:
                def swap_q(k=k):
                    t = f.get_tensor(k)
                    h = t.shape[0] // 2
                    return torch.cat([t[h:], t[:h]], dim=0).contiguous()
                put(f"{base}.ff.net.0.proj.{new_suffix}", swap_q)
        elif mod == "mlp.fc2":
            put(f"{base}.ff.net.2.{new_suffix}", tensor(k))
        else:
            raise RuntimeError(f"未知の量子化モジュール: {k}")

    # LoRA 射影専用バッファ(forward 未使用)。multimodalart の adaln_affine.safetensors が adaln_basis + adaln_mean の
    # 実体なのでそれを載せる。注意: Kijai の base は adaln_t_table が ref と完全一致ではない(max diff 0.014 実測)ため、
    # base ではこの basis/mean による AdaLN LoRA 射影は「近似」になる(forward には無関係)。
    affine = pruned_config_dir / "adaln_affine.safetensors"
    for name in ("adaln_basis", "adaln_mean"):
        def from_affine(name=name):
            with safe_open(str(affine), framework="pt", device="cpu") as af:
                return af.get_tensor(name).to(torch.float32)
        put(name, from_affine)
    return list(entries.items()), dropped


def convert(src: Path, dst: Path, pruned_config_dir: Path, hadamard, source_meta: dict | None = None) -> Path:
    t0 = time.time()
    entries, dropped = plan(src, pruned_config_dir, hadamard)
    dst.mkdir(parents=True, exist_ok=True)
    out = pruned_mod.cache_safetensors_path(dst, "ck-w4a8")
    spec = pruned_mod.get_quant_spec("ck-w4a8")
    nbytes = write_safetensors_streaming(entries, out, metadata={"format": "pt", "source": src.name,
                                                                 "quant_config": spec.meta_quant_config})
    shutil.copyfile(pruned_config_dir / "config.json", dst / "config.json")
    (dst / "source.json").write_text(json.dumps({"source_file": src.name, "source_bytes": src.stat().st_size,
                                                 **(source_meta or {}), "tensors": len(entries),
                                                 "converted_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print(f"変換完了: {len(entries)} tensors, {nbytes / 1e9:.2f} GB -> {out}(破棄 {len(dropped)}: comfy_quant メタ / "
          f"rope.inv_freq、{time.time() - t0:.0f} 秒)")
    return out


def _load_any(path: Path) -> dict:
    if path.suffix == ".pt":
        return torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    f = safe_open(str(path), framework="pt", device="cpu")
    return {k: f.get_tensor(k) for k in f.keys()}


def compare(a_path: Path, b_path: Path) -> None:
    """2 つのキャッシュを鍵ごとに突き合わせる(一致 / 最大差と相関)。"""
    a, b = _load_any(a_path), _load_any(b_path)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    print(f"鍵: {len(a)} vs {len(b)}(片方だけ: {len(only_a)} / {len(only_b)}){only_a[:3]}{only_b[:3]}")
    equal, groups = 0, {}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            groups.setdefault("shape/dtype 不一致", []).append(k)
            continue
        if torch.equal(x, y):
            equal += 1
            continue
        xf, yf = x.to(torch.float32).flatten(), y.to(torch.float32).flatten()
        corr = float(torch.corrcoef(torch.stack([xf, yf]))[0, 1]) if xf.numel() > 1 else float("nan")
        kind = k.rsplit(".", 1)[-1]
        groups.setdefault(kind, []).append((k, float((xf - yf).abs().max()), corr))
    print(f"完全一致: {equal}/{len(set(a) & set(b))}")
    for kind, items in groups.items():
        if kind == "shape/dtype 不一致":
            print(f"  {kind}: {len(items)} 例 {items[:3]}")
            continue
        corrs = [c for _, _, c in items]
        print(f"  {kind}: 不一致 {len(items)} 件, 相関 min {min(corrs):.4f} / 中央値 {sorted(corrs)[len(corrs) // 2]:.4f}, "
              f"最大差の最大 {max(d for _, d, _ in items):.4g}  例 {items[0][0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="Kijai の w4a8_mixed safetensors")
    ap.add_argument("--dst", required=True, help="キャッシュの出力ディレクトリ(transformer_base_pruned_ck_w4a8 など)")
    ap.add_argument("--config-dir", default=None,
                    help="pruned の transformer_ref ディレクトリ(config.json / adaln_affine.safetensors / remote code)。"
                         "既定: multimodalart/MiniMax-H3-Pruned の小物だけを HF キャッシュから解決(重みは取らない)")
    ap.add_argument("--source-revision", default="", help="source.json に記録する配布元の revision")
    ap.add_argument("--sha256", action="store_true", help="元ファイルの sha256 を計算して source.json に記録する(12GB で約 30 秒)")
    ap.add_argument("--compare", default=None, help="変換後に突き合わせる既存キャッシュ(.safetensors か .pt)")
    a = ap.parse_args()
    cfg = Path(a.config_dir) if a.config_dir else pruned_mod.pruned_snapshot_dir("multimodalart/MiniMax-H3-Pruned", weights=False) / "transformer_ref"
    mod = pruned_mod.load_pruned_module(cfg.parent)
    meta = {"source_revision": a.source_revision}
    if a.sha256:
        h = hashlib.sha256()
        with open(a.src, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 << 20), b""):
                h.update(chunk)
        meta["source_sha256"] = h.hexdigest()
    out = convert(Path(a.src), Path(a.dst), cfg, mod._hadamard, meta)
    if a.compare:
        compare(out, Path(a.compare))
