# 枝刈り W4A8 の本体をファイルから流す(RAM 16GB の PC 向け、2026-11-30)

`H3_W4A8_GROUP_EXPERIMENT=1`(枝刈り + comfy-kitchen W4A8 の本体 12.55GB を、`H3_LOWVRAM=group` で流す実験)を
`H3_GROUP_STREAM_HOST=file` でも動くようにした。これまでは pinned(本体をピン留めしたホスト RAM に置く)だけで、
RSS が 25〜28GB になり RAM 16GB の PC では使えなかった。

## 変更

- `core/pruned.py`: ck-w4a8 のキャッシュ(`pruned_ck_w4a8_state.pt`、素のテンソルだけ)を同名の `.safetensors` に 1 回だけ
  変換する(`convert_cache_to_safetensors`。4 秒、.pt は消さない)。safetensors を mmap のまま assign して読む
  `load_pruned_from_safetensors`(RAM に展開しない)。
- `core/runner.py` `_ensure_transformer_group`: 実験経路で host=file を受け付ける。safetensors が無ければ変換し、mmap で
  読んで `_prequant_files["transformer"]` に登録する(既存の `core/filestream.FileBlockStreamer` がそこから流す)。
  file のときは RAM ガード(40GB)を通さない。pinned 経路は .pt があればそれを、無ければ safetensors を読む
  (通常の枝刈り経路 `load_pruned_ref_from_cache` も同じ)。同日の整理で .pt は消し、キャッシュは safetensors だけにした。
- `core/filestream.py`:
  - `slot_names`: バッファの名前からも turbo LoRA の `.base` を外す(CKW4A8Linear は量子化済みの重みをバッファで持つので、
    これが無いと 300 層 × 約 30MB が「ファイルに無い」扱いになりホスト RAM から流れる)。
  - `FileBlockStreamer._ensure_bufs`: 受け皿を `inference_mode(False)` で作る。生成の中で初めて transformer を読む経路
    (`torch.inference_mode()` の中)では受け皿が推論テンソルになり、読みスレッドでの LoRA の `copy_` が
    "Inplace update to inference tensor outside InferenceMode" で落ちていた(int8 の file 経路にも同じ条件で起きる)。
- `scripts/probe_w4a8_group.py`: `--host pinned|file`、`--ring`、匿名メモリ(RssAnon)の記録。
- `scripts/test_w4a8_group_config.py`: 変換の往復と `.base` の名前解決のテスト(`PYTHONPATH=experiments/w4a8_deps` で実行)。

## 実測(RTX A4000 16GB、512×512・124 フレーム・4 step turbo・seed 42、`scripts/probe_w4a8_group.py --limit-gb 5.0 --size 512`)

RAM は `systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0` で 16GB に制限した。

| host | 時間 | 匿名メモリの最大 | RSS の最大 | GPU(プロセス) | MP4 |
|---|---|---|---|---|---|
| pinned(従来、RAM 制限なし) | 109 秒 | (未記録) | 27.7GB | 5.20GB | 06eebcf8… |
| **file(RAM 16GB)** | **87 秒** | **7.2GB** | 9.4GB | 5.14GB | 06eebcf8…(同一) |
| file(RAM 16GB、ページキャッシュを捨ててから) | 90 秒 | 7.3GB | — | 5.15GB | 06eebcf8…(同一) |

- MP4 は 3 つともバイト単位で一致(置き場所を変えただけで値は変わらない)。
- 1 ステップ 8.1〜8.4 秒。読み待ちは 0.04〜0.3 秒/ステップ(NVMe 5.2GB/s 相当。16GB では 50 単位のうち 32 を使うたびに
  捨てるので、毎ステップ約 7.3GiB をディスクから読む)。SATA SSD(0.5GB/s)なら 1 ステップ +15 秒程度の見込み。
- 匿名メモリの内訳: デノイズ中 4.6GB(TE の受け皿、LoRA 1.24GiB、受け皿 3 × 0.23GiB など)、デコード中 6.7GB
  (VAE デコーダ 4.5GiB をピン留め。RAM の予算が足りない PC ではファイルから流す既存の経路に落ちる)。
- 本体の読み込みは 0.1 秒(mmap)。pinned は 5.7 秒 + ピン留め 3 秒。

## 参照モード(Ref2VA、同日)

`_ensure_transformer_ref_group` も同じ経路に乗せた(読み込みは `_load_w4a8_experiment_transformer` に共通化。
`transformer_ref_pruned_ck_w4a8` のキャッシュは base と鍵・形が完全に同じ)。turbo LoRA は ref2v 4step
(`H3_TURBO_LORA_FILE`、base は `H3_TURBO_LORA_FILE_BASE` で fl2v 4step のまま)。

実測(A4000、512×512・124 フレーム・4 step・seed 42、参照 = 人物画像 1 枚 + 歌声 5 秒、
`scripts/probe_w4a8_group.py --mode ref2va --limit-gb 5.0 --size 512`):

| host | 時間 | うちデノイズ / デコード | 匿名メモリの最大 | GPU(プロセス) | MP4 |
|---|---|---|---|---|---|
| pinned(RAM 制限なし) | 153 秒 | 65 / 49 秒 | 23.9GB | 5.26GB | 8b1963d5… |
| **file(RAM 16GB)** | **143 秒** | **63 / 50 秒** | **7.9GB** | **5.26GB** | 8b1963d5…(同一) |

- MP4 はバイト単位で一致。口の動きは歌声に合わせて変わる(`outputs/w4a8_ref_20261130_134337/contact.png`)。
- 1 ステップ 19.5〜20.5 秒(参照行が加わるぶん t2va の 8 秒より長い)。読み待ちは 0.00 秒(計算に完全に隠れる)。
- transformer_ref のキャッシュの変換は 8 秒(ページキャッシュに無い状態)。

## Kijai の公開 W4A8 からキャッシュを作る(同日)

`scripts/convert_kijai_w4a8.py` を次のように直した。bf16(66GB)を落として手元で量子化する代わりに、
Kijai/MiniMax-H3-experimental(同意なし)の w4a8_mixed(通常用 12.54GB・参照用 11.77GB)を変換する。

- 出力は safetensors(テンソルを 1 つずつ書く。全体を RAM に載せないので RAM 16GB の PC でも変換できる)。
  `.pt` は書かない。runner の W4A8 経路は safetensors だけのキャッシュを読める(pinned でも mmap で読んで
  blockstream がピン留めバッファへ写す)。
- 参照用の token_refiner(int8、行ごとの scale、入力次元が ConvRot group 256 で回転済み)を、逆量子化してから
  Hadamard を掛け戻して bf16 にする(H は自己逆。remote code の `_hadamard` を使う)。これまで未対応で拒否していた箇所。
- `--compare` で既存キャッシュと鍵ごとに突き合わせる。`--sha256` と `--source-revision` で元ファイルを `source.json` に記録。
- config / adaln_affine / remote code は `core.pruned.pruned_snapshot_dir(weights=False)` で解決(重みは取らない)。

手順(リポジトリ直下):

```bash
venv/bin/python -c "from huggingface_hub import hf_hub_download as d; d('Kijai/MiniMax-H3-experimental', 'minimax_h3_fl2va_pruned_w4a8_mixed.safetensors', local_dir='experiments/kijai')"
venv/bin/python scripts/convert_kijai_w4a8.py --src experiments/kijai/minimax_h3_fl2va_pruned_w4a8_mixed.safetensors --dst models/prequant/transformer_base_pruned_ck_w4a8 --sha256
# 参照用も同じ(minimax_h3_ref2va_pruned_w4a8_mixed.safetensors → transformer_ref_pruned_ck_w4a8)。変換後は元ファイルを消してよい
```

検証(revision 43680538b2、sha256 は HF の値と一致):

| | 変換 | 既存キャッシュとの突き合わせ |
|---|---|---|
| 通常用 | 5 秒、12.55GB | **1537/1537 ビット一致**(既存の通常用キャッシュが同じ手順で作られていた裏付け) |
| 参照用 | 8 秒、12.55GB | 完全一致 523/1537。qdata 相関 0.9998、s_rel 0.999、s_channel 0.9999(同じ bf16 から別に量子化したぶんの差)。refiner の bf16 は相関 0.9999・最大差 0.125(int8 の量子化誤差) |

参照用で生成(A4000、file、RAM 16GB、同じ参照・seed 42): 137 秒、匿名メモリ 8.0GB、GPU 5.28GB。
手元のキャッシュの出力と比べて PSNR 33.9dB(同じ構図・同じ口の動き。4bit の符号が一部違うぶんの差)。
`outputs/w4a8_ref_20261130_140330/contact.png`。

ライト版の H3 のダウンロードは、これで本体 24.3GB(通常用 + 参照用)+ 投影 TE + VAE + LoRA になる。

## 小さい VAE(fp16 の写し 5.21GB)を fp16 のまま読む(同日)

`scripts/prepare_h3_light_vae.py` が書く fp16 の写し(公式 fp32 10.42GB の半分、全 703 テンソルが `vae.to(float16)` と
ビット一致)を `H3_VIDEO_VAE_DIR=<ディレクトリ>` で指す。

- `AutoencoderKLMiniMaxH3._keep_in_fp32_modules`(encoder / decoder …)のせいで `torch_dtype=float16` が無視され、
  fp16 のシャードが fp32 に広げられていた(匿名メモリ 10.4GB。RAM 16GB の PC で OOM、実測)。読む間だけこれを外し、
  fp16 のまま mmap で読む(`H3_VIDEO_VAE_FP16=1` のとき。audio_vae は fp32 のまま別に読む)。
- file モードのデコーダは、その fp16 シャードから直接流す(`core/filestream.py` は複数ファイルの索引を引ける)。
  `vae_decoder_fp16` のキャッシュ(4.83GB)は要らなくなる。`core/vaecache.source_is_fp16()` がシャードのヘッダで判定する。
- 公式 fp32 のまま(`H3_VIDEO_VAE_DIR` 未指定)の挙動は変えていない。

実測(A4000、file、RAM 16GB、`--vae-path experiments/vae_fp16`。この写しは同日の整理で消し、同一内容の
`models/vae_fp16_unsloth` を残した): t2va 87 秒・匿名 7.2GB・GPU 5.16GB、ref2va 137 秒・
匿名 7.9GB・GPU 5.26GB。**MP4 は fp32 VAE のときとバイト単位で一致**(06eebcf8… / 8b1963d5…)。
RAM を 8GB に絞ると、デコーダはピン留めせずに 3 つのシャードから直接流す分岐に入り(1 パス 0.7 秒、読み待ち 0.65 秒)、
t2va 87 秒・**匿名 4.9GB・GPU 4.36GB** で完走、MP4 も同一。RAM 8GB の PC でも動く見込み。

ライト版の H3 のディスク: 本体 2 つ 25.1GB + 投影 TE 3.06GB + 映像 VAE 5.21GB + 音声 VAE 0.61GB + turbo LoRA 2 つ 2.76GB
≈ 36.7GB(通常の動画だけなら 24.2GB)。`vae_decoder_fp16` と bf16 の原本は不要。

## 公開済みの fp16 VAE(ComfyUI 形式)を使う(同日)

unsloth/MiniMax-H3-GGUF と Comfy-Org/MiniMax-H3 の `vae/minimax_h3_video_vae_fp16.safetensors`(5.21GB、同意なし)は
ComfyUI の鍵の並びで、そのままでは diffusers 形式として読めない。鍵の対応を全テンソルで確定し、
`scripts/convert_comfy_vae_fp16.py` で diffusers 形式のディレクトリに変換する(テンソルを 1 つずつ書く。6 秒)。

| ComfyUI(unsloth) | diffusers | 備考 |
|---|---|---|
| `decoder.x_embedder.*` | `decoder.proj_in.*` | 同値 |
| `decoder.transformer_blocks.N.attn.to_qkv` [6144, 2048] | `attn.to_q / to_k / to_v` | ヘッドごとに [q, k, v] が交互(`view(32, 3, 64, in)`)。単純な 3 分割では不一致 |
| `attn.to_out` | `attn.to_out.0` | 同値 |
| `ff.w1` [16384, 2048] | `ff.net.0.proj` | 出力次元の前半・後半を入れ替え(bias も) |
| `ff.w2` | `ff.net.2` | 同値 |
| `encoder.down.N.block.M.*`(`nin_shortcut`) | `encoder.down_blocks.N.resnets.M.*`(`conv_shortcut`) | 同値 |
| `encoder.down.N.downsample.conv` | `encoder.down_blocks.N.downsamplers.0.conv` | 同値 |
| `decoder.mask_token`(全ゼロ)、`latents_mean / std` | (無し) | diffusers は zeros_like と config で持つ。捨てる |

検証(unsloth revision babc040e、sha256 7c1f1314…): 変換結果は、公式 fp32 から `prepare_h3_light_vae.py` で写した fp16 と
**703 テンソルすべてビット一致**。変換したディレクトリを `H3_VIDEO_VAE_DIR` に指して t2va(A4000、file、RAM 16GB)を
生成: 87 秒・匿名 7.3GB・GPU 5.12GB、MP4 は公式 fp32 VAE のときと同一。ライト版は公式 fp32(10.42GB)を落とさずに済む。

## 残っていること

- ライト版の setup への組み込み(Kijai の 2 ファイルと unsloth の VAE の取得と変換、環境変数)。
- 8GB / 6GB の GPU での実測(今回は `--limit-gb 5.0` の割り当て上限で模擬)。
