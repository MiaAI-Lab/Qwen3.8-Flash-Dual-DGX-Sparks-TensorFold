# Opt-in: the same model on upstream TensorFold `v1.4.2` (`--tp 2`)

This folder is an **opt-in alternative**. It does not change the recipe's defaults: `./start.sh`, `scripts/` and
`patches/` at the top level are untouched.

It is our follow-up to this recipe. We ran the recipe on two Sparks from 2026-12-03 and then moved the same model
and the same two-Spark layout to upstream TensorFold. Upstream rewrote the Flash Next engine after the `zig-flashnext`
branch, and `v1.3.7`+ serves `nvidia/Qwen3.8-Flash-Next-NVFP4` on two GB10s itself (`--tp 2 --rank N --master …`,
upstream `docs/recipes/flash-next-cuda.md`). So this build has none of the 12 patches of the top level. It has 11
small patches on top of the upstream tag instead, and its own Dockerfile.

| | |
|---|---|
| Engine | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) tag `v1.4.2` (`4781e2836f6fe6b01ac423480585fc4cad151317`) + [`patches/0001`–`0011`](patches/) |
| Checkpoint | `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fc694b54` (the same pin as the top level) |
| Image | Built locally: `tensorfold-qwen38:v1.4.2-4781e283-tp2m`, label `tf.patches=8d4827c9dcc7`, ~4.1 GB (our tested build had `29d5dea114aa`: the same code, only the patch author lines differ) |
| Runtime | `nvidia/cuda:13.5.0-runtime-ubuntu24.04`, no torch and no transformers in the serving path (PID 1 is `tensorfold-native`) |
| Context / parallel | 262,144 (native window, no YaRN) / 9 requests at once (8 clients + 1 free lane for a health probe) |
| KV cache | FP8 (`--kv-cache fp8`, patches `0002` + `0003`), each rank holds half of the KV heads |
| Input | text, images, video, PDF; tool calls |

## Why

- **Upstream engine.** Fixes and speed-ups from upstream come with a tag bump and a patch rebase, not a port. From
  `v1.3.10` to `v1.4.0`, upstream took the RoCE all-gather, the deterministic FP32 sum, the batched CQ drain, the
  MXFP8/FP4 prompt tiles and the PLE read-ahead, so our patch set went from 17 to 10.
- **Many large prompts at once.** On our two Sparks, 8 cold 32–128k prompts at the same time held all lanes for
  3.5 minutes with the top-level build (a health probe waited 212 s). With this build and `PARALLEL=9` the probe
  stays under 1.5 s in the same test.
- **A small runtime image.** Every download in the Dockerfile is pinned by SHA-256. Trivy 0.76.1 (CRITICAL / HIGH):
  0 / 0 on 2026-12-11.
- **Warm image turns at `--tp 2`** (patch `0011`, see below): a second turn with 3 screenshots answers in 0.35 s
  instead of 12–16 s.

## Patches

All patches are bit-exact: `tools/exact.py` (drafted = plain, concurrent = alone) passes with them.

| Patch | What it does |
|---|---|
| `0001` | Raise the Flash Next default image-token cap to 16,384 |
| `0002` | `--kv-cache fp8` (e4m3 + power-of-two scale), rebased on `v1.4.2` |
| `0003` | `--kv-cache fp8` for `.half` heads at `--tp 2`, plus an `Identity.kv8` field so both ranks agree |
| `0004` | NVFP4 routed-expert prompt-fast path, `TF_FLASHNEXT_PDL` |
| `0005` | Bit-exact raw-FP8 attention path (`TF_FLASHNEXT_ATTN_RAW=1`) |
| `0006` | Bit-exact `TF_FLASHNEXT_HC_UPMIX=1` (`fn_hc_up_mix_k32`) |
| `0007` | RoCE-backed decode and window CUDA graphs at TP=2 (`TF_FLASHNEXT_DECODE_GRAPH=1`) |
| `0008` | `.half` GDN/attention multi-lane kernels, batched `drawsMany` / `draftMany` at TP=2 |
| `0009` | Local MoE slot reduction, row-parallel K-split on `out_proj` / `o_proj` / `shared_expert.down_proj` |
| `0010` | `fn_moe_sum_owned`: skip `s.y` zeroing, `shared_out` copies and routed slots the rank does not own |
| `0011` | At TP=2, restore the prompt cache first on both ranks, then encode only the images after the kept state |

`0011` in detail: in `zig/src/families/flashnext/cuda_lanes.zig` the leader passed `from = 0` to the vision tower
when `ranks != null`. It sent the tower rows of every image to its peer *before* it restored the kept state, so each
warm turn encoded all old images again. Since upstream `38bdd05fd` one rank skips them, but at TP=2 both did the
work. The patch restores first on both ranks; the follower takes the media frame after its restore. This is still so
on upstream `main` `07e41c605` (2026-12-10).

## Numbers (our two Sparks, stock clock)

sparkDash through the OpenAI API, the same tool as the top-level README. Our settings for both columns: context
262,144, FP8 KV, thinking on. The top-level build ran with 8 lanes on 2026-12-03, this build with 9 on 2026-12-10.
Different days and drivers, so read small differences as noise.

| | Top-level recipe `dc05c91` | This build |
|---|---:|---:|
| Decode prose, 1 / 8 requests (tok/s, all together) | 66.6 / 207.3 | 55.6 / 205.4 |
| Decode code, 1 / 8 requests | 84.3 / 230.5 | 106.3 / 245.1 |
| Prefill 8k / 64k (tok/s) | 3,647 / 3,311 | 3,369 / 3,060 |
| 8 cold 32–128k prompts at once: health probe max | 212 s | 1.41 s |
| Full load, 8 sessions × 4 turns, 20 min: warm cache reuse | 1.00 | 1.00 |

Short: one prose stream and prefill are faster on the top-level build. Code decode and behaviour under heavy load
are better here.

Checks that pass (2026-12-11): `tools/exact.py` (also with a 3k pad), `tools/toolcheck.py`, a vision check,
the full-load test above, a concurrency sweep from 1 to 8 users with 0 broken tool calls, and
gsm8k_cot / ifeval / mmlu_pro (50 items each) 0.960 / 0.920 / 0.847.

## Build

On one Spark, with ~16 GiB free memory (it can run next to a model):

```bash
cd upstream-v142
git clone https://github.com/ashhart/TensorFold tensorfold
git -C tensorfold checkout v1.4.2
./build-image.sh --apply-patches --trivy        # tag tensorfold-qwen38:v1.4.2-4781e283-tp2m
```

`build-image.sh --dry-run` prints the plan and the patch hash. Both ranks must run the same binary (they compare it
at the rendezvous), so copy the image to the other Spark instead of building it twice:

```bash
docker save tensorfold-qwen38:v1.4.2-4781e283-tp2m | ssh <worker> docker load
```

Compare `docker image inspect -f '{{.RootFS.Layers}}'` on both Sparks, not the image ID (`docker load` can show a
new ID for the same layers).

## Run

The checkpoint must be in the Hugging Face cache on both Sparks (for example with `scripts/prepare.sh` of the top
level, or `hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54fb0174e0913e6adf86691ef85a4ead47`).

```bash
cd upstream-v142
cp dual.env.example dual.env       # set WORKER=user@<worker CX7 address> and MASTER=<this Spark's CX7 address>
mkdir -p ~/.config/qwen38-dual && chmod 700 ~/.config/qwen38-dual
head -c 48 /dev/urandom | base64 > ~/.config/qwen38-dual/tf-rank.key   # copy the same file to the worker
chmod 600 ~/.config/qwen38-dual/tf-rank.key
printf 'TENSORFOLD_API_KEY=%s\n' "$(openssl rand -hex 24)" > ~/.config/qwen38-dual/api.env
chmod 600 ~/.config/qwen38-dual/api.env
DRY_RUN=1 ./start.sh               # shows both docker run commands
./start.sh                          # rank 1 over SSH first, then rank 0; waits for /v1/models and runs a chat check
./stop.sh
```

- The API listens on `0.0.0.0:8000` with the API key. `--metrics-open` serves `/metrics` without the key: allow port
  8000 only from your own clients (firewall).
- Memory: `TENSORFOLD_MEMORY_RESERVE_GIB` (default 12) leaves room for other work; the KV pool shrinks by the same
  amount. `start.sh` refuses to start below `MEM_NEED_GIB` (80) free on either Spark.
- The NCCL defaults use the stock DGX OS names of the two CX7 halves (`rocep1s0f0`, `roceP2p1s0f0`,
  `enp1s0f0np0`). `NCCL_IB_ADDR_RANGE` defaults to the `/24` of `MASTER`. Override them in `dual.env` if your link is
  different.
- All other settings and their defaults: the head of `start.sh` and `dual.env.example`.

## Known limits

- If rank 1 dies under load, rank 0 stays up and new calls get HTTP 503 at once, but the calls that were running
  hang until the client times out. Not fixed yet.
- Context is the native 262,144; the 1M YaRN window of the top level is not set up here.
- INT4-AR (`QUANT=int4ar`) is not tested with this build: two ranks split only a ModelOpt checkpoint
  (`FlashNextRanksNeedModelopt`).
- Upstream `v1.4.2` itself fails two host test steps (`build-flashnext-tp-sync`, a macOS-only assert, and the debug
  compile of `test-vision-image-cache-host`). They fail the same on the clean tag.

## Credits

Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and the TensorFold contributors (the engine,
its `--tp 2` path and the RoCE all-gather). Patch `0002` is rebased from MiaAI-Lab's
[Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
PR #94 (FP8 KV cache). The gate tools in `../tools/` and the idea of this whole setup come from this recipe. The model,
checkpoint and runtime credits of the top-level [`CREDITS.md`](../CREDITS.md) apply here too. The patches and scripts
in this folder are under the repository's Apache License 2.0.
