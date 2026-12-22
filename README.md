# Mistral 5 Nano (95B-A7B) EXLR8 Dense - DGX Spark Recipe (1x & 2x)

Verified 1x and 2x NVIDIA DGX Spark (GB10, `sm_121`) Recipes 2.0 overlay (`overlays.json`, schema `2.1.0`) and standalone `recipe.toml` for `mistralai/NemoChonk-Nano-95B-A7B-Preview` paired with the 1.4 GiB EXLR8 Dense overlay (`kindlingai/mistral-5-nano-95b-dense-exlr8`). Benchmarked on official **Tessera v0.8.17**; `recipe.toml` resolution checked on **v0.8.17** and **v0.8.18**; `overlays.json` validated against Kindling `schema 2.1.0` and Tessera `main` (`v0.8.20+`).

Instead of touching the 512 native MXFP4 routed experts, the 1.4 GiB overlay upgrades the 44 dense layers and pairs with MXFP8 dense compute, INT4 G32 LM head, FP8 KV cache, and tuned `sm_121` kernels (zero custom environment variables).

## Quick Start - Recipes 2.0 Overlay (`overlays.json`, Tessera v0.8.20+)

Layers Adapt AI Systems' verified 1x and 2x Spark tuning (`exlr8-dense` default, all 17 `sm_121` kernel knobs, adaptive MTP, and tested KV pins) on top of the official `kindling:mistral-5-nano` base definition:

### 1x NVIDIA DGX Spark (auto-selects `exlr8-dense`, adaptive MTP-4, 3.67M FP8 KV, 8 slots)

```bash
tesserax --recipe kindling:mistral-5-nano --recipe-overlay git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 serve
```

### 2x NVIDIA DGX Spark TP=2 over 200G RoCEv2 (auto-selects `exlr8-dense`, MTP-2, 7.34M FP8 KV, 16 slots)

Set identical placeholders on both hosts (ordered rank 0 then rank 1):

```bash
export PEERS="<rank0_ip>:7340,<rank1_ip>:7340"
export VERBS="rocep1s0f1:3,roceP2p1s0f1:3"

# Start rank 1 (worker host) first, then rank 0 (API host):
tesserax --recipe kindling:mistral-5-nano --recipe-overlay git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 serve --rank 1 --ranks 2 --peers "$PEERS" --verbs "$VERBS"
tesserax --recipe kindling:mistral-5-nano --recipe-overlay git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 serve --rank 0 --ranks 2 --peers "$PEERS" --verbs "$VERBS"
```

## Quick Start - Standalone `recipe.toml` (Tessera v0.8.17 / v0.8.18)

### 1x NVIDIA DGX Spark (auto-selects `gb10x1`: adaptive MTP-4, 3.67M FP8 KV, 8 slots)

```bash
tesserax --recipe git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 serve
```

Or clone and run from a local directory:

```bash
git clone https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe.git
tesserax --recipe ./mistral-5-nano-spark-recipe serve
```

### 2x NVIDIA DGX Spark TP=2 over 200G RoCEv2 (`--profile gb10x2`: MTP-2, 7.34M FP8 KV, 16 slots)

```bash
export PEERS="<rank0_ip>:7340,<rank1_ip>:7340"
export VERBS="rocep1s0f1:3,roceP2p1s0f1:3"

# Start rank 1 (worker host) first, then rank 0 (API host):
tesserax --recipe git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 --profile gb10x2 serve --rank 1 --ranks 2 --peers "$PEERS" --verbs "$VERBS"
tesserax --recipe git+https://github.com/adapt-ai-systems/mistral-5-nano-spark-recipe#c3e8d5d82b91facd06d310b8058d8e2b3449d592 --profile gb10x2 serve --rank 0 --ranks 2 --peers "$PEERS" --verbs "$VERBS"
```

## Measured Results (Official Tessera v0.8.17, Single-Boot Boundary Runs)

| Metric | 1x DGX Spark (`gb10x1`, TP=1, MTP-4) | 2x DGX Spark (`gb10x2`, TP=2, MTP-2) |
|---|---:|---:|
| **Structured Decode (C=1 / 32K cached)** | **114.4** / **123.5** tok/s | **148.9** / **150.0** tok/s |
| **Code / JSON / Prose Decode (C=1)** | **101.9** / **82.2** / **70.2** tok/s | **117.1** / **110.3** / **96.3** tok/s |
| **Structured Concurrency Agg (C=2 / C=4 / C=8)** | **150.9** / **198.9** / **265.4** tok/s | **227.4** / **275.8** / **387.1** tok/s |
| **Cold Uncached Prefill (1K / 32K / 128K)** | **2,818.1** / **3,029.7** / **2,606.7** tok/s | **4,533.3** / **4,302.0** / **3,867.2** tok/s |
| **128K Needle (137,271 tok)** | **PASS** (2,360.0 tok/s) | **PASS** (3,634.4 tok/s) |
| **SparkDash Quality v2 (T=0 default)** | **95.0%** (1,207/1,238 scored, **100% GSM8K**) | **95.0%** (1,210/1,238 scored, 99.5% GSM8K) |
| **SparkDash Tool Eval (69 scenarios)** | **96/100** (0 safety warnings) | **97/100** (0 safety warnings) |
| **BusinessMark Light (6 tasks, C=6, aggregate)** | **96.92%** (5/6 pass, 644 calls, 0 API errors) | **96.34%** (5/6 pass, 673 calls, 0 API errors) |
| **RealMark C=1,2,4 (`reasoning_effort=none`, `thinking_budget=0`)** | **2,187.5 B** | **2,577.1 C+** (0 HTTP errors, 99.5% cache) |
| **Context / KV Pool / Slots** | 1M / 3.67M FP8 KV / 8 slots | 1M / 7.34M FP8 KV / 16 slots |
| **Observed Min Free RAM** | **4.56 GiB** (0.00 GiB swap growth, 0 OOM) | **18.47 GiB** worst-node (0 OOM) |

## Tier Cards

| 1x DGX Spark | 2x DGX Spark |
|---|---|
| ![1x DGX Spark Card](assets/card-1x.png) | ![2x DGX Spark Card](assets/card-2x.png) |

## Notes

- Quality v2 ran under the QualityBench default profile (`T=0, top_p=1, seed=1234`) with 0 API errors (31 length-truncated on 1x, 28 on 2x).
- RealMark caveats: both runs used buffered streaming with 0 HTTP errors; 1x hit the run token-limit stop during the sweep, and 2x C=4 recorded an input/output word-ratio mix exception (2.3204 vs 2.300 target).
- Tested recipe sampling defaults: `T=0.7` (`gb10x1`) and `T=0.6` (`gb10x2`), with `top_p=0.95, top_k=20, min_p=0.15`.
- Text-only LLM release benchmarked on official Tessera v0.8.17.

## Links

- Dense Overlay Weights: https://huggingface.co/kindlingai/mistral-5-nano-95b-dense-exlr8
- Base Weights: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- Tessera v0.8.17: https://github.com/kindlingai/tessera/releases/tag/v0.8.17
- RealMark: https://github.com/kindlingai/realmark

## License

MIT (see [LICENSE](LICENSE)).
