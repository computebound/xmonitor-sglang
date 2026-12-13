# xmonitor-sglang

SGLang plugin that taps post-layer hidden states (`hidden_states + residual`) and scores [xmonitor](https://github.com/computebound/xmonitor) `.pt` classifier packs during generation.

Keeps CUDA Graphs and RadixCache enabled without modifying `site-packages/sglang`. Scores are returned in `/v1/chat/completions` as `x_monitor` (non-streaming) and as SSE frames every `N` tokens plus a final frame before `data: [DONE]`.

## Install

Install into your existing SGLang environment:

```bash
pip install --no-deps \
  git+https://github.com/computebound/xmonitor.git \
  git+https://github.com/computebound/xmonitor-sglang.git
```

## Usage

```bash
xmonitor-sglang status

# Run one or more monitors across arbitrary layer subsets:
xmonitor-sglang serve \
  --model-path Qwen/Qwen3.8-27B \
  --attention-backend triton \
  --xmonitor bank=./bank.pt \
  --xmonitor gru=./my_gru.py:MyGRUMonitor@./gru_weights.pt \
  --xmonitor-stream-interval 16 \
  --port 30000
```

## Implementation

- Registers through `sglang.srt.plugins` (and `sitecustomize` autoload via `xmonitor-sglang serve`).
- Copies tapped layer outputs into a pre-allocated static GPU buffer on TP rank 0 inside CUDA Graphs, then runs `MultiProbeBank` outside the graph.
- Syncs `origin_input_ids`, `prefix_len`, aborts, and `flush_cache()` with `MultiProbeBank`'s prefix-anchor LRU cache so cold and warm RadixCache hits match (`0.0000` diff on 4B/27B tests).

In 3-block sustained `c=8` benchmarks on `Qwen3.8-27B` BF16 (`sglang 0.5.9`, CUDA Graphs + RadixCache on, NVIDIA GB10, [xmonitor-bench](https://github.com/computebound/xmonitor-bench)): `31.24` (32 probes) and `31.18` (128 probes) vs. `32.05 tok/s` stock (`-2.5%` to `-2.7%`, `0.30–0.41 ms` readout, `0.0` RadixCache drift).

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
