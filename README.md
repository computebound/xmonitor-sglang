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

# Run one or many independent monitors (different architectures & layers — engine taps the union once):
xmonitor-sglang serve \
  --model-path Qwen/Qwen3.8-27B \
  --attention-backend triton \
  --xmonitor safety=./bank.pt \
  --xmonitor persona=./persona_dist.pt \
  --xmonitor gru=./my_gru.py:MyGRUMonitor@./gru_weights.pt \
  --xmonitor-stream-interval 16 \
  --port 30000
```

## Implementation

- Registers through `sglang.srt.plugins` (and `sitecustomize` autoload via `xmonitor-sglang serve`).
- Copies tapped layer outputs into a pre-allocated static GPU buffer on TP rank 0 inside CUDA Graphs, then runs `MultiProbeBank` outside the graph.
- Syncs `origin_input_ids`, `prefix_len`, aborts, and `flush_cache()` with `MultiProbeBank`'s prefix-anchor LRU cache so cold and warm RadixCache hits match (`0.0000` diff on 4B/27B tests).

On `Qwen3.8-27B` with 34 classifiers active (`c=8`, CUDA Graphs ON, NVIDIA GB10): `30.70` vs `31.88 tok/s` stock (`+3.70%`), `0.55–0.59 ms` readout.

## Tests

```bash
pytest tests -v
```

## License

Apache-2.0
