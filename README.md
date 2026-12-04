# `xmonitor-sglang` — Zero-Edit Residual-Stream Observation Plugin for SGLang

Out-of-tree **SGLang** plugin (`sglang.srt.plugins`) for reading post-layer residual activations and running **any** portable [`xmonitor`](https://github.com/kedarkolluri/xmonitor) classifier, router, or monitor pack live inside unpatched SGLang — with **CUDA Graphs** and **RadixCache** ON and zero edits to `site-packages/sglang`.

## Reference Stress Tests (NVIDIA GB10)

- **`Qwen3.8-27B` (unpatched SGLang `0.5.9`, 34-classifier reference pack, CUDA Graphs + RadixCache ON, `c=8`)**: **`30.70` vs `31.88 tok/s` stock (`+3.70%` overhead, `0.55–0.59 ms` readout, `0.0000` cold-vs-warm RadixCache drift)**.
- **`Qwen3-4B` (500 simultaneous classifiers, CUDA Graphs ON)**: `96.20` vs `108.30 tok/s` stock, `pearson_r = 1.0`, `0.0000` diff vs eager.

## Quickstart

```bash
# Install into your existing SGLang environment (zero version conflicts)
pip install --no-deps -e ../xmonitor
pip install --no-deps -e .

xmonitor-sglang status

xmonitor-sglang serve \
  --model-path Qwen/Qwen3.8-27B \
  --attention-backend triton \
  --xmonitor-checkpoint ./open_probe_pack_qwen3_8_27b.pt \
  --xmonitor-layers 15,31,39,47,63 \
  --xmonitor-stream-interval 16 \
  --port 30000
```

```bash
pytest tests -v
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
