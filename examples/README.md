# Examples (`examples/`)

Self-contained runnable programs built strictly against the flat `bloodspark.*` public API (zero Python, zero C/FFI).

Setup, from a fresh checkout (requires [Blood `0.0.23`](https://blood-lang.org) and Clang 16+):

```sh
git clone https://github.com/gl00mt1t4n/bloodspark && cd bloodspark
```

Every example runs with `--release`; the MNIST-based ones download their data first with the `fetch_*.sh` scripts below.

| File | What It Demonstrates | Run Command |
| :--- | :--- | :--- |
| [`regression.blood`](./regression.blood) | Multivariate linear recovery (`MSE -> 8.9e-13`), nonlinear `1→32→32→1` SiLU sine MLP, tape-free `linear_eval`, `@budget(max_heap_allocs: 0)` per step, bit-exact `SeededRandom` replay | `blood run bloodspark_examples.regression.main --release` |
| [`mnist.blood`](./mnist.blood) | Pure-Blood raw IDX binary parser (`needs { std.sys.Fs }`), 5-epoch `784→128→10` ReLU MLP (`97.26%` held-out accuracy in `5.21 s` at `--opt 3 --lto full`), `0` heap allocs/step, SHA-256 `BSPK` save/reload verification, ASCII digit preview | `./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release` |
| [`vit_mnist.blood`](./vit_mnist.blood) | Pure-Blood Vision Transformer (`28×28 → 16×49` `7×7` patches, learned `[CLS]` + `pos_embed`, 2 Pre-Norm `TransformerBlock`s `D=64, H=4, MLP=128`, `AdamW` with `no_decay` + `clip_grad_norm(1.0)`), reuses `mnist.blood` IDX loader. `97.31%` held-out accuracy (`9731/10000`) in `119.49 s` at `--release` (1 CPU thread), `50.52 MB` auto-warmed arena, `0` heap allocs/step, bit-exact `BSPK` reload | `./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.vit_mnist.main --release` |
| [`tiny_gpt.blood`](./tiny_gpt.blood) | Pure-Blood Tiny Char GPT (sorted byte/char `CharVocab`, `tok_emb` + `pos_emb`, 2 Pre-Norm `RMSNorm` `TransformerBlock`s `T=64, D=64, H=4, MLP=128`, `causal_mask_f32`, `lm_head`, `AdamW` + `clip_grad_norm(1.0)`, `sample_logits` autoregressive generation), `600` steps in `27.45 s` on 1 CPU thread (native), `train_loss=1.888`, `val_loss=2.022`, `97.59 MB` auto-warmed arena, `0` heap allocs/step under `@budget(max_heap_allocs: 0)`, `312 KB` SHA-256 `BSPK` reload verified bit-exact (`exact_hash=true`, full-logits 64-bit FNV-1a checksum) and character-identical 200-char generation (`exact_text=true`) | `./examples/fetch_shakespeare.sh data/shakespeare && blood run bloodspark_examples.tiny_gpt.main --release` |
| [`fetch_mnist.sh`](./fetch_mnist.sh) | Zero-Python `curl` + `gzip` downloader for the 4 canonical MNIST IDX files into `data/mnist/` | `./examples/fetch_mnist.sh data/mnist` |
| [`fetch_shakespeare.sh`](./fetch_shakespeare.sh) | Zero-Python `curl` downloader for Tiny Shakespeare (`input.txt`) into `data/shakespeare/` | `./examples/fetch_shakespeare.sh data/shakespeare` |
| [`examples_tests.blood`](./examples_tests.blood) | Offline error-path tests for IDX decoding, regression deterministic replay, MNIST `train → save BSPK → reload → resume`, ViT patchify + 3-step `0`-alloc training + `BSPK` bit-exact reload, and Tiny GPT char vocab round-trip + 3-step `0`-alloc training + `BSPK` reload + deterministic generation | `blood test --release` |
