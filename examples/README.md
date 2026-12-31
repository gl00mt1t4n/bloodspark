# Examples (`examples/`)

Self-contained runnable programs built strictly against the flat `bloodspark.*` public API (zero Python, zero C/FFI).

| File | What It Demonstrates | Run Command |
| :--- | :--- | :--- |
| [`regression.blood`](./regression.blood) | Multivariate linear recovery (`MSE -> 8.9e-13`), nonlinear `1→32→32→1` SiLU sine MLP, tape-free `linear_eval`, `@budget(max_heap_allocs: 0)` per step, bit-exact `SeededRandom` replay | `blood run bloodspark_examples.regression.main --release` |
| [`mnist.blood`](./mnist.blood) | Pure-Blood raw IDX binary parser (`needs { std.sys.Fs }`), 5-epoch `784→128→10` ReLU MLP (`97.26%` held-out accuracy in `5.21 s` at `--opt 3 --lto full`), `0` heap allocs/step, SHA-256 `BSPK` save/reload verification, ASCII digit preview | `./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release` |
| [`vit_mnist.blood`](./vit_mnist.blood) | Pure-Blood Vision Transformer (`28×28 → 16×49` `7×7` patches, learned `[CLS]` + `pos_embed`, 2 Pre-Norm `TransformerBlock`s `D=64, H=4, MLP=128`, `AdamW` with `no_decay` + `clip_grad_norm(1.0)`), reuses `mnist.blood` IDX loader. `97.31%` held-out accuracy (`9731/10000`) in `119.49 s` at `--release` (1 CPU thread), `50.52 MB` auto-warmed arena, `0` heap allocs/step, bit-exact `BSPK` reload | `./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.vit_mnist.main --release` |
| [`fetch_mnist.sh`](./fetch_mnist.sh) | Zero-Python `curl` + `gzip` downloader for the 4 canonical MNIST IDX files into `data/mnist/` | `./examples/fetch_mnist.sh data/mnist` |
| [`examples_tests.blood`](./examples_tests.blood) | Offline error-path tests for IDX decoding, regression deterministic replay, MNIST `train → save BSPK → reload → resume`, and ViT patchify + 3-step `0`-alloc training + `BSPK` bit-exact reload | `blood test --release` |
