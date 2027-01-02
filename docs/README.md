# BloodSpark Documentation

> [!NOTE]
> BloodSpark is **pre-`1.0` experimental software** under active development. Do not use it in production applications.

## Using BloodSpark

| Guide | What You'll Find |
| :--- | :--- |
| [**Getting Started**](./getting-started.md) | Installation, core mental model (`StoragePool`, `Tensor`, `Tape`, `GradStore`), capabilities, and a complete zero-allocation training loop |
| [**API Reference**](./api-reference.md) | Task-grouped cheat sheet of the flat `bloodspark.*` root API (`lib.blood`) |
| [**Examples**](../examples/README.md) | Runnable pure-Blood programs (linear/nonlinear regression, 5-epoch MNIST MLP, ViT on MNIST, Tiny Char GPT, `BSPK` checkpoints) |
| [**PyTorch Coverage Ledger**](./COVERAGE.md) | CI-verified matrix of every op (`SHIPPED` / `PARTIAL` / `DEFERRED`) and exact differences from PyTorch |
| [**Roadmap & Limitations**](./roadmap.md) | Shipped `v0.2.0` surface, remaining `1T` kernel gaps, and planned milestones (`v0.3`–`v0.4`) |

## Architecture & Contributing

| Guide | What You'll Find |
| :--- | :--- |
| [**Engineering Handbook**](./handbook/README.md) | Repository map, invariants, change playbook, governance, and engineering log |
| [**Architecture Overview**](./handbook/ARCHITECTURE.md) | Subsystem boundaries, memory/autograd dataflow, and hard invariants |
| [**Architecture Decision Records**](./adr/README.md) | Rationale behind major design choices (`0001`–`0005`) |
| [**Benchmarks**](../benchmarks/README.md) | Reproducible `1T` and end-to-end benchmarks vs. C, Rust, `candle`, NumPy, and PyTorch |
| [**Contributing**](../CONTRIBUTING.md) | Prerequisites, PR checklist, and release verification commands |
