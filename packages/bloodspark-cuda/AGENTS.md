# bloodspark-cuda — agent rules

1. This is a standalone GPU package. Core `bloodspark` stays 100% pure Blood: zero FFI, zero C.
2. Build on the A100 VM with `LIBRARY_PATH=/usr/local/cuda/lib64 blood build <entry>`. Blood 0.0.23 rejects `/usr/local/cuda*` in `package.blood` `ld_flags`/`lib_dirs`. Runtime needs no `LD_LIBRARY_PATH`.
3. Zero `std.Unsafe`: `blood#3764` forbids it in external packages. Use opaque `u64` GPU handles, `mut out: u64` out-params, and `@ptr [T]` / `@ptr mut [T]` for host slices.
4. In Blood 0.0.23, `main()` cannot list `extern service`s in `needs`. Wrap the body in `provide { ... }`. Never name a parameter `self` (reserved keyword).
5. Mark every owning GPU resource (`GpuContext`, `GpuPool`, `CublasHandle`, `CudaEvent`) as `"affine"` in `packages/bloodspark-cuda/blood-lint.json`.
6. Before `cuMemcpyHtoD`/`cuMemcpyDtoH`, validate `slice.len() * elem_bytes <= gpu_buf.bytes`. Keep DMA copies synchronous unless host buffers stay alive until `cuStreamSynchronize`.
7. VM `rsync` hygiene: always pass `--exclude '.blood/'` and `-o ForwardAgent=no -o ForwardX11=no -o IdentitiesOnly=yes`. Keep ephemeral SSH keys out of the repo (never commit or copy them into tracked paths), `chmod 600` them, and delete them immediately after use.
