# fountain_operators

High-performance [`DataOperator`](https://docs.rs/fountain_engine/latest/fountain_engine/traits/trait.DataOperator.html) implementations for the Fountain Engine.

**Default build:** portable scalar kernels only (`SlabDataOperator` + `default_kernel()`). SIMD (AVX2 / NEON) and `SimdDataOperator` require `--features simd`.

## Status

| Phase | Component | Status |
|-------|-----------|--------|
| 1 | `gf_kernels` (portable), `replay`, `operator_testing` | **Done** |
| 2 | `SlabStorage`, `SlabDataOperator` | **Done** |
| 2b | Scheme roundtrip + delayed replay tests | **Done** |
| 3a | `SimdDataOperator`, AVX2 `gf_kernels` (`simd` feature) | **Done** |
| 3b | NEON `gf_kernels` on aarch64/arm (`simd` feature) | **Implemented; ARM validation pending** |
| 4 | Traces, Criterion benches, JSONL report | **Done** |
| 5 | Agent skill, doc polish | **Done** |

See the [GitHub repository](https://github.com/shhyang/fountain_operators) for development notes and local benches.

Current SIMD work includes fused `xor_2_inplace` / `xor_3_inplace`, 8-byte XOR tails,
cached GF(256) shuffle tables, and dedicated AVX2/NEON `mul_alpha_inplace`. AVX2 has
direct correctness and performance coverage; NEON still needs real ARM compilation and execution.

## Dependency

Requires **`fountain_engine` 2.0** (Git distribution only):

```toml
[dependencies]
fountain_engine = "2.0.0"
fountain_operators = { git = "https://github.com/shhyang/fountain_operators", features = ["simd"] }
```

## Usage

```rust
use fountain_engine::traits::DataOperator;
use fountain_operators::{replay_operations, default_kernel, GfBlockKernel, SlabDataOperator};

// Replay a delayed encoder operation log
replay_operations(&mut my_operator, &ops);

// Portable GF(256) kernels (used by slab/SIMD operators)
let kernel = default_kernel();
let gf = fountain_engine::algebra::finite_field::GF256::new_with_primitive_polynomial(0x11D);
let mut dst = vec![1u8, 2, 3];
kernel.xor_inplace(&mut dst, &[4, 5, 6]);
```

## Testing

```bash
cargo test --offline --release
cargo test --offline --features simd --release
```

Differential tests compare `SlabDataOperator` / `SimdDataOperator` against `VecDataOperater` on the same random operation stream (GF2 and GF256).

## Benchmarks (phase 4)

```bash
# Regenerate committed traces
cargo run --offline --example capture_traces --release

# Kernel and dense-XOR microbenchmarks
cargo bench --offline --features simd --bench kernel_micro
cargo bench --offline --features simd --bench operator_xor_dense -- Slab
cargo bench --offline --features simd --bench operator_xor_dense -- Simd

# GF(256) shuffle-table cache and dedicated-alpha measurements
cargo bench --offline --features simd --bench simd_optimizations

# GF(256), 256-byte whole-operator replay; run Slab and SIMD separately
cargo bench --offline --features simd --bench operator_replay -- "Slab/hdpc_gf256_t256"
cargo bench --offline --features simd --bench operator_replay -- "Simd/hdpc_gf256_t256"

# Scheme-level encode/decode benchmark
cargo bench --offline --features simd --bench e2e_encode_decode

# JSONL report (Layer 2: replay_wall_ms + e2e_wall_ms)
cargo run --offline --features simd --example operators_benchmark --release

# Full local workflow
bash ./scripts/compare_operators.sh
```

Traces live in `bench_data/traces/`. Layer 1 replays **encoder** ops (precoding + encoding) from the delayed `Encoder::new` log.

### Shuffle-table cache benchmark snapshot (2026-08-28)

Command:

```bash
cargo bench --offline --features simd --bench simd_optimizations
```

Environment: Windows, AVX2 selected, `Intel64 Family 6 Model 183 Stepping 1`, 28 logical processors,
`rustc 1.96.0`; working tree based on commit `247877b`. The benchmark pins its thread to Windows
CPU-affinity mask `0x4`, reuses the same destination allocation for both paths, and collects 50 paired
ABBA/BAAB samples with each timed block running for at least 5 ms.

| Operation | Bytes | Iterations/block | Uncached ns | Cached ns | Saved ns | Gain | Gain IQR |
|-----------|------:|-----------------:|------------:|----------:|---------:|-----:|---------:|
| `mul_add` | 32 | 524288 | 12.103 | 11.083 | 1.020 | 8.43% | 2.53% |
| `mul_add` | 256 | 262144 | 16.944 | 16.565 | 0.379 | 2.24% | 2.35% |
| `mul_add` | 4096 | 65536 | 104.473 | 103.710 | 0.764 | 0.73% | 1.99% |
| `mul_add` | 16384 | 16384 | 383.905 | 386.230 | -2.325 | -0.61% | 4.38% |
| `mul_scalar` | 32 | 1048576 | 7.962 | 7.135 | 0.827 | 10.39% | 2.89% |
| `mul_scalar` | 256 | 524288 | 11.642 | 11.705 | -0.062 | -0.54% | 2.63% |
| `mul_scalar` | 4096 | 65536 | 84.072 | 82.221 | 1.852 | 2.20% | 5.68% |
| `mul_scalar` | 16384 | 16384 | 316.386 | 317.250 | -0.864 | -0.27% | 3.68% |

Positive gain means the precomputed table was faster. Gain smaller than its IQR should be treated as
measurement noise rather than a confirmed speedup. On this machine the cache has a clear benefit for
32-byte operations; its percentage impact becomes small as the vector length grows.

The same benchmark also checks the dedicated AVX2 alpha path against
`mul_scalar_inplace(gf.primitive_element())`; this is a focused kernel comparison, not a
claim about whole-scheme speed.

## Features

- *(default)* — portable `gf_kernels`, `SlabDataOperator`, tooling helpers; **no SIMD**
- `simd` — `select_kernel()`: **AVX2** on x86_64 (Haswell+), **NEON** on aarch64/arm; enables `SimdDataOperator`
- Benchmarks are selected with `--bench`; no separate benchmark feature is required.

### SIMD platform support (`--features simd`)

| Target | Runtime feature | Kernel |
|--------|-----------------|--------|
| `x86_64` / `x86` | AVX2 | 32-byte AVX2 XOR / nibble-mul |
| `aarch64` / `arm` | NEON | 16-byte NEON XOR / `vqtbl1q` mul |
| Other / feature off | — | Portable scalar |

LUTs are built from session [`GF256`](fountain_engine) (`mul_lookup`), not raptorq `Octet` tables.
`default_kernel()` is always portable; `SimdDataOperator` uses `select_kernel()`.

## End-to-end examples (Raptor crates)

The published Raptor scheme crates ship **performance examples** that exercise `SlabDataOperator` and `SimdDataOperator` alongside `fountain_utility::VecDataOperater`. They use [`real_symbol_benchmark`](https://docs.rs/fountain_utility/latest/fountain_utility/) to compare on-the-fly vs deferred encode/decode wall times at realistic symbol sizes.

Add this crate as a **dev-dependency** (Git; not on Crates.io):

```toml
[dev-dependencies]
fountain_operators = { git = "https://github.com/shhyang/fountain_operators", features = ["simd"] }
```

Then run from a checkout of the Raptor crate:

| Example | Crate | What it benchmarks |
|---------|-------|-------------------|
| [`raptor_q_performance`](https://github.com/wutongabc/fountain_raptor_q/blob/main/examples/raptor_q_performance.rs) | [`fountain_raptor_q`](https://github.com/wutongabc/fountain_raptor_q) | RFC 6330 RaptorQ; padded codec @ K = 5008; symbol sizes 128 and 1500 |
| [`raptor_10_performance`](https://github.com/wutongabc/fountain_raptor_10/blob/main/examples/raptor_10_performance.rs) | [`fountain_raptor_10`](https://github.com/wutongabc/fountain_raptor_10) | RFC 5053 Raptor-10; systematic codec @ k = 5000; symbol sizes 128 and 1500 |

```bash
# RaptorQ (clone fountain_raptor_q, then from its root)
cargo run --example raptor_q_performance --release

# Raptor-10 (clone fountain_raptor_10, then from its root)
cargo run --example raptor_10_performance --release
```

Each example builds operator factories for `VecDataOperater`, `SlabDataOperator`, and `SimdDataOperator`, then prints a comparison table via `print_real_symbol_benchmark_table`. See the example sources for `OperatorFactory` wiring and `RealSymbolBenchConfig` setup.

**Note:** These crates depend on `fountain_engine` **2.0+**, `fountain_utility` **2.0+**, and the matching scheme crate on Crates.io. The operators crate remains **experimental**; API may change.

## License

MIT
