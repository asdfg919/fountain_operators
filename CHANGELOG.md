# Changelog

All notable changes to the [`fountain_operators`](https://github.com/shhyang/fountain_operators) library are documented here.

## [Unreleased]

### Added

- Fused portable/AVX2/NEON `xor_2_inplace` and `xor_3_inplace` kernels with slab dispatch (`247877b`).
- Cached GF(256) shuffle tables, dedicated SIMD alpha multiplication, and 8-byte XOR tail handling.
- Combined SIMD optimization benchmark, 256-byte GF(256) operator replay, and stronger trace/boundary comparisons.

### Changed

- GF kernels now identify their backend and accept optional precomputed multiplication tables.
- Benchmark and test documentation now uses the actual Cargo targets and features.

### Validation

- Portable and AVX2 paths pass release tests on the current x86 host; NEON still requires real ARM validation.
- Focused measurements show a clear dedicated-alpha gain; cached tables mainly help short vectors. Whole-scheme gain remains workload-dependent.

## [1.1.0] - 2026-07-17

### Changed

- **`fountain_engine` dependency** bumped to **2.0.0** (SystemSolver-based engine).
- **Dev-dependencies** `fountain_utility` / `fountain_scheme` bumped to **2.0.0**.

### Added

- **`Operation::EnsureZeroOne` support** in `SlabDataOperator`, operator testing live-set tracking, JSON trace mapping (serialized as `EnsureZero` with a single id), and trace replay id collection.

### Notes

- Distributed via [GitHub](https://github.com/shhyang/fountain_operators) only (not crates.io). This major tracks the engine / utility / scheme 2.x cutover.
- Monorepo-only GF(256) shuffle-LUT kernel work is not part of this release.

## [1.0.0] - 2026-06-10

### Added

Initial release for [`fountain_engine`](https://github.com/shhyang/fountain_engine) **1.3+** (distributed via [GitHub](https://github.com/shhyang/fountain_operators), not crates.io).

- **`gf_kernels`** — portable GF(256) block XOR / multiply; optional **AVX2** (x86_64) and **NEON** (aarch64) via `simd` feature (`select_kernel()`, `default_kernel()`).
- **`SlabDataOperator`** / **`SlabStorage`** — slab-allocated in-memory `DataOperator` matching `VecDataOperater` semantics.
- **`SimdDataOperator`** — slab operator with runtime kernel dispatch (`simd` feature).
- **`tooling` feature** (default):
  - `replay` — replay delayed-encoder operation logs.
  - `operator_testing` — differential testing against a reference operator.
  - `scheme_operator_testing` — on-the-fly and delayed scheme roundtrip helpers.
  - `trace_format` — JSON trace capture for benchmarks.
  - `bench_report` — median / throughput helpers for JSONL reports.

### Dependencies

- Requires `fountain_engine` **1.3.1** (published legacy solver API).

### Packaging

- Library `src/` and integration **tests** ship from the GitHub repo (`autobenches` / `autoexamples` disabled so repo-local Criterion targets are not part of the default library build).
- Criterion **benches**, **examples** (`capture_traces`, `operators_benchmark`), and `bench_data/` remain in the [GitHub repo](https://github.com/shhyang/fountain_operators) for local development (use monorepo or standalone repo with `bench` feature when added).

### Notes

- Used as an optional **dev-dependency** by `fountain_raptor_q` / `fountain_raptor_10` performance examples (`SlabDataOperator`, `SimdDataOperator`).
