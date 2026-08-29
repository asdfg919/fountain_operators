//! Micro-benchmarks for GF kernels (Layer 1 primitives). Optional `compare-refs` throughput.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use fountain_engine::algebra::finite_field::GF256;
use fountain_operators::{default_kernel, select_kernel, GfBlockKernel};

fn bench_kernel_xor(c: &mut Criterion) {
    let len = 16_384usize;
    let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let mut dst = vec![0u8; len];

    let mut group = c.benchmark_group("kernel_xor");
    for (name, kernel) in [
        ("portable", default_kernel() as &dyn GfBlockKernel),
        ("selected", select_kernel()),
    ] {
        group.bench_with_input(BenchmarkId::new(name, len), &src, |b, src| {
            b.iter(|| {
                dst.copy_from_slice(&vec![0u8; len]);
                kernel.xor_inplace(black_box(&mut dst), black_box(src));
            });
        });
    }
    group.finish();
}

//增加xor2的测试
fn bench_kernel_xor2(c: &mut Criterion) {
    let len = 16_384usize;
    let a: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let b: Vec<u8> = (0..len).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0u8; len];

    let mut group = c.benchmark_group("kernel_xor2");
    for (name, kernel) in [
        ("portable", default_kernel() as &dyn GfBlockKernel),
        ("selected", select_kernel()),
    ] {
        group.bench_with_input(BenchmarkId::new(name, len), &a, |bench, a| {
            bench.iter(|| {
                dst.copy_from_slice(&vec![0u8; len]);
                kernel.xor_2_inplace(black_box(&mut dst), black_box(&a), black_box(&b));
            });
        });
    }
    group.finish();
}

fn bench_kernel_mul_add(c: &mut Criterion) {
    let len = 16_384usize;
    let gf = GF256::new_with_primitive_polynomial(0x11D);
    let src: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let mut dst = vec![1u8; len];
    let scalar = 0xA7u8;

    let mut group = c.benchmark_group("kernel_mul_add");
    for (name, kernel) in [
        ("portable", default_kernel() as &dyn GfBlockKernel),
        ("selected", select_kernel()),
    ] {
        group.bench_with_input(BenchmarkId::new(name, len), &src, |b, src| {
            b.iter(|| {
                dst.copy_from_slice(&vec![1u8; len]);
                kernel.mul_add_inplace(
                    black_box(&gf),
                    black_box(&mut dst),
                    black_box(src),
                    scalar,
                    None,
                );
            });
        });
    }
    group.finish();
}

/// 新口径：同一引擎下"两趟 xor"vs"一趟 xor2"，衡量趟数合并的真实收益。
/// 缓冲区只分配一次，循环内不产生内存分配噪声。
fn bench_kernel_xor2_vs_two_xor(c: &mut Criterion) {
    let len = 16_384usize;
    let a: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let b: Vec<u8> = (0..len).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0u8; len];

    let mut group = c.benchmark_group("kernel_xor2_vs_two_xor");
    for (name, kernel) in [
        ("portable", default_kernel() as &dyn GfBlockKernel),
        ("selected", select_kernel()),
    ] {
        group.bench_function(BenchmarkId::new("two_xor", name), |bench| {
            bench.iter(|| {
                dst.fill(0);
                kernel.xor_inplace(black_box(&mut dst), black_box(&a));
                kernel.xor_inplace(black_box(&mut dst), black_box(&b));
            });
        });
        group.bench_function(BenchmarkId::new("one_xor2", name), |bench| {
            bench.iter(|| {
                dst.fill(0);
                kernel.xor_2_inplace(black_box(&mut dst), black_box(&a), black_box(&b));
            });
        });
    }
    group.finish();
}

/// 大块数据（1 MiB，超出 L2 缓存）下 portable vs selected 的单趟对比：
/// 排除每轮分配噪声，且工作集更大，更能体现 AVX2 的指令数优势。
fn bench_kernel_xor_large(c: &mut Criterion) {
    const LEN: usize = 1 << 20; // 1 MiB
    let a: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
    let b: Vec<u8> = (0..LEN).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0u8; LEN];

    let mut group = c.benchmark_group("kernel_xor_large");
    for (name, kernel) in [
        ("portable", default_kernel() as &dyn GfBlockKernel),
        ("selected", select_kernel()),
    ] {
        group.bench_function(BenchmarkId::new("xor", name), |bench| {
            bench.iter(|| {
                kernel.xor_inplace(black_box(&mut dst), black_box(&a));
                black_box(&dst);
            });
        });
        group.bench_function(BenchmarkId::new("xor2", name), |bench| {
            bench.iter(|| {
                kernel.xor_2_inplace(black_box(&mut dst), black_box(&a), black_box(&b));
                black_box(&dst);
            });
        });
    }
    group.finish();
}

#[cfg(feature = "compare-refs")]
fn bench_compare_raptorq_xor(c: &mut Criterion) {
    // Throughput-only comparison; requires `ref/raptorq` checkout (see ref/README.md).
    use raptorq_ref::octets::Octets;

    let len = 16_384usize;
    let a: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let b: Vec<u8> = (1..=len).map(|i| (i % 253) as u8).collect();

    let mut group = c.benchmark_group("compare_refs_xor");
    group.bench_function("fountain_operators_portable", |bench| {
        let kernel = default_kernel();
        let mut dst = vec![0u8; len];
        bench.iter(|| {
            dst.copy_from_slice(&a);
            kernel.xor_inplace(black_box(&mut dst), black_box(&b));
        });
    });
    group.bench_function("raptorq_octets_add_assign", |bench| {
        bench.iter(|| {
            let mut oct_a = Octets::new(a.clone());
            let oct_b = Octets::new(b.clone());
            oct_a.add_assign(black_box(&oct_b));
            black_box(oct_a);
        });
    });
    group.finish();
}

#[cfg(not(feature = "compare-refs"))]
fn bench_compare_raptorq_xor(_c: &mut Criterion) {}

criterion_group!(
    kernels,
    bench_kernel_xor,
    bench_kernel_xor2,  //增加xor2的测试
    bench_kernel_mul_add,
    bench_kernel_xor2_vs_two_xor, //新口径：趟数合并收益
    bench_kernel_xor_large,       //大块数据对比
    bench_compare_raptorq_xor
);
criterion_main!(kernels);
