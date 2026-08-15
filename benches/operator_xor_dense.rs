//! 运行命令 1（整组连跑；Simd 排在最后会热机降频、优势被吞掉，慎用）:
//!   cargo bench --features simd --bench operator_xor_dense
//! 运行命令 2（冷机单独跑，能稳定测出 Simd 相对 Slab 约 20% 的优势）:
//!   cargo bench --features simd --bench operator_xor_dense -- Slab
//!   cargo bench --features simd --bench operator_xor_dense -- Simd
//!
//! Layer 1.5: synthetic XOR-dense operator benchmark — focused on xor_2 / xor_3.
//!
//! 设计铁律（前两版失败的教训）：
//!   1. 全部数据留在 CPU 缓存内（符号总数少）；
//!   2. 每次运算的符号要足够大，让内核时间压过每笔运算的记账费
//!      （虚调用、查槽位、分支等固定开销）；
//!   3. 计时区以内核运算为主（插入极少、运算极多）。
//!
//! 本版参数：17 个 16384 字节符号 ≈ 272KB（缓存内），
//! 两路/三路相加各 200 次——每笔运算内核占 260~330ns、记账费占比 <10%，
//! AVX2 版 xor2/xor3 相对 portable 的优势应当可见。

mod support;

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use fountain_engine::traits::DataOperator;
use fountain_engine::types::Operation;
use support::{make_simd, make_slab, make_vec};

/// 插入 `k` 个源符号和 1 个累计槽（数据全在缓存内），
/// 然后执行 `pairs` 次两路相加、`triples` 次三路相加。
fn run_xor_dense(op: &mut dyn DataOperator, t: usize, k: usize, pairs: usize, triples: usize) {
    for i in 0..=k {
        let row: Vec<u8> = (0..t).map(|j| ((i * 7 + j * 13) % 256) as u8).collect();
        op.insert_vector(&row, i);
    }
    for p in 0..pairs {
        op.execute(&Operation::AddTwoToVector {
            s0: p % k,
            s1: (p + 1) % k,
            target_id: k,
        });
    }
    for q in 0..triples {
        op.execute(&Operation::AddThreeToVector {
            s0: q % k,
            s1: (q + 1) % k,
            s2: (q + 2) % k,
            target_id: k,
        });
    }
}

/// XOR 密集：17 个 16384 字节符号 ≈ 272KB，留在缓存内；
/// 每笔运算 16KB，内核时间压过记账费，xor2/xor3 的 AVX2 优势应当显现。
fn bench_operator_xor_dense(c: &mut Criterion) {
    let t = 16384usize;
    let k = 16usize;
    let pairs = 200usize;
    let triples = 200usize;

    let mut group = c.benchmark_group("operator_xor_dense");
    group.sample_size(30);

    for (op_name, factory) in [
        ("Vec", make_vec as fn(usize) -> _),
        ("Slab", make_slab),
        ("Simd", make_simd),
    ] {
        group.bench_function(op_name, |b| {
            b.iter(|| {
                let mut op = factory(t);
                run_xor_dense(
                    op.as_mut(),
                    black_box(t),
                    black_box(k),
                    black_box(pairs),
                    black_box(triples),
                );
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_operator_xor_dense);
criterion_main!(benches);


