//! Alpha measurement used by the combined `simd_optimizations` benchmark.

use std::hint::black_box;
use std::time::{Duration, Instant};

use fountain_engine::algebra::finite_field::GF256;
use fountain_operators::{GfBlockKernel, KernelKind, select_kernel, selected_kernel_kind};

const SAMPLES: usize = 100;
const MIN_BLOCK_TIME: Duration = Duration::from_millis(5);

#[cfg(windows)]
mod affinity {
    use std::ffi::c_void;

    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_affinity_mask: *mut usize,
            system_affinity_mask: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(thread: *mut c_void, affinity_mask: usize) -> usize;
    }

    pub struct Guard {
        thread: *mut c_void,
        previous_mask: usize,
        pub processor_mask: usize,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe {
                SetThreadAffinityMask(self.thread, self.previous_mask);
            }
        }
    }

    pub fn pin_current_thread() -> Option<Guard> {
        unsafe {
            let process = GetCurrentProcess();
            let thread = GetCurrentThread();
            let mut process_mask = 0usize;
            let mut system_mask = 0usize;
            if GetProcessAffinityMask(process, &mut process_mask, &mut system_mask) == 0
                || process_mask == 0
            {
                return None;
            }
            let mut candidates = process_mask;
            for _ in 0..2 {
                let without_lowest = candidates & (candidates - 1);
                if without_lowest == 0 {
                    break;
                }
                candidates = without_lowest;
            }
            let processor_mask = candidates & candidates.wrapping_neg();
            let previous_mask = SetThreadAffinityMask(thread, processor_mask);
            (previous_mask != 0).then_some(Guard {
                thread,
                previous_mask,
                processor_mask,
            })
        }
    }
}

#[derive(Clone, Copy)]
enum Path {
    MulScalarAlpha,
    MulAlpha,
}

fn build_alpha_tables(gf: &GF256) -> ([u8; 32], [u8; 32]) {
    let alpha = gf.primitive_element();
    let mut low = [0u8; 32];
    let mut high = [0u8; 32];
    for nibble in 0..16 {
        let low_value = gf.mul_lookup(alpha, nibble as u8);
        let high_value = gf.mul_lookup(alpha, (nibble as u8) << 4);
        low[nibble] = low_value;
        low[nibble + 16] = low_value;
        high[nibble] = high_value;
        high[nibble + 16] = high_value;
    }
    (low, high)
}

fn verify_correctness(kernel: &dyn GfBlockKernel, gf: &GF256, tables: (&[u8; 32], &[u8; 32])) {
    for len in [0usize, 1, 15, 16, 31, 32, 33, 63, 64, 65, 255, 256, 257] {
        let input: Vec<u8> = (0..len).map(|i| (i & 0xff) as u8).collect();
        let expected: Vec<u8> = input.iter().map(|&value| gf.mul_alpha(value)).collect();
        let mut mul_scalar_alpha = input.clone();
        let mut mul_alpha = input;

        kernel.mul_scalar_inplace(
            gf,
            &mut mul_scalar_alpha,
            gf.primitive_element(),
            Some(tables),
        );
        kernel.mul_alpha_inplace(gf, &mut mul_alpha, Some(tables));

        assert_eq!(
            mul_scalar_alpha, expected,
            "mul_scalar_inplace(alpha) differs at len={len}"
        );
        assert_eq!(
            mul_alpha, expected,
            "mul_alpha_inplace differs at len={len}"
        );
    }
}

#[inline(never)]
fn run_block(
    path: Path,
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    dst: &mut [u8],
    tables: (&[u8; 32], &[u8; 32]),
    iterations: u64,
) -> Duration {
    let start = Instant::now();
    for _ in 0..iterations {
        match path {
            Path::MulScalarAlpha => kernel.mul_scalar_inplace(
                black_box(gf),
                black_box(dst),
                black_box(gf.primitive_element()),
                Some(tables),
            ),
            Path::MulAlpha => kernel.mul_alpha_inplace(black_box(gf), black_box(dst), Some(tables)),
        }
        black_box(&*dst);
    }
    start.elapsed()
}

fn iterations_for_block(
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    len: usize,
    tables: (&[u8; 32], &[u8; 32]),
) -> u64 {
    let mut dst = (0..len).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let mut iterations = 1u64;
    loop {
        let mul_scalar_alpha_time = run_block(
            Path::MulScalarAlpha,
            kernel,
            gf,
            &mut dst,
            tables,
            iterations,
        );
        let mul_alpha_time = run_block(Path::MulAlpha, kernel, gf, &mut dst, tables, iterations);
        if mul_scalar_alpha_time >= MIN_BLOCK_TIME && mul_alpha_time >= MIN_BLOCK_TIME {
            return iterations;
        }
        iterations = iterations.checked_mul(2).expect("iteration count overflow");
    }
}

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let position = fraction * (values.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        values[lower]
    } else {
        let weight = position - lower as f64;
        values[lower] * (1.0 - weight) + values[upper] * weight
    }
}

fn measure(
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    len: usize,
    tables: (&[u8; 32], &[u8; 32]),
) -> (u64, f64, f64, f64, f64) {
    let iterations = iterations_for_block(kernel, gf, len, tables);
    let mut dst = (0..len).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let mut mul_scalar_alpha_samples = Vec::with_capacity(SAMPLES);
    let mut mul_alpha_samples = Vec::with_capacity(SAMPLES);
    let mut gain_samples = Vec::with_capacity(SAMPLES);

    for sample in 0..SAMPLES {
        let (mul_scalar_first, mul_alpha_first, mul_alpha_second, mul_scalar_second) =
            if sample % 2 == 0 {
                let mul_scalar_first = run_block(
                    Path::MulScalarAlpha,
                    kernel,
                    gf,
                    &mut dst,
                    tables,
                    iterations,
                );
                let mul_alpha_first =
                    run_block(Path::MulAlpha, kernel, gf, &mut dst, tables, iterations);
                let mul_alpha_second =
                    run_block(Path::MulAlpha, kernel, gf, &mut dst, tables, iterations);
                let mul_scalar_second = run_block(
                    Path::MulScalarAlpha,
                    kernel,
                    gf,
                    &mut dst,
                    tables,
                    iterations,
                );
                (
                    mul_scalar_first,
                    mul_alpha_first,
                    mul_alpha_second,
                    mul_scalar_second,
                )
            } else {
                let mul_alpha_first =
                    run_block(Path::MulAlpha, kernel, gf, &mut dst, tables, iterations);
                let mul_scalar_first = run_block(
                    Path::MulScalarAlpha,
                    kernel,
                    gf,
                    &mut dst,
                    tables,
                    iterations,
                );
                let mul_scalar_second = run_block(
                    Path::MulScalarAlpha,
                    kernel,
                    gf,
                    &mut dst,
                    tables,
                    iterations,
                );
                let mul_alpha_second =
                    run_block(Path::MulAlpha, kernel, gf, &mut dst, tables, iterations);
                (
                    mul_scalar_first,
                    mul_alpha_first,
                    mul_alpha_second,
                    mul_scalar_second,
                )
            };

        let divisor = 2.0 * iterations as f64;
        let mul_scalar_alpha_ns =
            (mul_scalar_first.as_nanos() + mul_scalar_second.as_nanos()) as f64 / divisor;
        let mul_alpha_ns =
            (mul_alpha_first.as_nanos() + mul_alpha_second.as_nanos()) as f64 / divisor;
        mul_scalar_alpha_samples.push(mul_scalar_alpha_ns);
        mul_alpha_samples.push(mul_alpha_ns);
        gain_samples.push((mul_scalar_alpha_ns - mul_alpha_ns) / mul_scalar_alpha_ns * 100.0);
    }

    let gain_q1 = percentile(&mut gain_samples, 0.25);
    let gain_median = percentile(&mut gain_samples, 0.5);
    let gain_q3 = percentile(&mut gain_samples, 0.75);
    (
        iterations,
        percentile(&mut mul_scalar_alpha_samples, 0.5),
        percentile(&mut mul_alpha_samples, 0.5),
        gain_median,
        gain_q3 - gain_q1,
    )
}

pub fn run() {
    #[cfg(windows)]
    let affinity_guard = affinity::pin_current_thread();

    let kernel = select_kernel();
    let kind = selected_kernel_kind();
    assert!(
        matches!(kind, KernelKind::Avx2 | KernelKind::Neon),
        "alpha_simd requires an available SIMD kernel, selected {kind:?}"
    );

    let gf = GF256::new_with_primitive_polynomial(0x11D);
    let (low, high) = build_alpha_tables(&gf);
    let tables = (&low, &high);
    verify_correctness(kernel, &gf, tables);

    println!("Correctness: PASS (all byte values plus SIMD boundary/tail lengths)");
    println!("SIMD kernel: {kind:?}");
    #[cfg(windows)]
    match affinity_guard.as_ref() {
        Some(guard) => println!("Windows CPU affinity mask: {:#x}", guard.processor_mask),
        None => println!("Windows CPU affinity: unavailable"),
    }
    println!(
        "Method: {SAMPLES} paired ABBA/BAAB samples, two measurements per function per sample; each timed block >= {} ms",
        MIN_BLOCK_TIME.as_millis()
    );
    println!();
    println!(
        "{:>8} {:>12} {:>30} {:>22} {:>24} {:>12}",
        "bytes",
        "iterations",
        "mul_scalar_inplace(alpha) ns",
        "mul_alpha_inplace ns",
        "paired mul_alpha gain %",
        "gain IQR %"
    );
    println!("{}", "-".repeat(113));

    for len in [32usize, 256, 4096, 16_384] {
        let (iterations, mul_scalar_alpha_ns, mul_alpha_ns, mul_alpha_gain, gain_iqr) =
            measure(kernel, &gf, len, tables);
        println!(
            "{:>8} {:>12} {:>30.3} {:>22.3} {:>24.2} {:>12.2}",
            len, iterations, mul_scalar_alpha_ns, mul_alpha_ns, mul_alpha_gain, gain_iqr
        );
    }
    println!();
    println!("paired mul_alpha gain %: positive means mul_alpha_inplace is faster");
    println!("gain IQR %: middle 50% spread of paired gain samples; lower is more stable");
}
