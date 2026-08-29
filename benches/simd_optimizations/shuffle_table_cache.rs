//! Shuffle-table measurement used by the combined `simd_optimizations` benchmark.

use std::hint::black_box;
use std::time::{Duration, Instant};

use fountain_engine::algebra::finite_field::GF256;
use fountain_operators::{GfBlockKernel, select_kernel, selected_kernel_kind};

const SAMPLES: usize = 50;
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
            // Avoid CPU 0, which commonly handles more OS interrupts. Prefer the third
            // available logical processor (often the next physical core on SMT systems).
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
            if previous_mask == 0 {
                None
            } else {
                Some(Guard {
                    thread,
                    previous_mask,
                    processor_mask,
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Operation {
    MulAdd,
    MulScalar,
}

impl Operation {
    const fn name(self) -> &'static str {
        match self {
            Self::MulAdd => "mul_add",
            Self::MulScalar => "mul_scalar",
        }
    }
}

struct Measurement {
    operation: Operation,
    len: usize,
    iterations: u64,
    uncached_ns: f64,
    cached_ns: f64,
    saved_ns: f64,
    gain_percent: f64,
    gain_iqr: f64,
}

fn build_shuffle_tables(gf: &GF256, scalar: u8) -> ([u8; 32], [u8; 32]) {
    let mut low = [0u8; 32];
    let mut high = [0u8; 32];
    for nibble in 0..16 {
        let low_value = gf.mul_lookup(scalar, nibble as u8);
        let high_value = gf.mul_lookup(scalar, (nibble as u8) << 4);
        low[nibble] = low_value;
        low[nibble + 16] = low_value;
        high[nibble] = high_value;
        high[nibble + 16] = high_value;
    }
    (low, high)
}

#[inline(never)]
fn run_block(
    operation: Operation,
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    dst: &mut [u8],
    input: &[u8],
    scalar: u8,
    tables: Option<(&[u8; 32], &[u8; 32])>,
    iterations: u64,
) -> Duration {
    let start = Instant::now();
    for _ in 0..iterations {
        match operation {
            Operation::MulAdd => {
                dst.fill(1);
                kernel.mul_add_inplace(
                    black_box(gf),
                    black_box(dst),
                    black_box(input),
                    black_box(scalar),
                    tables,
                );
            }
            Operation::MulScalar => {
                dst.copy_from_slice(black_box(input));
                kernel.mul_scalar_inplace(black_box(gf), black_box(dst), black_box(scalar), tables);
            }
        }
        black_box(&*dst);
    }
    start.elapsed()
}

fn iterations_for_block(
    operation: Operation,
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    input: &[u8],
    scalar: u8,
    tables: (&[u8; 32], &[u8; 32]),
) -> u64 {
    let mut dst = vec![0u8; input.len()];
    let mut iterations = 1u64;

    loop {
        let uncached = run_block(
            operation, kernel, gf, &mut dst, input, scalar, None, iterations,
        );
        let cached = run_block(
            operation,
            kernel,
            gf,
            &mut dst,
            input,
            scalar,
            Some(tables),
            iterations,
        );
        if uncached >= MIN_BLOCK_TIME && cached >= MIN_BLOCK_TIME {
            return iterations;
        }
        iterations = iterations.checked_mul(2).expect("iteration count overflow");
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let position = fraction * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let weight = position - lower as f64;
        sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }
}

fn measure(
    operation: Operation,
    len: usize,
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    scalar: u8,
    tables: (&[u8; 32], &[u8; 32]),
) -> Measurement {
    let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let iterations = iterations_for_block(operation, kernel, gf, &input, scalar, tables);
    let mut dst = vec![0u8; len];
    let mut uncached_samples = Vec::with_capacity(SAMPLES);
    let mut cached_samples = Vec::with_capacity(SAMPLES);
    let mut gain_samples = Vec::with_capacity(SAMPLES);

    for sample in 0..SAMPLES {
        // Alternate ABBA and BAAB so neither path owns a fixed position in a sample.
        // Both paths reuse the same destination allocation to remove alignment/cache-color bias.
        let (uncached_first, cached_first, cached_second, uncached_second) = if sample % 2 == 0 {
            let uncached_first = run_block(
                operation, kernel, gf, &mut dst, &input, scalar, None, iterations,
            );
            let cached_first = run_block(
                operation,
                kernel,
                gf,
                &mut dst,
                &input,
                scalar,
                Some(tables),
                iterations,
            );
            let cached_second = run_block(
                operation,
                kernel,
                gf,
                &mut dst,
                &input,
                scalar,
                Some(tables),
                iterations,
            );
            let uncached_second = run_block(
                operation, kernel, gf, &mut dst, &input, scalar, None, iterations,
            );
            (uncached_first, cached_first, cached_second, uncached_second)
        } else {
            let cached_outer_first = run_block(
                operation,
                kernel,
                gf,
                &mut dst,
                &input,
                scalar,
                Some(tables),
                iterations,
            );
            let uncached_inner_first = run_block(
                operation, kernel, gf, &mut dst, &input, scalar, None, iterations,
            );
            let uncached_inner_second = run_block(
                operation, kernel, gf, &mut dst, &input, scalar, None, iterations,
            );
            let cached_outer_second = run_block(
                operation,
                kernel,
                gf,
                &mut dst,
                &input,
                scalar,
                Some(tables),
                iterations,
            );
            (
                uncached_inner_first,
                cached_outer_first,
                cached_outer_second,
                uncached_inner_second,
            )
        };

        let divisor = 2.0 * iterations as f64;
        let uncached_ns = (uncached_first.as_nanos() + uncached_second.as_nanos()) as f64 / divisor;
        let cached_ns = (cached_first.as_nanos() + cached_second.as_nanos()) as f64 / divisor;
        uncached_samples.push(uncached_ns);
        cached_samples.push(cached_ns);
        gain_samples.push((uncached_ns - cached_ns) / uncached_ns * 100.0);
    }

    uncached_samples.sort_by(f64::total_cmp);
    cached_samples.sort_by(f64::total_cmp);
    gain_samples.sort_by(f64::total_cmp);

    let uncached_ns = percentile(&uncached_samples, 0.5);
    let cached_ns = percentile(&cached_samples, 0.5);
    let gain_percent = (uncached_ns - cached_ns) / uncached_ns * 100.0;
    let gain_iqr = percentile(&gain_samples, 0.75) - percentile(&gain_samples, 0.25);

    Measurement {
        operation,
        len,
        iterations,
        uncached_ns,
        cached_ns,
        saved_ns: uncached_ns - cached_ns,
        gain_percent,
        gain_iqr,
    }
}

fn verify_equal_results(
    operation: Operation,
    kernel: &dyn GfBlockKernel,
    gf: &GF256,
    input: &[u8],
    scalar: u8,
    tables: (&[u8; 32], &[u8; 32]),
) {
    let mut uncached = input.to_vec();
    let mut cached = input.to_vec();
    match operation {
        Operation::MulAdd => {
            kernel.mul_add_inplace(gf, &mut uncached, input, scalar, None);
            kernel.mul_add_inplace(gf, &mut cached, input, scalar, Some(tables));
        }
        Operation::MulScalar => {
            kernel.mul_scalar_inplace(gf, &mut uncached, scalar, None);
            kernel.mul_scalar_inplace(gf, &mut cached, scalar, Some(tables));
        }
    }
    assert_eq!(uncached, cached, "cached and uncached results differ");
}

pub fn run() {
    #[cfg(windows)]
    let affinity_guard = affinity::pin_current_thread();

    let gf = GF256::new_with_primitive_polynomial(0x11D);
    let scalar = 0xA7u8;
    let (low, high) = build_shuffle_tables(&gf, scalar);
    let tables = (&low, &high);
    let kernel = select_kernel();
    let mut measurements = Vec::new();

    for operation in [Operation::MulAdd, Operation::MulScalar] {
        for len in [32usize, 256, 4096, 16_384] {
            let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            verify_equal_results(operation, kernel, &gf, &input, scalar, tables);
            measurements.push(measure(operation, len, kernel, &gf, scalar, tables));
        }
    }

    println!("SIMD kernel: {:?}", selected_kernel_kind());
    #[cfg(windows)]
    match affinity_guard.as_ref() {
        Some(guard) => println!("Windows CPU affinity mask: {:#x}", guard.processor_mask),
        None => println!("Windows CPU affinity: unavailable"),
    }
    println!(
        "Method: {SAMPLES} paired ABBA samples; each timed block >= {} ms",
        MIN_BLOCK_TIME.as_millis()
    );
    println!();
    println!(
        "{:<11} {:>7} {:>12} {:>14} {:>12} {:>11} {:>10} {:>10}",
        "operation",
        "bytes",
        "iterations",
        "uncached ns",
        "cached ns",
        "saved ns",
        "gain %",
        "IQR %"
    );
    println!("{}", "-".repeat(103));
    for result in measurements {
        println!(
            "{:<11} {:>7} {:>12} {:>14.3} {:>12.3} {:>11.3} {:>10.2} {:>10.2}",
            result.operation.name(),
            result.len,
            result.iterations,
            result.uncached_ns,
            result.cached_ns,
            result.saved_ns,
            result.gain_percent,
            result.gain_iqr,
        );
    }
    println!();
    println!("gain %: positive means the precomputed table is faster; IQR %: lower is more stable");
}
