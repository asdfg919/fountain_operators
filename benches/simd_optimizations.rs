//! Focused checks for the two new GF(256) SIMD optimizations.
//!
//! cargo bench --offline --features simd --bench simd_optimizations

#[path = "simd_optimizations/alpha.rs"]
mod alpha;
#[path = "simd_optimizations/shuffle_table_cache.rs"]
mod shuffle_table_cache;

fn main() {
    println!("=== mul_alpha_inplace vs mul_scalar_inplace(alpha) ===");
    alpha::run();
    println!();
    println!("=== cached vs per-call shuffle tables ===");
    shuffle_table_cache::run();
}
