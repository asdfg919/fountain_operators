// Copyright (c) 2025 Shenghao Yang. All rights reserved.
// Licensed under the MIT License. See LICENSE-MIT for details.

//! NEON GF(256) kernels using per-call nibble LUTs from session [`GF256`] tables.

use super::{GfBlockKernel, KernelKind};
use super::portable;
use fountain_engine::algebra::finite_field::GF256;

/// NEON-backed kernel; selected at operator construction when `feature = "simd"` and CPU supports NEON.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeonKernel;

pub static NEON_KERNEL: NeonKernel = NeonKernel;

const CHUNK: usize = 16;

/// Build 16-byte table registers for `vqtbl1q_u8` (low/high nibble of each byte).
#[inline]
fn mul_shuffle_tables(gf: &GF256, scalar: u8) -> ([u8; CHUNK], [u8; CHUNK]) {
    let mut low = [0u8; CHUNK];
    let mut hi = [0u8; CHUNK];
    for j in 0..16 {
        low[j] = gf.mul_lookup(scalar, j as u8);
        hi[j] = gf.mul_lookup(scalar, (j as u8) << 4);
    }
    (low, hi)
}

// 注意：arm 架构下使用 NEON 指令集似乎没法使用 vqtbl1q_u8 函数，我不清楚具体情况，所以还没改掉这个可能的bug
// aarch64 是 64位ARM ， arm 是 32位ARM
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
#[allow(unsafe_op_in_unsafe_fn)]
mod arm {
    use super::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn xor_neon(dst: &mut [u8], src: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        debug_assert_eq!(dst.len(), src.len());
        let len = dst.len();
        let mut i = 0;
        while i + CHUNK <= len {
            let d = vld1q_u8(dst.as_ptr().add(i));
            let s = vld1q_u8(src.as_ptr().add(i));
            vst1q_u8(dst.as_mut_ptr().add(i), veorq_u8(d, s));
            i += CHUNK;
        }
        // 64u一次处理8个字节
        while i + 8 <= len {
            let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
            let s = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
            dst[i..i + 8].copy_from_slice(&(d ^ s).to_ne_bytes());
            i += 8;
        }
        while i < len {
            *dst.get_unchecked_mut(i) ^= *src.get_unchecked(i);
            i += 1;
        }
    }

    //2和3个连续xor操作，用于优化
    #[target_feature(enable = "neon")]
    pub unsafe fn xor_2_neon(dst: &mut [u8], a: &[u8], b: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        debug_assert_eq!(dst.len(), a.len());
        debug_assert_eq!(dst.len(), b.len());
        let len = dst.len();
        let mut i = 0;
        while i + CHUNK <= len {
            let d = vld1q_u8(dst.as_ptr().add(i));
            let x = vld1q_u8(a.as_ptr().add(i));
            let y = vld1q_u8(b.as_ptr().add(i));
            vst1q_u8(dst.as_mut_ptr().add(i), veorq_u8(veorq_u8(d, x), y));
            i += CHUNK;
        }
        // 64u一次处理8个字节
        while i + 8 <= len {
            let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
            let x = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
            let y = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
            dst[i..i + 8].copy_from_slice(&(d ^ x ^ y).to_ne_bytes());
            i += 8;
        }
        while i < len {
            *dst.get_unchecked_mut(i) ^= *a.get_unchecked(i) ^ *b.get_unchecked(i);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn xor_3_neon(dst: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        debug_assert_eq!(dst.len(), a.len());
        debug_assert_eq!(dst.len(), b.len());
        debug_assert_eq!(dst.len(), c.len());
        let len = dst.len();
        let mut i = 0;
        while i + CHUNK <= len {
            let d = vld1q_u8(dst.as_ptr().add(i));
            let w0 = vld1q_u8(a.as_ptr().add(i));
            let w1 = vld1q_u8(b.as_ptr().add(i));
            let w2 = vld1q_u8(c.as_ptr().add(i));
            vst1q_u8(dst.as_mut_ptr().add(i), veorq_u8(veorq_u8(veorq_u8(d, w0), w1), w2));
            i += CHUNK;
        }
        // 64u一次处理8个字节
        while i + 8 <= len {
            let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
            let w0 = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
            let w1 = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
            let w2 = u64::from_ne_bytes(c[i..i + 8].try_into().unwrap());
            dst[i..i + 8].copy_from_slice(&(d ^ w0 ^ w1 ^ w2).to_ne_bytes());
            i += 8;
        }
        while i < len {
            *dst.get_unchecked_mut(i) ^= *a.get_unchecked(i) ^ *b.get_unchecked(i) ^ *c.get_unchecked(i);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mul_scalar_neon(
        dst: &mut [u8],
        low: &[u8; CHUNK],
        hi: &[u8; CHUNK],
        gf: &GF256,
        scalar: u8,
    ) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        let mask = vdupq_n_u8(0x0F);
        let low_table = vld1q_u8(low.as_ptr());
        let hi_table = vld1q_u8(hi.as_ptr());

        let len = dst.len();
        let ptr = dst.as_mut_ptr();
        let mut i = 0;
        while i + CHUNK <= len {
            let self_vec = vld1q_u8(ptr.add(i));
            let low_n = vandq_u8(self_vec, mask);
            let low_result = vqtbl1q_u8(low_table, low_n);
            let high_n = vshrq_n_u8(self_vec, 4);
            let high_n = vandq_u8(high_n, mask);
            let high_result = vqtbl1q_u8(hi_table, high_n);
            vst1q_u8(ptr.add(i), veorq_u8(high_result, low_result));
            i += CHUNK;
        }
        while i < len {
            let b = *ptr.add(i);
            *ptr.add(i) = gf.mul_lookup(scalar, b);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mul_add_neon(
        dst: &mut [u8],
        src: &[u8],
        low: &[u8; CHUNK],
        hi: &[u8; CHUNK],
        gf: &GF256,
        scalar: u8,
    ) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        debug_assert_eq!(dst.len(), src.len());
        let mask = vdupq_n_u8(0x0F);
        let low_table = vld1q_u8(low.as_ptr());
        let hi_table = vld1q_u8(hi.as_ptr());

        let len = dst.len();
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();
        let mut i = 0;
        while i + CHUNK <= len {
            let other_vec = vld1q_u8(s_ptr.add(i));
            let low_n = vandq_u8(other_vec, mask);
            let low_result = vqtbl1q_u8(low_table, low_n);
            let high_n = vshrq_n_u8(other_vec, 4);
            let high_n = vandq_u8(high_n, mask);
            let high_result = vqtbl1q_u8(hi_table, high_n);
            let scaled = veorq_u8(high_result, low_result);

            let self_vec = vld1q_u8(d_ptr.add(i));
            vst1q_u8(d_ptr.add(i), veorq_u8(self_vec, scaled));
            i += CHUNK;
        }
        while i < len {
            *d_ptr.add(i) ^= gf.mul_lookup(scalar, *s_ptr.add(i));
            i += 1;
        }
    }

    // 新增alpha计算
    // finite_field.rs中的原函数：
    // #[inline]
    // pub fn mul_alpha(&self, a: u8) -> u8 {
    //     if a == 0 {
    //         return 0;
    //     }
    //     if a == 1 {
    //         return self.primitive_element();
    //     }
    //     if a < 128 {
    //         return a << 1;
    //     }
    //     self.add(a << 1, self.primitive_polynomial)
    // }
    #[target_feature(enable = "neon")]
    pub unsafe fn mul_alpha_neon(
        dst: &mut [u8],
        gf: &GF256,
    ) {
        // 实际SIMD计算只放在这里
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::*;
        #[cfg(target_arch = "arm")]
        use std::arch::arm::*;

        let pp = (gf.primitive_polynomial() & 0xFF) as u8;

        let high_bit = vdupq_n_u8(0x80);
        let pp = vdupq_n_u8(pp);

        let len = dst.len();
        let ptr = dst.as_mut_ptr();
        let mut i = 0;

        while i + CHUNK <= len {
            let a = vld1q_u8(ptr.add(i));

            // 每个字节执行 a << 1
            let shifted = vaddq_u8(a, a);

            // 每个字节检查 a >= 128
            let highest_bit = vandq_u8(a, high_bit);
            let needs_reduction = vceqq_u8(highest_bit, high_bit);

            // a < 128 得到0；a >= 128 得到 primitive_polynomial
            let reduction = vandq_u8(needs_reduction, pp);

            // 对应原函数最后的 GF256 加法
            let result = veorq_u8(shifted, reduction);
            vst1q_u8(ptr.add(i), result);

            i += CHUNK;
        }

        while i < len {
            *ptr.add(i) = gf.mul_alpha(*ptr.add(i));
            i += 1;
        }

    }
}

impl GfBlockKernel for NeonKernel {
    fn xor_inplace(&self, dst: &mut [u8], src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        {
            if dst.len() >= CHUNK {
                unsafe {
                    arm::xor_neon(dst, src);
                }
                return;
            }
        }
        portable::PORTABLE_KERNEL.xor_inplace(dst, src);
    }

    //2和3个连续xor操作，用于优化
    fn xor_2_inplace(&self, dst: &mut [u8], a: &[u8], b: &[u8]) {
        assert_eq!(dst.len(), a.len());
        assert_eq!(dst.len(), b.len());
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        {
            if dst.len() >= CHUNK {
                unsafe {
                    arm::xor_2_neon(dst, a, b);
                }
                return;
            }
        }
        portable::PORTABLE_KERNEL.xor_2_inplace(dst, a, b);
    }

    fn xor_3_inplace(&self, dst: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) {
        assert_eq!(dst.len(), a.len());
        assert_eq!(dst.len(), b.len());
        assert_eq!(dst.len(), c.len());
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        {
            if dst.len() >= CHUNK {
                unsafe {
                    arm::xor_3_neon(dst, a, b, c);
                }
                return;
            }
        }
        portable::PORTABLE_KERNEL.xor_3_inplace(dst, a, b, c);
    }

    fn mul_add_inplace(&self, gf: &GF256, dst: &mut [u8], src: &[u8], scalar: u8, 
        shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        assert_eq!(dst.len(), src.len());
        match scalar {
            0 => {}
            1 => self.xor_inplace(dst, src),
            _ => {
                let (low, hi) = if let Some((low32, hi32)) = shuffle_tables {
                    let low: &[u8; 16] = low32[..CHUNK].try_into().unwrap();
                    let hi: &[u8; 16] = hi32[..CHUNK].try_into().unwrap();
                    (low.clone(), hi.clone())
                } else {
                    mul_shuffle_tables(gf, scalar)
                };

                #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
                {
                    if dst.len() >= CHUNK {
                        unsafe {
                            arm::mul_add_neon(dst, src, &low, &hi, gf, scalar);
                        }
                        return;
                    }
                }
                // GfBlockKernel::mul_add_inplace(&portable::PORTABLE_KERNEL, gf, dst, src, scalar);
                portable::PORTABLE_KERNEL.mul_add_inplace(gf, dst, src, scalar, None);
            }
        }
    }

    fn mul_scalar_inplace(&self, gf: &GF256, dst: &mut [u8], scalar: u8, 
        shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        match scalar {
            0 => dst.fill(0),
            1 => {}
            _ => {
                let (low, hi) = if let Some((low32, hi32)) = shuffle_tables {
                    let low: &[u8; 16] = low32[..CHUNK].try_into().unwrap();
                    let hi: &[u8; 16] = hi32[..CHUNK].try_into().unwrap();
                    (low.clone(), hi.clone())
                } else {
                    mul_shuffle_tables(gf, scalar)
                };

                #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
                {
                    if dst.len() >= CHUNK {
                        unsafe {
                            arm::mul_scalar_neon(dst, &low, &hi, gf, scalar);
                        }
                        return;
                    }
                }
                // GfBlockKernel::mul_scalar_inplace(&portable::PORTABLE_KERNEL, gf, dst, scalar);
                portable::PORTABLE_KERNEL.mul_scalar_inplace(gf, dst, scalar, None);
            }
        }
    }

    fn mul_alpha_inplace(&self, gf: &GF256, dst: &mut [u8],
        _shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        // self.mul_scalar_inplace(gf, dst, gf.primitive_element(), shuffle_tables);

        // 自制版本
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        {
            if dst.len() >= CHUNK {
                unsafe {
                    arm::mul_alpha_neon(dst, gf);
                }
                return;
            }
        }

        portable::PORTABLE_KERNEL.mul_alpha_inplace(
            gf,
            dst,
            None,
        );
        
    }

    fn kernel_kind(&self) -> KernelKind {
        KernelKind::Neon
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf_kernels::{GfBlockKernel, default_kernel};

    #[test]
    fn neon_matches_portable_gf256() {
        let gf = GF256::new_with_primitive_polynomial(0x11D);
        let portable = default_kernel();
        let neon = &NEON_KERNEL;

        for len in [1usize, 3, 15, 16, 64, 1024] {
            let mut a = vec![0u8; len];
            let b = vec![7u8; len];
            let c = vec![0xFFu8; len];
            let d = vec![0xAAu8; len];
            let mut rng = 1u64;
            for x in a.iter_mut() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *x = (rng >> 33) as u8;
            }

            let mut p = a.clone();
            let mut n = a.clone();
            portable.xor_inplace(&mut p, &b);
            neon.xor_inplace(&mut n, &b);
            assert_eq!(p, n, "xor len={len}");

            let scalar = 0x9Du8;
            p = a.clone();
            n = a.clone();
            portable.mul_scalar_inplace(&gf, &mut p, scalar, None);
            neon.mul_scalar_inplace(&gf, &mut n, scalar, None);
            assert_eq!(p, n, "mul_scalar len={len}");

            p = a.clone();
            n = a.clone();
            portable.mul_add_inplace(&gf, &mut p, &b, scalar, None);
            neon.mul_add_inplace(&gf, &mut n, &b, scalar, None);
            assert_eq!(p, n, "mul_add len={len}");

            p = a.clone();
            n = a.clone();
            portable.mul_alpha_inplace(&gf, &mut p, None);
            neon.mul_alpha_inplace(&gf, &mut n, None);
            assert_eq!(p, n, "mul_alpha len={len}");

            p = a.clone();
            n = a.clone();
            portable.xor_2_inplace(&mut p, &b, &c);
            neon.xor_2_inplace(&mut n, &b, &c);
            assert_eq!(p, n, "xor_2 len={len}");

            p = a.clone();
            n = a.clone();
            portable.xor_3_inplace(&mut p, &b, &c, &d);
            neon.xor_3_inplace(&mut n, &b, &c, &d);
            assert_eq!(p, n, "xor_3 len={len}");
        }
    }
}
