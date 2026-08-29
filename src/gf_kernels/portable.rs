// Copyright (c) 2025 Shenghao Yang. All rights reserved.
// Licensed under the MIT License. See LICENSE-MIT for details.

use super::{GfBlockKernel, KernelKind};
use fountain_engine::algebra::finite_field::GF256;

/// Scalar portable implementation using [`GF256`] lookup tables from `fountain_engine`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PortableKernel;

pub static PORTABLE_KERNEL: PortableKernel = PortableKernel;

impl GfBlockKernel for PortableKernel {
    fn xor_inplace(&self, dst: &mut [u8], src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        // for (d, s) in dst.iter_mut().zip(src) {
        //     *d ^= s;
        // }
        let len = dst.len();
        let mut i = 0;

        while i + 8 <= len {
            let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
            let s = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
            dst[i..i + 8].copy_from_slice(&(d ^ s).to_ne_bytes());
            i += 8;
        }

        while i < len {
            dst[i] ^= src[i];
            i += 1;
        }
    }

    fn mul_add_inplace(&self, gf: &GF256, dst: &mut [u8], src: &[u8], scalar: u8, 
        _shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        assert_eq!(dst.len(), src.len());
        match scalar {
            0 => {}
            1 => self.xor_inplace(dst, src),
            _ => {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d ^= gf.mul_lookup(scalar, *s);
                }
            }
        }
    }

    fn mul_scalar_inplace(&self, gf: &GF256, dst: &mut [u8], scalar: u8, 
        _shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        match scalar {
            0 => {
                dst.fill(0);
            }
            1 => {}
            _ => {
                for b in dst.iter_mut() {
                    *b = gf.mul_lookup(*b, scalar);
                }
            }
        }
    }

    fn mul_alpha_inplace(&self, gf: &GF256, dst: &mut [u8], 
        _shuffle_tables: Option<(&[u8; 32], &[u8; 32])>) {
        for b in dst.iter_mut() {
            *b = gf.mul_alpha(*b);
        }
    }

    //连续xor操作，用于优化
    fn xor_2_inplace(&self, dst: &mut [u8], a: &[u8], b: &[u8]) {
        assert_eq!(dst.len(), a.len());
        assert_eq!(dst.len(), b.len());
        // for i in 0..dst.len() {
        //     dst[i] ^= a[i] ^ b[i];
        // }
        //需要在这里增加并行
        let len = dst.len();
        // unsafe {
            // let ptr = dst.as_mut_ptr();
            // let a_ptr = a.as_ptr();
            // let b_ptr = b.as_ptr();
            // let dst = std::slice::from_raw_parts_mut(ptr, len);
            // let a = std::slice::from_raw_parts(a_ptr, len);
            // let b = std::slice::from_raw_parts(b_ptr, len);
            let mut i = 0;
            while i + 8 <= len {
                let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
                let x = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
                let y = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
                dst[i..i + 8].copy_from_slice(&(d ^ x ^ y).to_ne_bytes());
                i += 8;
            }
            while i < len {
                dst[i] ^= a[i] ^ b[i];
                i += 1;
            }
        // }
    }

    fn xor_3_inplace(&self, dst: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) {
        assert_eq!(dst.len(), a.len());
        assert_eq!(dst.len(), b.len());
        assert_eq!(dst.len(), c.len());
        // for i in 0..dst.len() {
        //     dst[i] ^= a[i] ^ b[i] ^ c[i];
        // }
        //需要在这里增加并行
        let len = dst.len();
        // unsafe {
            // let ptr = dst.as_mut_ptr();
            // let a_ptr = a.as_ptr();
            // let b_ptr = b.as_ptr();
            // let c_ptr = c.as_ptr();
            // let dst = std::slice::from_raw_parts_mut(ptr, len);
            // let a = std::slice::from_raw_parts(a_ptr, len);
            // let b = std::slice::from_raw_parts(b_ptr, len);
            // let c = std::slice::from_raw_parts(c_ptr, len);
            let mut i = 0;
            while i + 8 <= len {
                let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
                let w0 = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
                let w1 = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
                let w2 = u64::from_ne_bytes(c[i..i + 8].try_into().unwrap());
                dst[i..i + 8].copy_from_slice(&(d ^ w0 ^ w1 ^ w2).to_ne_bytes());
                i += 8;
            }
            while i < len {
                dst[i] ^= a[i] ^ b[i] ^ c[i];
                i += 1;
            }
        // }
    }

    fn kernel_kind(&self) -> KernelKind {
        KernelKind::Portable
    }
}
