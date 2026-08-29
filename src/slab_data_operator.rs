// Copyright (c) 2025 Shenghao Yang. All rights reserved.
// Licensed under the MIT License. See LICENSE-MIT for details.

//! [`DataOperator`] backed by contiguous [`SlabStorage`].

use fountain_engine::algebra::finite_field::GF256;
use fountain_engine::traits::DataOperator;
use fountain_engine::types::{GF2_FIELD_POLY, Operation};

use crate::gf_kernels::{GfBlockKernel, default_kernel};
use crate::slab_storage::SlabStorage;

/// Slab-backed operator: one contiguous buffer, `data_id → slot` map.
///
/// Operation semantics match [`VecDataOperater`](fountain_utility::VecDataOperater) (golden reference).
/// Uses the portable kernel via [`default_kernel()`]; see [`SimdDataOperator`](crate::simd_data_operator::SimdDataOperator) for SIMD.
pub struct SlabDataOperator {
    storage: SlabStorage,
    gf256: Option<GF256>,

    low_tables: Option<Box<[[u8; 32]; 256]>>,
    high_tables: Option<Box<[[u8; 32]; 256]>>,

    kernel: &'static dyn GfBlockKernel,
}

impl SlabDataOperator {
    #[must_use]
    pub fn new(vector_len: usize) -> Self {
        Self::with_kernel(vector_len, None, default_kernel())
    }

    #[must_use]
    pub fn new_with_gf256(vector_len: usize, pp: u16) -> Self {
        Self::with_kernel(
            vector_len,
            Some(GF256::new_with_primitive_polynomial(pp)),
            default_kernel(),
        )
    }

    /// Construct with an explicit kernel (used by [`SimdDataOperator`](crate::simd_data_operator::SimdDataOperator)).
    #[must_use]
    pub fn with_kernel(
        vector_len: usize,
        gf256: Option<GF256>,
        kernel: &'static dyn GfBlockKernel,
    ) -> Self {
        if gf256.is_some() && kernel.kernel_kind().is_simd() {
            let (low_tables, high_tables) = 
                Self::build_mul_shuffle_table(gf256.as_ref().unwrap());
            Self {
                storage: SlabStorage::new(vector_len),
                gf256,
                low_tables: Some(low_tables),
                high_tables: Some(high_tables),
                kernel,
            }
        } else {
            Self {
                storage: SlabStorage::new(vector_len),
                gf256,
                low_tables: None,
                high_tables: None,
                kernel,
            }
        }
    }

    fn build_mul_shuffle_table(gf: &GF256) -> (Box<[[u8; 32]; 256]>, Box<[[u8; 32]; 256]>) {
        let mut low_tables = Box::new([[0u8; 32]; 256]);
        let mut high_tables = Box::new([[0u8; 32]; 256]);
        for scalar in 0..256 {
            for j in 0..16 {
                let low =
                    gf.mul_lookup(scalar as u8, j as u8);

                let high =
                    gf.mul_lookup(scalar as u8, (j as u8) << 4);

                low_tables[scalar][j] = low;
                low_tables[scalar][j + 16] = low;

                high_tables[scalar][j] = high;
                high_tables[scalar][j + 16] = high;
            }
        }
        (low_tables, high_tables)
    }

    #[must_use]
    pub fn gf256(&self) -> Option<&GF256> {
        self.gf256.as_ref()
    }

    #[must_use]
    pub fn storage(&self) -> &SlabStorage {
        &self.storage
    }

    #[must_use]
    pub fn storage_mut(&mut self) -> &mut SlabStorage {
        &mut self.storage
    }

    fn ensure_zero(&mut self, list_id: &[usize]) {
        for &id in list_id {
            self.storage.ensure_zero_by_id(id);
        }
    }

    fn multiply_alpha(&mut self, vector_id: usize) {
        let gf = self
            .gf256
            .as_ref()
            .expect("GF(256) is not set on SlabDataOperator");
        let slot = self.storage.slot_for_id(vector_id);
        
        // alpha 本身也是一个 scalar
        let alpha = gf.primitive_element() as usize;
        // 不复制、不生成新表，只取得现有表中 alpha 对应行的引用
        let shuffle_tables = match (
            self.low_tables.as_ref(),
            self.high_tables.as_ref(),
        ) {
            (Some(low_tables), Some(high_tables)) => Some((
                &low_tables[alpha],
                &high_tables[alpha],
            )),
            // Portable 或没有生成缓存表
            _ => None,
        };

        self.kernel
            .mul_alpha_inplace(gf, self.storage.slot_slice_mut(slot), shuffle_tables);
    }

    fn multiply_scalar(&mut self, scalar: u8, vector_id: usize) {
        let slot = self.storage.slot_for_id(vector_id);
        match scalar {
            0 => self.storage.slot_slice_mut(slot).fill(0),
            1 => {}
            _ => {
                let gf = self
                    .gf256
                    .as_ref()
                    .expect("GF(256) is not set on SlabDataOperator");
                
                let shuffle_table = match (
                    self.low_tables.as_ref(),
                    self.high_tables.as_ref(),
                ) {
                    (Some(low_tables), Some(high_tables)) => Some((
                        &low_tables[scalar as usize],
                        &high_tables[scalar as usize],
                    )),
                    _ => None,
                };
                
                self.kernel
                    .mul_scalar_inplace(gf, self.storage.slot_slice_mut(slot), scalar, shuffle_table);
            }
        }
    }

    fn add_to_vector(&mut self, list_id: &[usize], target_id: usize) {
        let target_slot = self.storage.slot_for_id(target_id);
        match list_id.len() {
            0 => {}
            1 => {
                if let Some(src_slot) = self.storage.slot_for_id_opt(list_id[0]) {
                    if src_slot != target_slot {
                        let (dst, src) = self.storage.get_pair_mut(target_slot, src_slot);
                        self.kernel.xor_inplace(dst, src);
                    }
                }
            }
            2 => {
                let s0 = list_id[0];
                let s1 = list_id[1];
                if s0 == s1 {
                    // if let Some(src_slot) = self.storage.slot_for_id_opt(s0) {
                    //     if src_slot != target_slot {
                    //         let (dst, src) = self.storage.get_pair_mut(target_slot, src_slot);
                    //         self.kernel.xor_inplace(dst, src);
                    //     }
                    // }
                    //正常来说同id->同slot->会互相抵消，所以不需要做任何操作
                    return;
                }
                let s0_slot = self.storage.slot_for_id_opt(s0);
                let s1_slot = self.storage.slot_for_id_opt(s1);
                if let (Some(s0_slot), Some(s1_slot)) = (s0_slot, s1_slot) {
                    if s0_slot == s1_slot {
                        return;
                    }
                    //如果s0_slot==s1_slot，那么同id->同slot->会互相抵消，所以不需要做任何操作
                    if s0_slot == target_slot {
                        let (dst, src) = self.storage.get_pair_mut(target_slot, s1_slot);
                        self.kernel.xor_inplace(dst, src);
                    } else if s1_slot == target_slot {
                        let (dst, src) = self.storage.get_pair_mut(target_slot, s0_slot);
                        self.kernel.xor_inplace(dst, src);
                    } else {
                        // self.storage.xor_two_slots(target_slot, s0_slot, s1_slot);
                        let (dst, src0, src1) = self.storage.get_triple_mut(target_slot, s0_slot, s1_slot);
                        self.kernel.xor_2_inplace(dst, src0, src1);
                    }
                }
            }
            3 => {
                let s0 = list_id[0];
                let s1 = list_id[1];
                let s2 = list_id[2];
                //这里可能得加一段s0,s1,s2是否不相等的判断，但由于逻辑太复杂并且与下文重复也可以不加
                if let (Some(s0_slot), Some(s1_slot), Some(s2_slot)) = (
                    self.storage.slot_for_id_opt(s0),
                    self.storage.slot_for_id_opt(s1),
                    self.storage.slot_for_id_opt(s2),
                ) {
                    //这里得加一段三个slots是否不相等的判断
                    let slots = [target_slot, s0_slot, s1_slot, s2_slot];
                    if slots
                        .iter()
                        .any(|&s| slots.iter().filter(|&&t| t == s).count() > 1)
                    {
                        // Overlap or duplicate: fall back to sequential XOR.
                        if target_slot != s0_slot {
                            let (dst, src) = self.storage.get_pair_mut(target_slot, s0_slot);
                            self.kernel.xor_inplace(dst, src);
                        }
                        if target_slot != s1_slot {
                            let (dst, src) = self.storage.get_pair_mut(target_slot, s1_slot);
                            self.kernel.xor_inplace(dst, src);
                        }
                        if target_slot != s2_slot {
                            let (dst, src) = self.storage.get_pair_mut(target_slot, s2_slot);
                            self.kernel.xor_inplace(dst, src);
                        }
                        return;
                    }

                    // self.storage
                    //     .xor_three_slots(target_slot, s0_slot, s1_slot, s2_slot);
                    let (dst, src0, src1, src2) =
                        self.storage
                            .get_quad_mut(target_slot, s0_slot, s1_slot, s2_slot);
                    self.kernel.xor_3_inplace(dst, src0, src1, src2);
                }
            }
            _ => {
                for &id in list_id {
                    if let Some(src_slot) = self.storage.slot_for_id_opt(id) {
                        if src_slot != target_slot {
                            let (dst, src) = self.storage.get_pair_mut(target_slot, src_slot);
                            self.kernel.xor_inplace(dst, src);
                        }
                    }
                }
            }
        }
    }

    fn broadcast_add(&mut self, source_id: usize, target_ids: &[usize]) {
        let src_slot = self.storage.slot_for_id(source_id);
        for &target_id in target_ids {
            let target_slot = self.storage.slot_for_id(target_id);
            if src_slot == target_slot {
                continue;
            }
            let (dst, src) = self.storage.get_pair_mut(target_slot, src_slot);
            self.kernel.xor_inplace(dst, src);
        }
    }

    fn mul_add(&mut self, source_id: usize, scalar: u8, target_id: usize) {
        let target_slot = self.storage.slot_for_id(target_id);
        let src_slot = self.storage.slot_for_id(source_id);
        match scalar {
            // 0 => self.storage.slot_slice_mut(target_slot).fill(0),
            0 => {},
            1 => self.add_to_vector(&[source_id], target_id),
            _ => {
                let gf = self
                    .gf256
                    .as_ref()
                    .expect("GF(256) is not set on SlabDataOperator");
                if src_slot == target_slot {
                    let dst = self.storage.slot_slice_mut(target_slot);
                    for b in dst.iter_mut() {
                        *b ^= gf.mul_lookup(scalar, *b);
                    }
                } else {
                    let (dst, src) = self.storage.get_pair_mut(target_slot, src_slot);

                    let shuffle_table = match (
                        self.low_tables.as_ref(),
                        self.high_tables.as_ref(),
                    ) {
                        (Some(low_tables), Some(high_tables)) => Some((
                            &low_tables[scalar as usize],
                            &high_tables[scalar as usize],
                        )),
                        _ => None,
                    };
                    self.kernel.mul_add_inplace(gf, dst, src, scalar, shuffle_table);
                }
            }
        }
    }

    fn move_to(&mut self, src_id: usize, target_id: usize) {
        self.storage.move_id(src_id, target_id);
    }

    fn copy_to(&mut self, src_id: usize, target_id: usize) {
        self.storage.copy_id(src_id, target_id);
    }

    fn remove(&mut self, id: usize) {
        self.storage.remove_id(id);
    }
}

impl DataOperator for SlabDataOperator {
    fn config_finite_field(&mut self, pp: u16) {
        if pp == GF2_FIELD_POLY {
            self.gf256 = None;
            self.low_tables = None;
            self.high_tables = None;
            return;
        }
        if self
            .gf256
            .as_ref()
            .is_some_and(|gf| gf.primitive_polynomial() == pp)
        {
            return;
        }
        self.gf256 = Some(GF256::new_with_primitive_polynomial(pp));
        if self.kernel.kernel_kind().is_simd() {
            let (low_tables, high_tables) = 
                Self::build_mul_shuffle_table(self.gf256.as_ref().unwrap());
            self.low_tables = Some(low_tables);
            self.high_tables = Some(high_tables);
        }
    }

    fn config_finite_field_from(&mut self, gf: &GF256) {
        if self
            .gf256
            .as_ref()
            .is_some_and(|f| f.primitive_polynomial() == gf.primitive_polynomial())
        {
            return;
        }

        if self.kernel.kernel_kind().is_simd() {
            let (low_tables, high_tables) = 
                Self::build_mul_shuffle_table(&gf);
            self.low_tables = Some(low_tables);
            self.high_tables = Some(high_tables);
        }
        
        self.gf256 = Some(gf.clone());
    }

    fn insert_vector(&mut self, src: &[u8], data_id: usize) {
        self.storage.insert_by_id(data_id, src);
    }

    fn get_vector(&self, data_id: usize) -> &[u8] {
        self.storage.get_by_id(data_id)
    }

    fn execute(&mut self, operation: &Operation) {
        match operation {
            Operation::EnsureZero { list_id } => self.ensure_zero(list_id),
            Operation::EnsureZeroOne { id } => self.storage.ensure_zero_by_id(*id),
            Operation::MultiplyAlpha { id } => self.multiply_alpha(*id),
            Operation::MultiplyScalar { scalar, id } => self.multiply_scalar(*scalar, *id),
            Operation::AddOneToVector { src_id, target_id } => {
                self.add_to_vector(&[*src_id], *target_id);
            }
            Operation::AddTwoToVector { s0, s1, target_id } => {
                self.add_to_vector(&[*s0, *s1], *target_id);
            }
            Operation::AddThreeToVector {
                s0,
                s1,
                s2,
                target_id,
            } => {
                self.add_to_vector(&[*s0, *s1, *s2], *target_id);
            }
            Operation::AddToVector { list_id, target_id } => {
                self.add_to_vector(list_id, *target_id);
            }
            Operation::BroadcastAdd { src_id, target_ids } => {
                self.broadcast_add(*src_id, target_ids);
            }
            Operation::MulAdd {
                src_id,
                scalar,
                target_id,
            } => self.mul_add(*src_id, *scalar, *target_id),
            Operation::MoveTo { src_id, target_id } => self.move_to(*src_id, *target_id),
            Operation::CopyTo { src_id, target_id } => self.copy_to(*src_id, *target_id),
            Operation::Remove { id } => self.remove(*id),
            Operation::InfoCodedVector { .. } => {}
        }
    }
}
