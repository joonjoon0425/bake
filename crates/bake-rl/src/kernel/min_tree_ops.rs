//! custom kernel for `MinTree`
//! - currently only implemented for `flex` backend
use burn::backend::{Backend, Dispatch, Flex, backend_extension};
use burn::tensor::DType;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::prelude::*;

/// operations for `MinTree`
#[backend_extension(Flex)]
pub trait MinTreeOps: Backend {
    /// update the `MinTree` with given indices and values
    /// - `bound`: the smallest power of 2 greater than tree size
    fn min_tree_update(tree: FloatTensor<Self>, indices: IntTensor<Self>, values: FloatTensor<Self>, bound: u64) -> FloatTensor<Self>;
}

impl MinTreeOps for Flex {
    fn min_tree_update(tree: FloatTensor<Self>, indices: IntTensor<Self>, values: FloatTensor<Self>, bound: u64) -> FloatTensor<Self> {
        let conti = tree.to_contiguous();
        drop(tree);
        let mut tree = conti;
        let indices = indices.to_contiguous();
        let values = values.to_contiguous();
        
        let indices: Vec<usize> = match indices.dtype() {
            DType::I64 => {
                indices.storage::<i64>().iter().map(|&i| i as usize).collect()
            },
            DType::I32 => {
                indices.storage::<i32>().iter().map(|&i| i as usize).collect()
            },
            _ => { panic!("`MinTreeOps::min_tree_update`: indices must be given as Integer type tensor of i64 or i32") }
        };
        let values = values.storage::<f32>().to_vec();
        let t = tree.storage_mut::<f32>();

        for (idx, value) in indices.into_iter().zip(values.into_iter()) {
            let mut i = idx + bound as usize;
            t[i] = value;
            while i > 1 {
                i /= 2;
                let left = t[2 * i];
                let right = t[2 * i + 1];
                t[i] = left.min(right);
            }
        }
        tree
    }
}

/// update the `MinTree` with given indices and values
/// - `bound`: the smallest power of 2 greater than tree size
pub fn min_tree_update(tree: Tensor<1>, indices: Tensor<1, Int>, values: Tensor<1>, bound: u64) -> Tensor<1> {
    Tensor::from_dispatch(
        Dispatch::min_tree_update(
            tree.into_dispatch(),
            indices.into_dispatch(),
            values.into_dispatch(),
            bound
        )
    )
}