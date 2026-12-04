//! implementation of minimum tree for prioritized sampler

use burn::prelude::*;
use crate::kernel::min_tree_ops::min_tree_update;

/// implementation of minimum tree with `burn::Tensor`
pub struct MinTree {
    size: usize,
    /// the smallest power of 2 greater than `size`
    bound: usize,
    tree: Tensor<1>,
    #[allow(unused)]
    device: Device,
    depth: usize,
}

impl MinTree {
    /// create new `SumTree`
    pub fn new(size: usize, device: &Device) -> Self {
        let mut bound = 1;
        let mut depth = 1;
        while bound < size { bound *= 2; depth += 1; }
        
        let tree = Tensor::full([2 * bound], f32::INFINITY, device);

        Self {
            size,
            bound,
            depth,
            tree,
            device: device.clone()
        }
    }

    #[allow(unused)]
    pub fn len(&self) -> usize { self.size }

    pub fn min(&self) -> Tensor<1> { self.tree.clone().slice(s![1]) }

    /// update priority (values)
    /// - indices: index of update values (index should be given as if the data structure was a normal list)
    /// - values: values which will be switched with original values corresponfing to the indices
    pub fn update(&mut self, indices: Tensor<1, Int>, values: Tensor<1>) {
        debug_assert!(
            indices.clone().greater_equal_elem(0).all().into_scalar()
            && 
            indices.clone().lower_elem(self.size as u64).all().into_scalar(),
            "MinTree::update: indices must be in [0, size)"
        );
        // custom kernel!
        self.tree.inplace(|tree| min_tree_update(tree, indices, values, self.size as u32, self.bound as u32, self.depth as u32));
    }
}