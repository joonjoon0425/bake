//! custom kernel for `MinTree`
use burn::backend::{Backend, Dispatch, Flex, backend_extension};
use burn::tensor::DType;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::prelude::*;

/// operations for `MinTree`
#[backend_extension(Flex, Cube: cfg(feature = "cube"), Fusion: cfg(feature = "cube"))]
pub trait MinTreeOps: Backend {
    /// update the `MinTree` with given indices and values
    /// - `bound`: the smallest power of 2 greater than tree size
    #[fusion(dtype = tree, shape = tree)]
    fn min_tree_update(tree: FloatTensor<Self>, indices: IntTensor<Self>, values: FloatTensor<Self>, bound: u32, depth: u32) -> FloatTensor<Self>;
}

impl MinTreeOps for Flex {
    fn min_tree_update(tree: FloatTensor<Self>, indices: IntTensor<Self>, values: FloatTensor<Self>, bound: u32, _depth: u32) -> FloatTensor<Self> {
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

#[cfg(feature = "cube")]
mod cube {
    
    use burn::backend::TensorMetadata;
use burn::backend::cubecl::dtype_to_storage_type;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::DType;

    use burn_cubecl::CubeBackend;
    use burn_cubecl::cubecl;
    use cubecl::prelude::*;
    use burn_cubecl::kernel::into_contiguous;
    
    use super::MinTreeOps;
    
    /// v0: simple kernel, no parallelism
    #[cube(launch)]
    fn min_tree_update_kernel<F: Float, I: Int>(
        tree: &mut Tensor<F>,
        indices: &Tensor<I>,
        values: &Tensor<F>,
        n: u32,
        bound: u32,
        depth: u32,
        #[define(F, I)] _dtypes: [ElemType; 2],
    ) {
        for k in range_stepped(UNIT_POS, n, CUBE_DIM) {
            let i = usize::cast_from(indices[k as usize]) + bound as usize;
            tree[i] = values[k as usize];
        }
        sync_storage();

        for l in 1..depth {
            for k in range_stepped(UNIT_POS, n, CUBE_DIM) {
                let i = usize::cast_from(indices[k as usize]) + bound as usize;
                let p = i >> (l as usize);
                tree[p] = tree[2 * p].min(tree[2 * p + 1]);
            }
            sync_storage();
        }
    }

    impl MinTreeOps for CubeBackend {
        fn min_tree_update(tree: FloatTensor<Self>, indices: IntTensor<Self>, values: FloatTensor<Self>, bound: u32, depth: u32) -> FloatTensor<Self> {
            assert_eq!(tree.dtype, DType::F32, "`min_tree_update`: tree must be f32");
            assert_eq!(values.dtype, DType::F32, "`min_tree_update`: values must be f32");
            assert_eq!(indices.shape()[0], values.shape()[0], "`min_tree_update`: indices and values has different length");

            let n = indices.shape()[0] as u32;

            // Copy-on-Write
            let tree = into_contiguous(tree);
            let tree = if tree.can_mut() { tree } else { tree.copy() };
            
            let indices = into_contiguous(indices);
            let values = into_contiguous(values);
            // tensor dtype to cubecl element type
            let dtypes = [dtype_to_storage_type(tree.dtype), dtype_to_storage_type(indices.dtype)];

            let client = tree.client.clone();
            
            min_tree_update_kernel::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                tree.clone().into_tensor_arg(),
                indices.into_tensor_arg(),
                values.into_tensor_arg(),
                n,
                bound,
                depth,
                dtypes
            );
            tree
        }
    }
}


/// update the `MinTree` with given indices and values
/// - `bound`: the smallest power of 2 greater than tree size
pub fn min_tree_update(tree: Tensor<1>, indices: Tensor<1, Int>, values: Tensor<1>, bound: u32, depth: u32) -> Tensor<1> {
    Tensor::from_dispatch(
        Dispatch::min_tree_update(
            tree.into_dispatch(),
            indices.into_dispatch(),
            values.into_dispatch(),
            bound,
            depth,
        )
    )
}