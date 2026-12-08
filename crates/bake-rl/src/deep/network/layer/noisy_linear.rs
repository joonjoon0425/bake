//! Noisy linear layer for NoisyNet-algorithms
//! 

use burn::{Tensor, linalg::outer, module::{Module, Param}, tensor::{Device, Distribution, TensorData, module::linear}};

/// configuration for `NoisyLinear` layer
#[derive(Debug, Clone)]
pub struct NoisyLinearConfig {
    /// input dimension of `NoisyLinear` layer
    pub d_input: usize,
    /// output dimension of `NoisyLinear` layer
    pub d_output: usize,
}

impl NoisyLinearConfig {
    /// create new `NoisyLinearConfig`
    pub fn new(d_input: usize, d_output: usize) -> Self { Self { d_input, d_output } }

    /// initialize layer
    pub fn init(self, device: &Device) -> NoisyLinear {
        let (d_input, d_output) = (self.d_input, self.d_output);
        let std_size = 0.5f64;
        let range = 1f64 / (d_input as f64).sqrt();
        let weight_mean = Tensor::random([d_input, d_output], Distribution::Uniform(-range, range), device);
        let bias_mean = Tensor::random([d_output], Distribution::Uniform(-range, range), device);
        let weight_std = Tensor::from_data(TensorData::new(vec![range * std_size; d_input * d_output], [d_input, d_output]), device);
        let bias_std = Tensor::from_data(TensorData::new(vec![range * std_size; d_output], [d_output]), device);

        let input_noise = Tensor::random([d_input], Distribution::Normal(0f64, 1f64), device);
        let output_noise = Tensor::random([d_output], Distribution::Normal(0f64, 1f64), device);
        let input_noise = input_noise.clone().sign() * input_noise.abs().sqrt();
        let output_noise = output_noise.clone().sign() * output_noise.abs().sqrt();

        NoisyLinear {
            weight_mean: Param::from_tensor(weight_mean),
            weight_std: Param::from_tensor(weight_std),
            bias_mean: Param::from_tensor(bias_mean),
            bias_std: Param::from_tensor(bias_std),
            weight_noise: outer(input_noise, output_noise.clone()),
            bias_noise: output_noise
        }
    }
}

/// Implementes a factorised noisy linear layer
#[derive(Module, Debug)]
pub struct NoisyLinear {
    /// mean for weight
    pub weight_mean: Param<Tensor<2>>,
    /// stdandard deviation for weight
    pub weight_std: Param<Tensor<2>>,
    /// mean for bias
    pub bias_mean: Param<Tensor<1>>,
    /// standard deviation for bias
    pub bias_std: Param<Tensor<1>>,
    /// current weight noise
    pub weight_noise: Tensor<2>,
    /// current bias noise
    pub bias_noise: Tensor<1>,
}

impl NoisyLinear {
    /// compute Wx + b
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        linear(
            input,
            self.weight_mean.val() + self.weight_std.val() * self.weight_noise.clone(),
            Some(self.bias_mean.val() + self.bias_std.val() * self.bias_noise.clone())
        )
    }
}

impl NoiseReset for NoisyLinear {
    fn reset_noise(&mut self) {
        let dims = self.weight_noise.dims();
        let device = self.weight_noise.device();
        let input_noise = Tensor::random([dims[0]], Distribution::Normal(0f64, 1f64), &device);
        let output_noise = Tensor::random([dims[1]], Distribution::Normal(0f64, 1f64), &device);

        let input_noise = input_noise.clone().sign() * input_noise.abs().sqrt();
        let output_noise = output_noise.clone().sign() * output_noise.abs().sqrt();

        self.weight_noise = outer(input_noise, output_noise.clone());
        self.bias_noise = output_noise;
    }
}

/// resets the noise
pub trait NoiseReset {
    /// Reset the noise
    fn reset_noise(&mut self);
}