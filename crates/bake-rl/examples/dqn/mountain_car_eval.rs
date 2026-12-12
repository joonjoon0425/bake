use bake_rl::prelude::*;
use bake_rl::env::collections::gym::BatchedGymnasiumEnvironmentConfig;

use burn::prelude::*;
use burn::nn::*;
use burn::nn::activation::{Activation, ActivationConfig};

pub fn main() {
    let args = std::env::args();
    let args = args.take(2).collect::<Vec<String>>();
    let model_path = args.get(1).expect("pass the path of model checkpoint to run the example");
    // evaluation
    let device = Device::flex();
    let env = BatchedGymnasiumEnvironmentConfig::mountain_car().kwarg("render_mode", "human").seed(10).init(1, &device);
    let model = TestNet::new(vec![env.obs_space().shape()[1], 84, 64, env.action_space().n()], ActivationConfig::Relu, &device);
    let model = model.load_file(model_path);
    let mut tape = BatchedTape::new(env, false);
    let mut eval = BatchedGreedy;
    for _ in 0..5 {
        loop {
            let action = model.action(&mut eval, tape.obs.clone(), tape.constraint.clone());
            tape.step(action);
            if tape.done().clone().into_scalar() {
                tape.reset(None);
                break;
            }
        }
    }
}

#[derive(Module, Debug)]
pub struct TestNet {
    linear: Vec<Linear>,
    activation: Activation
}

#[qnet]
impl TestNet {
    pub fn new(dims: Vec<usize>, activation: ActivationConfig, device: &Device) -> Self {
        let n = dims.len();
        let mut lv = Vec::with_capacity(n);
        for i in 0..(n - 1) {
            lv.push(LinearConfig::new(dims[i], dims[i + 1]).init(device));
        }
        Self {
            linear: lv,
            activation: activation.init(device),
        }
    }

    pub fn forward(&self, mut obs: Tensor<2>) -> Tensor<2> {
        let n = self.linear.len();
        for i in 0..(n - 1) {
            obs = self.activation.forward(self.linear[i].forward(obs));
        }
        obs = self.linear[n - 1].forward(obs);
        obs
        // self.linear[n - 1].forward(obs)
    }
}