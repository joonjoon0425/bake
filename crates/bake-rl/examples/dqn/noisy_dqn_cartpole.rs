use bake_rl::env::wrapper::BatchedRecordEpisodeStatistics;
use bake_rl::prelude::*;
use bake_rl::algorithm::deep::nn::layer::noisy_linear::*;
use bake_rl::env::collections::gym::BatchedGymnasiumEnvironmentConfig;
use bake_rl::logger::{CsvSink, JsonLineSink, LogCollector, StdoutSink};
use bake_rl::scheduler::{LinearScheduler, Scheduler};

use std::time::Instant;

use burn::prelude::*;
// use burn::nn::*;
use burn::nn::activation::{Activation, ActivationConfig};
use burn::optim::*;

pub fn main() {
    let s = Instant::now();

    let seed = 140;
    let device = Device::default();
    device.seed(seed);
    let today = chrono::offset::Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
    let log_dir = format!("logs/dqn/noisy_dqn_cartpole/{}", today);
    std::fs::DirBuilder::new().recursive(true).create(&log_dir).unwrap();

    let log_dir = std::path::Path::new(&log_dir);

    let mut collector = LogCollector::new();
    let stdout = StdoutSink::new("NoisyNet DQN - CartPole Log");
    let json = JsonLineSink::new(&log_dir.join("log.jsonl")).unwrap();
    let csv = CsvSink::new(&log_dir.join("log.csv"), &["ep/reward_mean", "ep/length_mean", "ep/time_mean", "loss", "q_mean", "td_error_abs_mean", "elapsed time", "weight_std0", "weight_std1"]).unwrap();
    let mut sink = (stdout, json, csv);

    let n_envs = 1;
    
    let env = BatchedGymnasiumEnvironmentConfig::cart_pole().init(n_envs, &device);
    let env = BatchedRecordEpisodeStatistics::new(env, 100);

    let state = DoubleDQNState { gamma: 0.99, loss_fn: LossFn::MseLoss };
    let mut online = TestNet::new(vec![env.obs_space().shape()[1], 84, 64, env.action_space().n()], ActivationConfig::Relu, &device);
    let mut target = online.clone();
    let lr = 1e-3;
    let mut opt = AdamConfig::new().init();
    
    let mut tape = BatchedTape::new(env, true);

    let mut exploration = BatchedEpsilonGreedy::new(1.0);
    let mut buffer = ReplayBuffer::with_uniform_sampler(50000, n_envs, &device);

    let total_steps = 600000;
    let warmup = 10000;
    let update_freq = 10;
    let sync_freq = 500;
    let batch_size = 128;

    let eps_sch = LinearScheduler::new(1.0, 0.05, total_steps, 0.25);

    for count in 0..total_steps {
        // for action mask check, line 70
        // let constraint = tape.constraint.clone();
        online.reset_noise();
        let action = online.action(&mut exploration, tape.obs.clone(), tape.constraint.clone());
        let (batch, _) = tape.step(action.clone());

        buffer.push(batch);

        if count >= warmup && count % update_freq == 0 && let Some(sample) = buffer.sample(batch_size) {
            online.reset_noise();
            target.reset_noise();
            let (net, loss) = double_dqn_loss(&state, online, &target, sample.sample, sample.info);
            online = net.update(loss.clone(), lr, &mut opt);
            // log
            collector.record(2, "loss", loss.loss);
            collector.record(2, "q_mean", loss.q_mean);
            collector.record(2, "td_error_abs_mean", loss.td_error.abs().mean());
        }

        if count % sync_freq == 0 {
            target = online.clone();
        }
        
        if count % 5000 == 0 {
            // log
            collector.record(1, "ep/reward_mean", tape.env().reward_mean());
            collector.record(1, "ep/length_mean", tape.env().length_mean());
            collector.record(1, "ep/time_mean", tape.env().time_mean());
            collector.record(5, "elapsed time", s.elapsed().as_secs_f64());
            collector.record(4, "weight_std0", online.linear[0].weight_std.val().abs().mean());
            collector.record(4, "weight_std1", online.linear[1].weight_std.val().abs().mean());
            collector.dump_to(count, &mut sink).expect("unexpected error while logging to stdout");
            
            if count % 100000 == 0 {
                online.clone().into_record().save(&log_dir.join(format!("model_{count}.bpk"))).unwrap();
            }
        }

        *exploration.epsilon_mut() = eps_sch.value(count);
    }

    online.clone().into_record().save(&log_dir.join(format!("model_{}.bpk", total_steps - 1))).unwrap();
}


#[derive(Module, Debug)]
pub struct TestNet {
    pub linear: Vec<NoisyLinear>,
    pub activation: Activation
}

#[qnet]
impl TestNet {
    pub fn new(dims: Vec<usize>, activation: ActivationConfig, device: &Device) -> Self {
        let n = dims.len();
        let mut lv = Vec::with_capacity(n);
        for i in 0..(n - 1) {
            lv.push(NoisyLinearConfig::new(dims[i], dims[i + 1]).init(device));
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

impl NoiseReset for TestNet {
    fn reset_noise(&mut self) {
        for l in &mut self.linear {
            l.reset_noise();
        }
    }
}