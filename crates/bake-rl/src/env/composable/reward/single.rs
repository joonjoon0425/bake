//! reward manager

use std::borrow::Cow;
use std::collections::BTreeMap;

/// `RewardManager` struct
/// - holds reward terms and computes weighted sum of terms
#[derive(Debug)]
pub struct RewardManager<Ctx> {
    terms: BTreeMap<Cow<'static, str>, RewardTerm<Ctx>>
}

impl<Ctx> RewardManager<Ctx> {
    /// create new `RewardManager`
    pub fn new() -> Self {
        Self {
            terms: BTreeMap::new()
        }
    }

    /// compute the weighted sum of terms
    pub fn reward(&self, ctx: &Ctx) -> f32 {
        let mut sum = 0f32;
        for (_, term) in &self.terms {
            sum += (term.kernel)(&ctx) * term.weight;
        }
        sum
    }

    /// compute the weighted sum of terms and returns the value of individual terms
    /// # Return
    /// - pair (the weighted reward, `BTreeMap` holding each computed reward value (weight applied))
    pub fn reward_and_individual_value(&self, ctx: &Ctx) -> (f32, BTreeMap<Cow<'static, str>, f32>) {
        let mut values = BTreeMap::new();
        let mut sum = 0f32;
        for (key, term) in &self.terms {
            let value = (term.kernel)(&ctx) * term.weight;
            sum += value;
            values.insert(key.clone(), value);
        }
        (sum, values)
    }

    /// get the term
    pub fn get_term(&self, key: &str) -> Option<&RewardTerm<Ctx>> {
        self.terms.get(key)
    }

    /// get the mutable reference of term
    pub fn get_term_mut(&mut self, key: &str) -> Option<&mut RewardTerm<Ctx>> {
        self.terms.get_mut(key)
    }

    /// add new term
    pub fn insert_term(&mut self, key: impl Into<Cow<'static, str>>, kernel: fn(&Ctx) -> f32, weight: f32) -> Option<RewardTerm<Ctx>> {
        let value = RewardTerm { kernel, weight };
        self.terms.insert(key.into(), value)
    }

    /// remove term
    pub fn remove_term(&mut self, key: &str) -> Option<RewardTerm<Ctx>> {
        self.terms.remove(key)
    }

    /// get the whole terms as iterator
    pub fn iter(&self) -> impl Iterator<Item = (&Cow<'static, str>, &RewardTerm<Ctx>)> {
        self.terms.iter()
    }
}

/// `RewardTerm` struct
/// - takes closure for computation of reward (or penalty)
/// - holds weight
#[derive(Debug)]
pub struct RewardTerm<Ctx> {
    /// kernel which computes the reward
    pub kernel: fn(&Ctx) -> f32,
    /// weight which is multiplied to reward
    pub weight: f32,
}

#[cfg(test)]
mod test {
    use crate::env::composable::reward::RewardManager;

    struct DummyCtx {
        pub a1: f32,
        pub a2: f32,
        pub a3: f32
    }

    fn ctx() -> DummyCtx {
        DummyCtx { a1: 1.0, a2: 2.0, a3: 3.0 }
    }

    #[test]
    fn compute_reward() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let ctx = ctx();
        rew.insert_term("a1", |ctx| { ctx.a1 }, 0.2);
        rew.insert_term("a2", |ctx| { ctx.a2 }, 0.4);
        rew.insert_term("a3", |ctx| { ctx.a3 }, 0.8);

        let computed = rew.reward(&ctx);
        assert!((computed - 3.4).abs() < 1e-5);
    }

    #[test]
    fn modify_term() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let ctx = ctx();
        rew.insert_term("a1", |ctx| { ctx.a1 }, 0.2);
        rew.insert_term("a2", |ctx| { ctx.a2 }, 0.4);
        rew.insert_term("a3", |ctx| { ctx.a3 }, 0.8);

        rew.get_term_mut("a1").unwrap().weight = 0.0;

        let computed = rew.reward(&ctx);
        assert!((computed - 3.2).abs() < 1e-5);
    }

    #[test]
    fn remove_term() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let ctx = ctx();
        rew.insert_term("a1", |ctx| { ctx.a1 }, 0.2);
        rew.insert_term("a2", |ctx| { ctx.a2 }, 0.4);
        rew.insert_term("a3", |ctx| { ctx.a3 }, 0.8);

        rew.remove_term("a3");

        let computed = rew.reward(&ctx);
        assert!((computed - 1.0).abs() < 1e-5);
    }

    #[test]
    fn modify_ctx() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let mut ctx = ctx();
        rew.insert_term("a1", |ctx| { ctx.a1 }, 0.2);
        rew.insert_term("a2", |ctx| { ctx.a2 }, 0.4);
        rew.insert_term("a3", |ctx| { ctx.a3 }, 0.8);

        ctx.a3 = -3.0;

        let computed = rew.reward(&ctx);
        assert!((computed + 1.4).abs() < 1e-5);
    }

    #[test]
    fn individual() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let ctx = ctx();
        rew.insert_term("a1", |ctx| { ctx.a1 }, 0.2);
        rew.insert_term("a2", |ctx| { ctx.a2 }, 0.4);
        rew.insert_term("a3", |ctx| { ctx.a3 }, 0.8);

        let (computed, indiv) = rew.reward_and_individual_value(&ctx);

        assert!((computed - 3.4).abs() < 1e-5);
        assert!((indiv["a1"] - 0.2).abs() < 1e-5);
        assert!((indiv["a2"] - 0.8).abs() < 1e-5);
        assert!((indiv["a3"] - 2.4).abs() < 1e-5);

        let keys: Vec<_> = indiv.keys().cloned().collect();
        assert_eq!(keys, ["a1", "a2", "a3"]);
    }

    #[test]
    fn mixed() {
        let mut rew = RewardManager::<DummyCtx>::new();
        let mut ctx = ctx();
        rew.insert_term("rew1", |ctx| { ctx.a1 + ctx.a2 }, 0.2);
        rew.insert_term("rew2", |ctx| { ctx.a2 - ctx.a3 }, -0.4);
        rew.insert_term("rew3", |ctx| { ctx.a1 * ctx.a2 }, 0.8);

        // compute
        let computed = rew.reward(&ctx);
        assert!((computed - 2.6).abs() < 1e-5);
        
        ctx.a1 = -1.0; 
        ctx.a2 = -4.0;
        // compute
        let computed = rew.reward(&ctx);
        assert!((computed - 5.0).abs() < 1e-5);

        rew.remove_term("rew1");

        let (computed, values) = rew.reward_and_individual_value(&ctx);
        assert!((computed - 6.0).abs() < 1e-5);
        let keys: Vec<_> = values.keys().cloned().collect();
        assert_eq!(keys, ["rew2", "rew3"]);
    }
}