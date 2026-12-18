use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use nlptoolkit_datastructure::counter_hash_map::CounterHashMap;
use nlptoolkit_math::matrix::Matrix;
use crate::hmm_state::HmmState;

pub struct HmmBase<State, Symbol>{
    pub transition_probabilities: Matrix,
    pub state_indexes: HashMap<State, usize>,
    pub states: Vec<HmmState<State, Symbol>>,
    pub state_count: usize,
}

pub trait Hmm<State, Symbol> {
    fn base(&self) -> &HmmBase<State, Symbol>;
    fn calculate_transition_probabilities(&self, observations: Vec<Vec<State>>) -> Matrix;
    fn viterbi(&self, s: Vec<Symbol>) -> Vec<State>;
}

impl<State, Symbol> HmmBase<State, Symbol> where
    State: Eq + Hash + Clone,
    Symbol: Eq + Hash + Clone,{

    pub fn new(states_set: HashSet<State>, observations: &Vec<Vec<State>>, emitted_symbols: &Vec<Vec<Symbol>>) -> Self {
        let state_count = states_set.len();
        let mut state_indexes = HashMap::with_capacity(state_count);
        let mut states = Vec::with_capacity(state_count);
        let mut i = 0;
        for state in &states_set {
            state_indexes.insert(state.clone(), i);
            i = i + 1;
        }
        for state in &states_set {
            let emission_probabilities = Self::calculate_emission_probabilities(&state, observations, emitted_symbols);
            states.push(HmmState::new(state.clone(), emission_probabilities));
        }
        Self {
            transition_probabilities: Matrix::new(state_count, state_count),
            state_indexes,
            states,
            state_count,
        }
    }

    /// calculateEmissionProbabilities calculates the emission probabilities for a specific state. The method takes the state,
    /// an array of observations (which also consists of an array of states) and an array of instances (which also consists
    /// of an array of emitted symbols).
    ///
    /// # Arguments
    ///
    /// * `state`: The state for which emission probabilities will be calculated.
    /// * `observations`: An array of instances, where each instance consists of an array of states.
    /// * `emitted_symbols`: An array of instances, where each instance consists of an array of symbols.
    ///
    /// returns: HashMap<Symbol, f64, RandomState, Global> A {@link HashMap} Emission probabilities for a single state. Contains a probability for each symbol emitted.
    ///
    pub fn calculate_emission_probabilities(state: &State, observations: &Vec<Vec<State>>, emitted_symbols: &Vec<Vec<Symbol>>) -> HashMap<Symbol, f64> {
        let mut counts : CounterHashMap<Symbol> = CounterHashMap::new();
        let mut emission_probabilities = HashMap::new();
        for i in 0..observations.len() {
            let observation_vector = &observations[i];
            let emitted_symbol_vector = &emitted_symbols[i];
            for j in 0.. observation_vector.len() {
                let current_state = &observation_vector[j];
                let current_symbol = &emitted_symbol_vector[j];
                if current_state == state {
                    counts.put(current_symbol.clone());
                }
            }
        }
        let sum = counts.sum_of_counts();
        for symbol in counts.keys(){
            emission_probabilities.insert(symbol.clone(), counts.count(symbol) as f64 / sum as f64);
        }
        emission_probabilities
    }

    /// safeLog calculates the logarithm of a number. If the number is less than 0, the logarithm is not defined, therefore
    /// the function returns -Infinity.
    ///
    /// # Arguments
    ///
    /// * `x`: Input number
    ///
    /// returns: f64 the logarithm of x. If x less than 0 return -infinity.
    ///
    pub fn safe_log(x: f64) -> f64{
        if x <= 0.0{
            i32::MIN as f64
        } else {
            x.ln()
        }
    }
}