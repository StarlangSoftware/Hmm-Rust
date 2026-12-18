use std::collections::HashMap;

pub struct HmmState<State, Symbol>{
    emission_probabilities: HashMap<Symbol, f64>,
    final_state: State
}

impl<State, Symbol> HmmState<State, Symbol> where
    Symbol: Eq + std::hash::Hash,{

    /// A constructor of HmmState class which takes a State and emission probabilities as inputs and
    /// initializes corresponding class variable with these inputs.
    ///
    /// # Arguments
    ///
    /// * `state`: Data for this state.
    /// * `emission_probabilities`: Emission probabilities for this state
    ///
    /// returns: HmmState<State, Symbol>
    ///
    pub fn new(state: State, emission_probabilities: HashMap<Symbol, f64>) -> HmmState<State, Symbol>{
        HmmState{emission_probabilities, final_state: state}
    }

    /// Accessor method for the state variable.
    ///
    /// returns: State state variable.
    ///
    pub fn get_state(&self) -> &State{
        &self.final_state
    }

    /// getEmitProb method returns the emission probability for a specific symbol.
    ///
    /// # Arguments
    ///
    /// * `symbol`: Symbol for which the emission probability will be get.
    ///
    /// returns: f64 Emission probability for a specific symbol.
    ///
    pub fn get_emit_prob(&self, symbol: Symbol) -> f64{
        *self.emission_probabilities.get(&symbol).unwrap_or(&0.0)
    }
}