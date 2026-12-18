use std::collections::{HashMap, HashSet};
use nlptoolkit_math::matrix::Matrix;
use nlptoolkit_math::vector::Vector;
use crate::hmm::{Hmm, HmmBase};
use std::hash::Hash;

pub struct Hmm2<State, Symbol> {
    base: HmmBase<State, Symbol>,
    pi: Matrix,
}

impl<State, Symbol> Hmm2<State, Symbol>
where
    State: Eq + Hash + Clone,
    Symbol: Eq + Hash + Clone,
{
    /// A constructor of {@link Hmm2} class which takes a {@link Set} of states, an array of observations (which also
    /// consists of an array of states) and an array of instances (which also consists of an array of emitted symbols).
    /// The constructor calls its super method to calculate the emission probabilities for those states.
    ///
    /// # Arguments
    ///
    /// * `states`: A {@link Set} of states, consisting of all possible states for this problem.
    /// * `observations`: An array of instances, where each instance consists of an array of states.
    /// * `emitted_symbols`: An array of instances, where each instance consists of an array of symbols.
    ///
    /// returns: Hmm2<State, Symbol>
    ///
    pub fn new(states: HashSet<State>, observations: &Vec<Vec<State>>, emitted_symbols: &Vec<Vec<Symbol>>) -> Self {
        let base = HmmBase::new(states, observations, emitted_symbols);
        let pi = Self::calculate_pi(base.state_count, &base.state_indexes, observations);
        let mut hmm2 = Self { base, pi };
        hmm2.base.transition_probabilities = hmm2.calculate_transition_probabilities(observations.clone());
        hmm2
    }

    /// calculatePi calculates the prior probability matrix (initial probabilities for each state combinations)
    /// from a set of observations. For each observation, the function extracts the first and second states in
    /// that observation.  Normalizing the counts of the pair of states returns us the prior probabilities for each
    /// pair of states.
    ///
    /// # Arguments
    ///
    /// * `state_count`: Number of states in the Hmm
    /// * `state_indexes`: Indexes of the states in Hmm
    /// * `observations`: A set of observations used to calculate the prior probabilities.
    ///
    /// returns: Matrix
    ///
    fn calculate_pi(state_count: usize, state_indexes: &HashMap<State, usize>, observations: &Vec<Vec<State>>) -> Matrix {
        let mut pi = Matrix::new(state_count, state_count);
        for observation in observations {
            let first = state_indexes.get(&observation[0]).unwrap();
            let second = state_indexes.get(&observation[1]).unwrap();
            pi.increment(*first, *second);
        }
        pi.columnwise_normalize();
        pi
    }

    /// logOfColumn calculates the logarithm of each value in a specific column in the transition probability matrix.
    ///
    /// # Arguments
    ///
    /// * `column`: Column index of the transition probability matrix.
    ///
    /// returns: Vector A vector consisting of the logarithm of each value in the column in the transition probability matrix.
    ///
    fn log_of_column(&self, column: usize) -> Vector {
        let mut result = Vector::initialize_same(0, 0.0);
        for i in 0..self.base.state_count {
            let val = self.base.transition_probabilities.get_value(i, column);
            result.add(HmmBase::<State, Symbol>::safe_log(val));
        }
        result
    }
}

impl<State, Symbol> Hmm<State, Symbol> for Hmm2<State, Symbol>
where
    State: Eq + Hash + Clone,
    Symbol: Eq + Hash + Clone,
{
    fn base(&self) -> &HmmBase<State, Symbol> {
        &self.base
    }

    /// calculateTransitionProbabilities calculates the transition probabilities matrix from each state to another state.
    /// For each observation and for each transition in each observation, the function gets the states. Normalizing the
    /// counts of the three of states returns us the transition probabilities.
    ///
    /// # Arguments
    ///
    /// * `observations`: A set of observations used to calculate the transition probabilities.
    ///
    /// returns: Matrix
    ///
    fn calculate_transition_probabilities(&self, observations: Vec<Vec<State>>) -> Matrix {
        let state_count = self.base.state_count;
        let mut transition_probabilities = Matrix::new(state_count * state_count, state_count);

        for current in &observations {
            for j in 0..current.len() - 2 {
                let from1 = self.base.state_indexes[&current[j]];
                let from2 = self.base.state_indexes[&current[j + 1]];
                let to = self.base.state_indexes[&current[j + 2]];
                transition_probabilities.increment(from1 * state_count + from2, to);
            }
        }
        transition_probabilities.columnwise_normalize();
        transition_probabilities
    }

    /// viterbi calculates the most probable state sequence for a set of observed symbols.
    ///
    /// # Arguments
    ///
    /// * `s`: A set of observed symbols.
    ///
    /// returns: Vec<State, Global> The most probable state sequence as an {@link ArrayList}.
    ///
    fn viterbi(&self, s: Vec<Symbol>) -> Vec<State> {
        let sequence_length = s.len();
        let state_count = self.base.state_count;
        let mut gamma = Matrix::new(sequence_length, state_count * state_count);
        let mut phi = Matrix::new(sequence_length, state_count * state_count);
        let mut qs = Vector::initialize_same(sequence_length, 0.0);
        // Initialize
        let emission1 = &s[0];
        let emission2 = &s[1];
        for i in 0..state_count {
            for j in 0..state_count {
                let observation_likelihood = self.base.states[i].get_emit_prob(emission1.clone()) * self.base.states[j].get_emit_prob(emission2.clone());
                let log_pi = HmmBase::<State, Symbol>::safe_log(self.pi.get_value(i, j));
                let log_emit = HmmBase::<State, Symbol>::safe_log(observation_likelihood);
                gamma.set_value(1, i * state_count + j, log_pi + log_emit);
            }
        }
        // Iterate Dynamic Programming
        for t in 2..sequence_length {
            let emission = &s[t];
            for j in 0..state_count * state_count {
                let mut current = self.log_of_column(j);
                let previous =  gamma.get_row_vector(t - 1).skip_vector(state_count, j / state_count);
                current.add_vector(&previous);
                let max_index = current.max_index();
                let observation_likelihood = self.base.states[j % state_count].get_emit_prob(emission.clone());
                let log_emit = HmmBase::<State, Symbol>::safe_log(observation_likelihood);
                gamma.set_value(t, j, current.get_value(max_index) + log_emit);
                phi.set_value(t, j, (max_index * state_count) as f64 + (j / state_count) as f64);
            }
        }
        // Backtrack pointers
        let mut result = Vec::with_capacity(sequence_length);
        qs.set_value(sequence_length - 1, gamma.get_row_vector(sequence_length - 1).max_index() as f64);
        let last_state_idx = qs.get_value(sequence_length - 1) as usize;
        result.insert(0, self.base.states[last_state_idx % state_count].get_state().clone());
        for i in (1..sequence_length - 1).rev() {
            qs.set_value(i, phi.get_value(i + 1, qs.get_value(i + 1) as usize));
            result.insert(0, self.base.states[qs.get_value(i) as usize % state_count].get_state().clone());
        }
        result.insert(0, self.base.states[qs.get_value(1) as usize / state_count].get_state().clone());
        result
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use crate::hmm2::Hmm2;
    use crate::hmm::Hmm;

    #[test]
    fn test_viterbi() {
        let states : HashSet<&str> = HashSet::from_iter(vec!["HOT", "COLD"]);
        let observations : Vec<Vec<&str>> = vec![
            Vec::from_iter(vec!["HOT", "HOT", "HOT"]), Vec::from_iter(vec!["HOT", "COLD", "COLD", "COLD"]),
            Vec::from_iter(vec!["HOT", "COLD", "HOT", "COLD"]), Vec::from_iter(vec!["COLD", "COLD", "COLD", "HOT", "HOT"]),
            Vec::from_iter(vec!["COLD", "HOT", "HOT", "COLD", "COLD"])];
        let emitted_symbols : Vec<Vec<i32>> = vec![
            Vec::from_iter(vec![3, 2, 3]), Vec::from_iter(vec![2, 2, 1, 1]),
            Vec::from_iter(vec![3, 1, 2, 1]), Vec::from_iter(vec![3, 1, 2, 2, 3]),
            Vec::from_iter(vec![1, 2, 3, 2, 1])];
        let hmm1 : Hmm2<&str, i32> = Hmm2::new(states, &observations, &emitted_symbols);
        let mut observed : Vec<i32> = vec![1, 1, 1, 1, 1, 1];
        let mut observed_states = hmm1.viterbi(observed);
        assert_eq!(observed_states, vec!["COLD", "COLD", "COLD", "COLD", "COLD", "COLD"]);
        observed = vec![1, 2, 3, 3, 2, 1];
        observed_states = hmm1.viterbi(observed);
        assert_eq!(observed_states, vec!["COLD", "HOT", "HOT", "HOT", "HOT", "COLD"]);
        observed = vec![3, 3, 3, 3, 3, 3];
        observed_states = hmm1.viterbi(observed);
        assert_eq!(observed_states, vec!["HOT", "HOT", "HOT", "HOT", "HOT", "HOT"]);
    }
}