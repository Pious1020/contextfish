//! Transparent objective and bounded selectors for the Contextfish JSON protocol.
//!
//! A bundle scores candidate values, 100 points per distinct covered concept, and
//! selected relationship bonuses. Each selected endpoint accumulates bonuses
//! from selected neighbors up to 500; dividing the capped endpoint totals by two
//! counts an ordinary undamped edge once. Requests are limited to 512 candidates,
//! 4,096 relationships, and 8,192 declared conflict references.
//! Beam `stats.nodes` counts attempted successor actions; `stats.states` counts
//! distinct feasible bundles, including the pinned and greedy starting bundles.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

pub const SCHEMA: &str = "contextfish.select.v1";
const COVER_VALUE: u64 = 100;
const RELATIONSHIP_CAP_PER_CANDIDATE: u64 = 500;
const MAX_CANDIDATES: usize = 512;
const MAX_RELATIONSHIPS: usize = 4_096;
const MAX_CONFLICT_REFERENCES: usize = 8_192;

#[derive(Debug, Deserialize)]
struct Request {
    schema: String,
    selector: String,
    budget: u64,
    candidates: Vec<CandidateInput>,
    #[serde(default)]
    relationships: Vec<RelationshipInput>,
    #[serde(default)]
    limits: Limits,
}

#[derive(Debug, Deserialize)]
struct CandidateInput {
    id: String,
    cost: u64,
    value: u64,
    #[serde(default)]
    covers: Vec<String>,
    #[serde(default)]
    mandatory: bool,
    #[serde(default)]
    conflicts: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RelationshipInput {
    a: String,
    b: String,
    bonus: u64,
    #[serde(default)]
    kind: String,
}

#[derive(Debug, Deserialize)]
struct Limits {
    #[serde(default = "default_beam_width")]
    beam_width: usize,
    #[serde(default = "default_max_nodes")]
    max_nodes: usize,
    #[serde(default = "default_deadline_ms")]
    deadline_ms: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            beam_width: default_beam_width(),
            max_nodes: default_max_nodes(),
            deadline_ms: default_deadline_ms(),
        }
    }
}

fn default_beam_width() -> usize {
    16
}
fn default_max_nodes() -> usize {
    10_000
}
fn default_deadline_ms() -> u64 {
    1_000
}

#[derive(Debug, Serialize)]
struct Response {
    schema: &'static str,
    selected: Vec<String>,
    score: u64,
    cost: u64,
    selector: String,
    stats: Stats,
}

#[derive(Debug, Serialize)]
struct Stats {
    candidates: usize,
    feasible_candidates: usize,
    nodes: usize,
    states: usize,
    elapsed_ms: u128,
    timed_out: bool,
}

#[derive(Clone, Debug)]
struct Candidate {
    id: String,
    cost: u64,
    value: u64,
    covers: Vec<String>,
    mandatory: bool,
}

#[derive(Clone, Debug)]
struct Relationship {
    a: usize,
    b: usize,
    bonus: u64,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct State {
    selected: Vec<bool>,
    cost: u64,
    score: u64,
}

struct Problem {
    selector: String,
    budget: u64,
    candidates: Vec<Candidate>,
    relationships: Vec<Relationship>,
    conflicts: Vec<Vec<bool>>,
    conflict_neighbors: Vec<Vec<usize>>,
    mandatory: Vec<bool>,
    limits: Limits,
}

pub fn select_json(input: &str) -> Result<String, String> {
    let request: Request =
        serde_json::from_str(input).map_err(|err| format!("invalid request: {err}"))?;
    let problem = Problem::from_request(request)?;
    let started = Instant::now();
    let (state, nodes, states, timed_out) = match problem.selector_name() {
        "rank" => {
            let state = problem.rank()?;
            (state, 0, 1, false)
        }
        "greedy" => {
            let state = problem.greedy()?;
            (state, 0, 1, false)
        }
        "beam" => problem.beam(started)?,
        _ => unreachable!("selector validated"),
    };
    let selector = problem.selector_name().to_owned();
    let response = Response {
        schema: SCHEMA,
        selected: problem.ids(&state),
        score: state.score,
        cost: state.cost,
        selector,
        stats: Stats {
            candidates: problem.candidates.len(),
            feasible_candidates: problem.feasible_candidate_count(),
            nodes,
            states,
            elapsed_ms: started.elapsed().as_millis(),
            timed_out,
        },
    };
    serde_json::to_string(&response).map_err(|err| format!("failed to encode response: {err}"))
}

impl Problem {
    fn from_request(request: Request) -> Result<Self, String> {
        if request.schema != SCHEMA {
            return Err(format!(
                "unsupported schema {:?}; expected {SCHEMA}",
                request.schema
            ));
        }
        if request.selector != "rank" && request.selector != "greedy" && request.selector != "beam"
        {
            return Err(format!(
                "unknown selector {:?}; expected rank, greedy, or beam",
                request.selector
            ));
        }

        let mut inputs = request.candidates;
        if inputs.len() > MAX_CANDIDATES {
            return Err(format!(
                "candidate count {} exceeds limit {MAX_CANDIDATES}",
                inputs.len()
            ));
        }
        if request.relationships.len() > MAX_RELATIONSHIPS {
            return Err(format!(
                "relationship count {} exceeds limit {MAX_RELATIONSHIPS}",
                request.relationships.len()
            ));
        }
        let conflict_reference_count = inputs
            .iter()
            .try_fold(0_usize, |total, candidate| {
                total.checked_add(candidate.conflicts.len())
            })
            .ok_or_else(|| "conflict reference count overflow".to_string())?;
        if conflict_reference_count > MAX_CONFLICT_REFERENCES {
            return Err(format!(
                "conflict reference count {conflict_reference_count} exceeds limit {MAX_CONFLICT_REFERENCES}"
            ));
        }
        for candidate in &inputs {
            if candidate.id.trim().is_empty() {
                return Err("candidate id must not be empty".to_string());
            }
            if candidate.cost == 0 {
                return Err(format!("candidate {:?} has cost below 1", candidate.id));
            }
        }
        inputs.sort_by(|a, b| a.id.cmp(&b.id));
        for pair in inputs.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(format!("duplicate candidate id {:?}", pair[0].id));
            }
        }
        let ids: Vec<String> = inputs.iter().map(|c| c.id.clone()).collect();
        let id_to_index = ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.as_str(), index))
            .collect::<std::collections::HashMap<_, _>>();

        let mut candidates = Vec::with_capacity(inputs.len());
        let mut conflicts = vec![vec![false; inputs.len()]; inputs.len()];
        let mut conflict_neighbors = vec![Vec::new(); inputs.len()];
        let mut mandatory = Vec::with_capacity(inputs.len());
        for input in inputs {
            let index = id_to_index[input.id.as_str()];
            let mut unique_conflicts = BTreeSet::new();
            for conflict_id in &input.conflicts {
                if !unique_conflicts.insert(conflict_id) {
                    return Err(format!(
                        "candidate {:?} repeats conflict id {:?}",
                        input.id, conflict_id
                    ));
                }
                let Some(&other) = id_to_index.get(conflict_id.as_str()) else {
                    return Err(format!(
                        "candidate {:?} references unknown conflict id {:?}",
                        input.id, conflict_id
                    ));
                };
                if other == index {
                    return Err(format!("candidate {:?} conflicts with itself", input.id));
                }
                conflicts[index][other] = true;
                conflicts[other][index] = true;
                conflict_neighbors[index].push(other);
                conflict_neighbors[other].push(index);
            }
            let mut covers = input.covers;
            covers.sort();
            covers.dedup();
            mandatory.push(input.mandatory);
            candidates.push(Candidate {
                id: input.id,
                cost: input.cost,
                value: input.value,
                covers,
                mandatory: input.mandatory,
            });
        }
        for neighbors in &mut conflict_neighbors {
            neighbors.sort_unstable();
            neighbors.dedup();
        }

        let mut relationship_inputs = request.relationships;
        relationship_inputs.sort_by(|a, b| {
            let a_pair = ordered_pair(&a.a, &a.b);
            let b_pair = ordered_pair(&b.a, &b.b);
            a_pair
                .cmp(&b_pair)
                .then(a.bonus.cmp(&b.bonus))
                .then(a.kind.cmp(&b.kind))
        });
        let mut relationship_keys = BTreeSet::new();
        let mut relationships = Vec::with_capacity(relationship_inputs.len());
        for relationship in relationship_inputs {
            if relationship.a == relationship.b {
                return Err(format!(
                    "relationship {:?} -> {:?} has identical endpoints",
                    relationship.a, relationship.b
                ));
            }
            let Some(&a) = id_to_index.get(relationship.a.as_str()) else {
                return Err(format!(
                    "relationship references unknown candidate id {:?}",
                    relationship.a
                ));
            };
            let Some(&b) = id_to_index.get(relationship.b.as_str()) else {
                return Err(format!(
                    "relationship references unknown candidate id {:?}",
                    relationship.b
                ));
            };
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            let key = (a, b, relationship.kind.clone());
            if relationship_keys.contains(&key) {
                return Err(format!(
                    "duplicate relationship between {:?} and {:?}",
                    ids[key.0], ids[key.1]
                ));
            }
            relationship_keys.insert(key);
            relationships.push(Relationship {
                a,
                b,
                bonus: relationship.bonus,
            });
        }

        let problem = Self {
            selector: request.selector,
            budget: request.budget,
            candidates,
            relationships,
            conflicts,
            conflict_neighbors,
            mandatory,
            limits: request.limits,
        };
        problem.mandatory_state()?;
        Ok(problem)
    }

    fn selector_name(&self) -> &str {
        self.selector.as_str()
    }

    fn mandatory_state(&self) -> Result<State, String> {
        let mut selected = vec![false; self.candidates.len()];
        for (index, is_mandatory) in self.mandatory.iter().enumerate() {
            if *is_mandatory {
                selected[index] = true;
            }
        }
        self.state(selected).map_err(|err| {
            if err.contains("conflict") {
                format!("mandatory candidates are invalid: {err}")
            } else {
                format!("mandatory candidates exceed budget or are invalid: {err}")
            }
        })
    }

    fn state(&self, selected: Vec<bool>) -> Result<State, String> {
        let mut cost = 0_u64;
        for (index, included) in selected.iter().enumerate() {
            if !included {
                continue;
            }
            cost = cost
                .checked_add(self.candidates[index].cost)
                .ok_or_else(|| "selected cost overflow".to_string())?;
            for &prior in &self.conflict_neighbors[index] {
                if prior < index && selected[prior] {
                    return Err(format!(
                        "selected candidates {:?} and {:?} conflict",
                        self.candidates[prior].id, self.candidates[index].id
                    ));
                }
            }
        }
        if cost > self.budget {
            return Err(format!(
                "selected cost {cost} exceeds budget {}",
                self.budget
            ));
        }
        let score = self.score(&selected)?;
        Ok(State {
            selected,
            cost,
            score,
        })
    }

    fn score(&self, selected: &[bool]) -> Result<u64, String> {
        let mut score = 0_u64;
        let mut covers = BTreeSet::new();
        for (index, include) in selected.iter().enumerate() {
            if *include {
                score = score
                    .checked_add(self.candidates[index].value)
                    .ok_or_else(|| "score overflow".to_string())?;
                covers.extend(self.candidates[index].covers.iter().cloned());
            }
        }
        score = score
            .checked_add(
                COVER_VALUE
                    .checked_mul(covers.len() as u64)
                    .ok_or_else(|| "coverage score overflow".to_string())?,
            )
            .ok_or_else(|| "score overflow".to_string())?;

        // Each selected endpoint may contribute at most 500 relationship points.
        // Dividing the capped endpoint totals by two counts each undamped edge once.
        let mut incident = vec![0_u64; selected.len()];
        for relationship in &self.relationships {
            if selected[relationship.a] && selected[relationship.b] {
                incident[relationship.a] = incident[relationship.a]
                    .saturating_add(relationship.bonus)
                    .min(RELATIONSHIP_CAP_PER_CANDIDATE);
                incident[relationship.b] = incident[relationship.b]
                    .saturating_add(relationship.bonus)
                    .min(RELATIONSHIP_CAP_PER_CANDIDATE);
            }
        }
        let endpoint_total = incident.into_iter().try_fold(0_u64, |total, value| {
            total
                .checked_add(value)
                .ok_or_else(|| "relationship score overflow".to_string())
        })?;
        score = score
            .checked_add(endpoint_total / 2)
            .ok_or_else(|| "score overflow".to_string())?;
        Ok(score)
    }

    fn greedy(&self) -> Result<State, String> {
        let mut state = self.mandatory_state()?;
        loop {
            let mut best: Option<(usize, u64)> = None;
            for index in 0..self.candidates.len() {
                if state.selected[index] || self.candidates[index].mandatory {
                    continue;
                }
                let mut selected = state.selected.clone();
                selected[index] = true;
                let candidate = match self.state(selected) {
                    Ok(candidate) => candidate,
                    Err(err) if is_infeasible_state(&err) => continue,
                    Err(err) => return Err(err),
                };
                let gain = candidate.score.saturating_sub(state.score);
                if gain == 0 {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((best_index, best_gain)) => {
                        let left = (gain as u128) * (self.candidates[best_index].cost as u128);
                        let right = (best_gain as u128) * (self.candidates[index].cost as u128);
                        match left.cmp(&right) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => {
                                self.candidates[index].id < self.candidates[best_index].id
                            }
                        }
                    }
                };
                if replace {
                    best = Some((index, gain));
                }
            }
            let Some((index, _gain)) = best else { break };
            let mut selected = state.selected.clone();
            selected[index] = true;
            state = self.state(selected)?;
        }
        Ok(state)
    }

    fn rank(&self) -> Result<State, String> {
        let mut state = self.mandatory_state()?;
        let mut order: Vec<(usize, u128)> = self
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| !candidate.mandatory)
            .map(|(index, candidate)| {
                let utility = u128::from(candidate.value)
                    + u128::from(COVER_VALUE) * candidate.covers.len() as u128;
                (index, utility)
            })
            .collect();
        order.sort_by(|(a_index, a_utility), (b_index, b_utility)| {
            compare_rates(
                *b_utility,
                self.candidates[*b_index].cost,
                *a_utility,
                self.candidates[*a_index].cost,
            )
            .then_with(|| {
                self.candidates[*a_index]
                    .id
                    .cmp(&self.candidates[*b_index].id)
            })
        });

        for (index, _) in order {
            let mut selected = state.selected.clone();
            selected[index] = true;
            match self.state(selected) {
                Ok(candidate) => state = candidate,
                Err(err) if is_infeasible_state(&err) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(state)
    }

    fn beam(&self, started: Instant) -> Result<(State, usize, usize, bool), String> {
        let greedy = self.greedy()?;
        let pinned = self.mandatory_state()?;
        let mut incumbent = greedy.clone();
        let mut frontier = vec![pinned.clone()];
        if greedy != pinned {
            frontier.push(greedy.clone());
        }
        // Expand the mandatory-only seed first. Its pair additions can expose
        // useful combinations even if the greedy seed's swap neighborhood is
        // large enough to exhaust the node budget.
        let mut seen = HashSet::new();
        for state in &frontier {
            seen.insert(state.selected.clone());
        }
        // `nodes` counts every attempted successor evaluation, including states
        // rejected for budget/conflict or discarded as duplicates.
        let mut nodes = 0;
        let mut timed_out = false;
        'search: while !frontier.is_empty() {
            if self.limits.beam_width == 0 {
                break;
            }
            let mut next = Vec::new();
            for state in frontier.drain(..) {
                if deadline_reached(started, self.limits.deadline_ms) {
                    timed_out = true;
                    break 'search;
                }
                if state_better(&state, &incumbent) {
                    incumbent = state.clone();
                }

                for index in 0..self.candidates.len() {
                    if state.selected[index] || self.candidates[index].mandatory {
                        continue;
                    }
                    if deadline_reached(started, self.limits.deadline_ms) {
                        timed_out = true;
                        break 'search;
                    }
                    if nodes >= self.limits.max_nodes {
                        break 'search;
                    }
                    nodes += 1;
                    let mut selected = state.selected.clone();
                    selected[index] = true;
                    self.insert_state(selected, &mut seen, &mut next, &mut incumbent)?;
                }

                // One-for-one swaps allow a narrow beam to escape a locally strong
                // choice while preserving all mandatory snippets.
                for remove in 0..self.candidates.len() {
                    if deadline_reached(started, self.limits.deadline_ms) {
                        timed_out = true;
                        break;
                    }
                    if !state.selected[remove] || self.candidates[remove].mandatory {
                        continue;
                    }
                    for add in 0..self.candidates.len() {
                        if state.selected[add] || self.candidates[add].mandatory {
                            continue;
                        }
                        if deadline_reached(started, self.limits.deadline_ms) {
                            timed_out = true;
                            break 'search;
                        }
                        if nodes >= self.limits.max_nodes {
                            break 'search;
                        }
                        nodes += 1;
                        let mut selected = state.selected.clone();
                        selected[remove] = false;
                        selected[add] = true;
                        self.insert_state(selected, &mut seen, &mut next, &mut incumbent)?;
                    }
                }

                // Complementary linked snippets can be worthwhile even when
                // either one has zero marginal value on its own.
                for relationship in &self.relationships {
                    if deadline_reached(started, self.limits.deadline_ms) {
                        timed_out = true;
                        break 'search;
                    }
                    if !state.selected[relationship.a] && !state.selected[relationship.b] {
                        if nodes >= self.limits.max_nodes {
                            break 'search;
                        }
                        nodes += 1;
                        let mut selected = state.selected.clone();
                        selected[relationship.a] = true;
                        selected[relationship.b] = true;
                        self.insert_state(selected, &mut seen, &mut next, &mut incumbent)?;
                    }
                }
            }
            next.sort_by(state_order);
            next.truncate(self.limits.beam_width);
            frontier = next;
        }
        // Search can never lose the standalone greedy result, including on an
        // immediate deadline or a zero-node limit.
        if state_better(&greedy, &incumbent) {
            incumbent = greedy;
        }
        Ok((incumbent, nodes, seen.len(), timed_out))
    }

    fn insert_state(
        &self,
        selected: Vec<bool>,
        seen: &mut HashSet<Vec<bool>>,
        next: &mut Vec<State>,
        incumbent: &mut State,
    ) -> Result<(), String> {
        if seen.contains(&selected) {
            return Ok(());
        }
        let state = match self.state(selected.clone()) {
            Ok(state) => state,
            Err(err) if is_infeasible_state(&err) => return Ok(()),
            Err(err) => return Err(err),
        };
        seen.insert(selected);
        if state_better(&state, incumbent) {
            *incumbent = state.clone();
        }
        next.push(state);
        Ok(())
    }

    fn ids(&self, state: &State) -> Vec<String> {
        self.candidates
            .iter()
            .enumerate()
            .filter(|(index, _)| state.selected[*index])
            .map(|(_, candidate)| candidate.id.clone())
            .collect()
    }

    fn feasible_candidate_count(&self) -> usize {
        let required_cost = self
            .mandatory
            .iter()
            .enumerate()
            .filter(|(_, mandatory)| **mandatory)
            .map(|(index, _)| self.candidates[index].cost)
            .sum::<u64>();
        self.candidates
            .iter()
            .enumerate()
            .filter(|(index, candidate)| {
                !candidate.mandatory
                    && candidate.cost <= self.budget.saturating_sub(required_cost)
                    && !self.conflicts[*index]
                        .iter()
                        .enumerate()
                        .any(|(other, clash)| *clash && self.mandatory[other])
            })
            .count()
    }
}

fn deadline_reached(started: Instant, deadline_ms: u64) -> bool {
    started.elapsed() >= Duration::from_millis(deadline_ms)
}

fn is_infeasible_state(error: &str) -> bool {
    error.starts_with("selected cost") || error.contains("conflict")
}

fn compare_rates(a_utility: u128, a_cost: u64, b_utility: u128, b_cost: u64) -> Ordering {
    let a_cost = u128::from(a_cost);
    let b_cost = u128::from(b_cost);
    let whole = (a_utility / a_cost).cmp(&(b_utility / b_cost));
    if whole != Ordering::Equal {
        return whole;
    }
    ((a_utility % a_cost) * b_cost).cmp(&((b_utility % b_cost) * a_cost))
}

fn state_better(candidate: &State, current: &State) -> bool {
    match candidate.score.cmp(&current.score) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match candidate.cost.cmp(&current.cost) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => {
                selected_indices(&candidate.selected) < selected_indices(&current.selected)
            }
        },
    }
}

fn state_order(a: &State, b: &State) -> Ordering {
    b.score
        .cmp(&a.score)
        .then(a.cost.cmp(&b.cost))
        .then(selected_indices(&a.selected).cmp(&selected_indices(&b.selected)))
}

fn selected_indices(selected: &[bool]) -> Vec<usize> {
    selected
        .iter()
        .enumerate()
        .filter_map(|(index, included)| included.then_some(index))
        .collect()
}

fn ordered_pair<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn run(request: Value) -> Value {
        let output = select_json(&request.to_string()).expect("selection should succeed");
        serde_json::from_str(&output).expect("response JSON")
    }

    fn base_request(selector: &str, candidates: Value) -> Value {
        json!({
            "schema": SCHEMA,
            "selector": selector,
            "budget": 100,
            "candidates": candidates,
            "relationships": [],
            "limits": {"beam_width": 128, "max_nodes": 10000, "deadline_ms": 5000}
        })
    }

    struct Seeded(u64);

    impl Seeded {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn below(&mut self, limit: u64) -> u64 {
            self.next() % limit
        }
    }

    fn random_tiny_request(rng: &mut Seeded) -> Value {
        let count = 1 + rng.below(7) as usize;
        let ids: Vec<String> = (0..count).map(|index| format!("c{index:02}")).collect();
        let mandatory: Vec<bool> = (0..count).map(|_| rng.below(7) == 0).collect();
        let costs: Vec<u64> = (0..count).map(|_| 1 + rng.below(5)).collect();
        let mut candidates: Vec<Value> = (0..count)
            .map(|index| {
                let covers: Vec<String> = (0..rng.below(3))
                    .map(|_| format!("concept-{}", rng.below(4)))
                    .collect();
                json!({
                    "id": ids[index],
                    "cost": costs[index],
                    "value": rng.below(81),
                    "covers": covers,
                    "mandatory": mandatory[index],
                    "conflicts": []
                })
            })
            .collect();

        let mut relationships = Vec::new();
        let mut optional_cost = 0_u64;
        let mut mandatory_cost = 0_u64;
        for index in 0..count {
            if mandatory[index] {
                mandatory_cost += costs[index];
            } else {
                optional_cost += costs[index];
            }
            for other in (index + 1)..count {
                if rng.below(5) == 0 && !(mandatory[index] && mandatory[other]) {
                    candidates[index]["conflicts"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(ids[other]));
                    candidates[other]["conflicts"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(ids[index]));
                }
                if rng.below(3) == 0 {
                    relationships.push(json!({
                        "a": ids[index],
                        "b": ids[other],
                        "bonus": rng.below(251),
                        "kind": "link"
                    }));
                }
            }
        }
        let mut request = base_request("beam", Value::Array(candidates));
        request["budget"] = json!(mandatory_cost + rng.below(optional_cost + 1));
        request["relationships"] = Value::Array(relationships);
        request["limits"] = json!({
            "beam_width": 512,
            "max_nodes": 10_000,
            "deadline_ms": 5_000
        });
        request
    }

    fn objective(
        candidates: &[CandidateInput],
        relations: &[RelationshipInput],
        selected: &[bool],
    ) -> u64 {
        let mut sum = 0;
        let mut covers = BTreeSet::new();
        let mut incident = vec![0_u64; selected.len()];
        for (index, candidate) in candidates.iter().enumerate() {
            if selected[index] {
                sum += candidate.value;
                covers.extend(candidate.covers.iter().cloned());
            }
        }
        for relationship in relations {
            let a = candidates
                .iter()
                .position(|c| c.id == relationship.a)
                .unwrap();
            let b = candidates
                .iter()
                .position(|c| c.id == relationship.b)
                .unwrap();
            if selected[a] && selected[b] {
                incident[a] = (incident[a] + relationship.bonus).min(500);
                incident[b] = (incident[b] + relationship.bonus).min(500);
            }
        }
        sum += covers.len() as u64 * COVER_VALUE;
        sum + incident.iter().sum::<u64>() / 2
    }

    fn exhaustive_best(request: &Value) -> u64 {
        let parsed: Request = serde_json::from_value(request.clone()).unwrap();
        let mut inputs = parsed.candidates;
        inputs.sort_by(|a, b| a.id.cmp(&b.id));
        let candidate_costs: Vec<u64> = inputs.iter().map(|c| c.cost).collect();
        let relations = parsed.relationships;
        let count = inputs.len();
        let mut best = 0;
        for mask in 0..(1_u64 << count) {
            let selected: Vec<bool> = (0..count).map(|i| mask & (1 << i) != 0).collect();
            if inputs
                .iter()
                .enumerate()
                .any(|(i, candidate)| candidate.mandatory && !selected[i])
            {
                continue;
            }
            let cost = selected
                .iter()
                .enumerate()
                .filter(|(_, yes)| **yes)
                .map(|(i, _)| candidate_costs[i])
                .sum::<u64>();
            if cost > parsed.budget {
                continue;
            }
            let mut valid = true;
            for (i, candidate) in inputs.iter().enumerate() {
                if selected[i] {
                    for conflict in &candidate.conflicts {
                        let j = inputs
                            .iter()
                            .position(|other| other.id == *conflict)
                            .unwrap();
                        if selected[j] {
                            valid = false;
                        }
                    }
                }
            }
            if valid {
                best = best.max(objective(&inputs, &relations, &selected));
            }
        }
        best
    }

    fn assert_result_feasible(request: &Value, result: &Value) {
        let parsed: Request = serde_json::from_value(request.clone()).unwrap();
        let selected_ids: BTreeSet<String> = result["selected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_str().unwrap().to_owned())
            .collect();
        let selected: Vec<bool> = parsed
            .candidates
            .iter()
            .map(|candidate| selected_ids.contains(&candidate.id))
            .collect();
        let cost = parsed
            .candidates
            .iter()
            .zip(&selected)
            .filter(|(_, included)| **included)
            .map(|(candidate, _)| candidate.cost)
            .sum::<u64>();
        assert!(cost <= parsed.budget);
        for (index, candidate) in parsed.candidates.iter().enumerate() {
            if candidate.mandatory {
                assert!(
                    selected[index],
                    "mandatory candidate {:?} was omitted",
                    candidate.id
                );
            }
            if selected[index] {
                for conflict in &candidate.conflicts {
                    assert!(
                        !selected_ids.contains(conflict),
                        "selected conflicting candidates {:?} and {:?}",
                        candidate.id,
                        conflict
                    );
                }
            }
        }
        assert_eq!(
            result["score"].as_u64().unwrap(),
            objective(&parsed.candidates, &parsed.relationships, &selected)
        );
    }

    #[test]
    fn greedy_recalculates_coverage_and_returns_sorted_ids() {
        let request = base_request(
            "greedy",
            json!([
                {"id":"z", "cost":2, "value":80, "covers":["shared", "z"]},
                {"id":"a", "cost":1, "value":20, "covers":["shared"]},
                {"id":"b", "cost":1, "value":20, "covers":["b"]}
            ]),
        );
        let result = run(request);
        assert_eq!(result["selected"], json!(["a", "b", "z"]));
        assert_eq!(result["score"], 420);
    }

    #[test]
    fn beam_finds_complementary_pair_that_greedy_misses() {
        let mut request = base_request(
            "beam",
            json!([
                {"id":"attractive", "cost":1, "value":60},
                {"id":"left", "cost":1, "value":0},
                {"id":"right", "cost":1, "value":0}
            ]),
        );
        request["budget"] = json!(2);
        request["relationships"] = json!([{"a":"left", "b":"right", "bonus":200, "kind":"tests"}]);
        let beam = run(request.clone());
        request["selector"] = json!("greedy");
        let greedy = run(request.clone());
        request["selector"] = json!("rank");
        let rank = run(request);
        assert_eq!(greedy["selected"], json!(["attractive"]));
        assert_eq!(rank["score"], json!(60));
        assert_eq!(beam["selected"], json!(["left", "right"]));
        assert!(beam["score"].as_u64().unwrap() > greedy["score"].as_u64().unwrap());
        assert!(beam["score"].as_u64().unwrap() > rank["score"].as_u64().unwrap());
    }

    #[test]
    fn rank_uses_distinct_coverage_and_stable_id_ties() {
        let mut request = base_request(
            "rank",
            json!([
                {"id":"cover", "cost":1, "value":0, "covers":["x", "x"]},
                {"id":"value", "cost":1, "value":150}
            ]),
        );
        request["budget"] = json!(1);
        let result = run(request.clone());
        assert_eq!(result["selected"], json!(["value"]));
        assert_eq!(result["score"], json!(150));

        request["candidates"] = json!([
            {"id":"z", "cost":1, "value":100, "conflicts":["a"]},
            {"id":"a", "cost":1, "value":0, "covers":["x", "x"], "conflicts":["z"]}
        ]);
        let tied = run(request.clone());
        request["candidates"].as_array_mut().unwrap().reverse();
        assert_eq!(tied["selected"], json!(["a"]));
        assert_eq!(run(request)["selected"], tied["selected"]);
    }

    #[test]
    fn rank_keeps_pins_and_skips_conflicting_or_over_budget_candidates() {
        let mut request = base_request(
            "rank",
            json!([
                {"id":"pin", "cost":1, "value":5, "mandatory":true},
                {"id":"blocked", "cost":1, "value":1000, "conflicts":["pin"]},
                {"id":"usable", "cost":2, "value":4, "covers":["topic"]},
                {"id":"too-large", "cost":3, "value":500}
            ]),
        );
        request["budget"] = json!(3);
        let result = run(request);
        assert_eq!(result["selected"], json!(["pin", "usable"]));
        assert_eq!(result["cost"], json!(3));
        assert_eq!(result["score"], json!(109));
    }

    #[test]
    fn beam_matches_exhaustive_tiny_optima() {
        let cases = vec![
            base_request(
                "beam",
                json!([
                    {"id":"a", "cost":2, "value":12, "covers":["x"]},
                    {"id":"b", "cost":2, "value":8, "covers":["y"]},
                    {"id":"c", "cost":1, "value":4, "covers":["x", "z"]},
                    {"id":"d", "cost":3, "value":17, "covers":["q"]}
                ]),
            ),
            {
                let mut value = base_request(
                    "beam",
                    json!([
                        {"id":"a", "cost":1, "value":30, "mandatory":true, "conflicts":["c"]},
                        {"id":"b", "cost":2, "value":10, "covers":["one"]},
                        {"id":"c", "cost":1, "value":100, "conflicts":["a"]},
                        {"id":"d", "cost":2, "value":2, "covers":["two"]}
                    ]),
                );
                value["budget"] = json!(4);
                value
            },
            {
                let mut value = base_request(
                    "beam",
                    json!([
                        {"id":"a", "cost":1, "value":5},
                        {"id":"b", "cost":1, "value":5},
                        {"id":"c", "cost":1, "value":5},
                        {"id":"d", "cost":1, "value":5}
                    ]),
                );
                value["budget"] = json!(3);
                value["relationships"] = json!([
                    {"a":"a", "b":"c", "bonus":90, "kind":"link"},
                    {"a":"b", "b":"d", "bonus":55, "kind":"link"}
                ]);
                value
            },
        ];
        for mut case in cases {
            let expected = exhaustive_best(&case);
            case["limits"]["beam_width"] = json!(512);
            case["limits"]["max_nodes"] = json!(10000);
            let result = run(case);
            assert_eq!(result["score"].as_u64().unwrap(), expected);
        }
    }

    #[test]
    fn seeded_tiny_cases_match_exhaustive_and_keep_the_greedy_incumbent() {
        let mut rng = Seeded(0xC07E_F15A_2026_1013);
        for case_index in 0..40 {
            let mut request = random_tiny_request(&mut rng);
            let expected = exhaustive_best(&request);
            let wide = run(request.clone());
            assert_eq!(
                wide["score"].as_u64().unwrap(),
                expected,
                "wide beam disagreed with exhaustive result in case {case_index}: {request}"
            );

            request["selector"] = json!("rank");
            let ranked = run(request.clone());
            assert_result_feasible(&request, &ranked);
            assert!(
                ranked["score"].as_u64().unwrap() <= expected,
                "rank exceeded exhaustive optimum in case {case_index}: {request}"
            );

            request["selector"] = json!("greedy");
            let greedy = run(request.clone());
            assert_result_feasible(&request, &greedy);
            request["selector"] = json!("beam");
            request["limits"]["beam_width"] = json!(1 + rng.below(4));
            let max_nodes = rng.below(31);
            request["limits"]["max_nodes"] = json!(max_nodes);
            let bounded = run(request.clone());
            assert!(
                bounded["score"].as_u64().unwrap() >= greedy["score"].as_u64().unwrap(),
                "bounded beam lost its greedy incumbent in case {case_index}: {request}"
            );
            assert!(bounded["stats"]["nodes"].as_u64().unwrap() <= max_nodes);
            assert_result_feasible(&request, &bounded);
        }
    }

    #[test]
    fn beam_expands_pinned_seed_before_large_greedy_swap_neighborhood() {
        let mut candidates: Vec<Value> = (0..100)
            .map(|index| json!({"id":format!("f{index:03}"), "cost":1, "value":1}))
            .collect();
        candidates.extend(
            (0..412).map(|index| json!({"id":format!("z{index:03}"), "cost":1, "value":0})),
        );
        let mut request = base_request("beam", Value::Array(candidates));
        request["budget"] = json!(100);
        request["relationships"] =
            json!([{"a":"z410", "b":"z411", "bonus":300, "kind":"complement"}]);
        request["limits"] = json!({
            "beam_width": 1,
            "max_nodes": 1000,
            "deadline_ms": 5000
        });
        let result = run(request.clone());
        request["selector"] = json!("greedy");
        let greedy = run(request);
        assert_eq!(greedy["score"], json!(100));
        assert_eq!(result["selected"], json!(["z410", "z411"]));
        assert_eq!(result["score"], json!(300));
        assert_eq!(result["stats"]["nodes"], json!(1000));
    }

    #[test]
    fn mandatory_candidates_are_kept_and_invalid_pins_error() {
        let mut request = base_request(
            "greedy",
            json!([
                {"id":"pin", "cost":2, "value":1, "mandatory":true},
                {"id":"optional", "cost":1, "value":100}
            ]),
        );
        request["budget"] = json!(2);
        let result = run(request.clone());
        assert_eq!(result["selected"], json!(["pin"]));
        request["budget"] = json!(1);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("mandatory candidates"));
        request["budget"] = json!(10);
        request["candidates"][0]["conflicts"] = json!(["optional"]);
        request["candidates"][1]["mandatory"] = json!(true);
        request["candidates"][1]["conflicts"] = json!(["pin"]);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("mandatory candidates are invalid"));
    }

    #[test]
    fn optional_conflicts_and_relationship_caps_are_respected() {
        let conflicts = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":50, "conflicts":["b"]},
                {"id":"b", "cost":1, "value":40}
            ]),
        );
        let result = run(conflicts);
        assert_eq!(result["selected"], json!(["a"]));

        let mut capped = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":0, "covers":["x"]},
                {"id":"b", "cost":1, "value":0, "covers":["x"]},
                {"id":"c", "cost":1, "value":0, "covers":["x"]}
            ]),
        );
        capped["budget"] = json!(3);
        capped["relationships"] = json!([
            {"a":"a", "b":"c", "bonus":900, "kind":"calls"},
            {"a":"b", "b":"c", "bonus":900, "kind":"tests"}
        ]);
        let result = run(capped);
        assert_eq!(result["selected"], json!(["a", "b", "c"]));
        assert_eq!(result["score"], 850);
    }

    #[test]
    fn malformed_duplicate_and_unknown_references_are_errors() {
        let mut request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":1},
                {"id":"a", "cost":1, "value":2}
            ]),
        );
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("duplicate candidate"));
        request = base_request(
            "greedy",
            json!([{ "id":"a", "cost":1, "value":1, "conflicts":["missing"] }]),
        );
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("unknown conflict"));
        request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":1, "conflicts":["b", "b"]},
                {"id":"b", "cost":1, "value":1}
            ]),
        );
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("repeats conflict id"));
        request = base_request("greedy", json!([{ "id":"a", "cost":1, "value":1 }]));
        request["relationships"] = json!([{ "a":"a", "b":"missing", "bonus":2, "kind":"x" }]);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("unknown candidate"));
        request["relationships"] = json!([
            {"a":"a", "b":"b", "bonus":2, "kind":"x"},
            {"a":"b", "b":"a", "bonus":2, "kind":"x"}
        ]);
        request["candidates"] = json!([
            {"id":"a", "cost":1, "value":1},
            {"id":"b", "cost":1, "value":1}
        ]);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("duplicate relationship"));
    }

    #[test]
    fn timeout_and_node_limits_return_a_valid_greedy_incumbent() {
        let mut request = base_request(
            "beam",
            json!([
                {"id":"a", "cost":2, "value":40, "covers":["x"]},
                {"id":"b", "cost":1, "value":15, "covers":["y"]},
                {"id":"c", "cost":1, "value":15, "covers":["z"]}
            ]),
        );
        request["budget"] = json!(3);
        request["limits"]["deadline_ms"] = json!(0);
        request["limits"]["max_nodes"] = json!(1000);
        let timed = run(request.clone());
        request["selector"] = json!("greedy");
        let greedy = run(request.clone());
        assert_eq!(timed["selected"], greedy["selected"]);
        assert_eq!(timed["score"], greedy["score"]);
        assert_eq!(timed["stats"]["timed_out"], true);

        request["selector"] = json!("beam");
        request["limits"]["deadline_ms"] = json!(5000);
        request["limits"]["max_nodes"] = json!(0);
        let limited = run(request);
        assert_eq!(limited["score"], greedy["score"]);
        assert_eq!(limited["stats"]["nodes"], 0);
    }

    #[test]
    fn node_limit_counts_each_attempted_successor() {
        let candidates: Vec<Value> = (0..12)
            .map(|index| json!({"id": format!("c{index:02}"), "cost":1, "value":1}))
            .collect();
        let mut request = base_request("beam", Value::Array(candidates));
        request["budget"] = json!(12);
        request["limits"]["beam_width"] = json!(32);
        request["limits"]["max_nodes"] = json!(7);
        let result = run(request);
        assert_eq!(result["stats"]["nodes"], 7);
    }

    #[test]
    fn oversized_collections_and_score_or_cost_overflow_are_errors() {
        let too_many_candidates: Vec<Value> = (0..=MAX_CANDIDATES)
            .map(|index| json!({"id": format!("c{index:03}"), "cost":1, "value":0}))
            .collect();
        let request = base_request("greedy", Value::Array(too_many_candidates));
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("candidate count"));

        let conflict_candidates: Vec<Value> = (0..MAX_CANDIDATES)
            .map(|index| {
                let conflicts: Vec<String> = (1..=17)
                    .map(|offset| format!("c{:03}", (index + offset) % MAX_CANDIDATES))
                    .collect();
                json!({
                    "id": format!("c{index:03}"),
                    "cost": 1,
                    "value": 0,
                    "conflicts": conflicts
                })
            })
            .collect();
        let request = base_request("greedy", Value::Array(conflict_candidates));
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("conflict reference count"));

        let relationships: Vec<Value> = (0..=MAX_RELATIONSHIPS)
            .map(|index| {
                json!({
                    "a":"a", "b":"b", "bonus":1,
                    "kind": format!("kind-{index}")
                })
            })
            .collect();
        let mut request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":0},
                {"id":"b", "cost":1, "value":0}
            ]),
        );
        request["relationships"] = Value::Array(relationships);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("relationship count"));

        let mut request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":u64::MAX, "mandatory":true, "covers":["x"]}
            ]),
        );
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("score overflow"));

        request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":1, "value":u64::MAX},
                {"id":"b", "cost":1, "value":1}
            ]),
        );
        request["budget"] = json!(2);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("score overflow"));

        request = base_request(
            "greedy",
            json!([
                {"id":"a", "cost":u64::MAX, "value":0, "mandatory":true},
                {"id":"b", "cost":1, "value":0, "mandatory":true}
            ]),
        );
        request["budget"] = json!(u64::MAX);
        assert!(select_json(&request.to_string())
            .unwrap_err()
            .contains("selected cost overflow"));
    }

    #[test]
    fn request_order_does_not_change_selection() {
        let first = base_request(
            "greedy",
            json!([
                {"id":"c", "cost":1, "value":50},
                {"id":"a", "cost":1, "value":50},
                {"id":"b", "cost":1, "value":50}
            ]),
        );
        let second = base_request(
            "greedy",
            json!([
                {"id":"b", "cost":1, "value":50},
                {"id":"c", "cost":1, "value":50},
                {"id":"a", "cost":1, "value":50}
            ]),
        );
        assert_eq!(run(first)["selected"], run(second)["selected"]);
    }
}
