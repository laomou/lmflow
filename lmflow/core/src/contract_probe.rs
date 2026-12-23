//! Static contract probing: introspects a registered kernel's `get_contract` callback without
//! instantiating the kernel or building a graph.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;

use crate::kernel::{lookup, not_registered, Contract, KernelInstance, KernelLanguage};
use crate::status::Result;

const PROBE_MAX_POSITIONAL_INDEX: usize = 1024;
const PROBE_TAG_ID_BASE: usize = 0x4000_0000;
const PROBE_TAG_ID_LIMIT: usize = 0x4000_1000;
const PROBE_MAX_TAG_VARIADIC_INDEX: usize = 16;

#[derive(Debug)]
pub(crate) struct ContractProbe {
    virtual_inputs: usize,
    virtual_outputs: usize,
    queried_num_inputs: bool,
    queried_num_outputs: bool,
    queried_input_names: bool,
    queried_output_names: bool,
    input_positional: BTreeMap<usize, u64>,
    output_positional: BTreeMap<usize, u64>,
    input_tag_ids: BTreeMap<(String, usize), usize>,
    output_tag_ids: BTreeMap<(String, usize), usize>,
    input_id_to_tag: BTreeMap<usize, (String, usize)>,
    output_id_to_tag: BTreeMap<usize, (String, usize)>,
    input_tagged_types: BTreeMap<(String, usize), u64>,
    output_tagged_types: BTreeMap<(String, usize), u64>,
    input_variadic_tags: BTreeSet<String>,
    output_variadic_tags: BTreeSet<String>,
    input_untagged_variadic: bool,
    output_untagged_variadic: bool,
}

impl ContractProbe {
    pub(crate) fn new(virtual_inputs: usize, virtual_outputs: usize) -> Self {
        Self {
            virtual_inputs,
            virtual_outputs,
            queried_num_inputs: false,
            queried_num_outputs: false,
            queried_input_names: false,
            queried_output_names: false,
            input_positional: BTreeMap::new(),
            output_positional: BTreeMap::new(),
            input_tag_ids: BTreeMap::new(),
            output_tag_ids: BTreeMap::new(),
            input_id_to_tag: BTreeMap::new(),
            output_id_to_tag: BTreeMap::new(),
            input_tagged_types: BTreeMap::new(),
            output_tagged_types: BTreeMap::new(),
            input_variadic_tags: BTreeSet::new(),
            output_variadic_tags: BTreeSet::new(),
            input_untagged_variadic: false,
            output_untagged_variadic: false,
        }
    }

    pub(crate) fn query_num_inputs(&mut self) -> usize {
        self.queried_num_inputs = true;
        self.virtual_inputs
    }

    pub(crate) fn query_num_outputs(&mut self) -> usize {
        self.queried_num_outputs = true;
        self.virtual_outputs
    }

    pub(crate) fn alloc_input_tag_id(&mut self, tag: &str, index: usize) -> Option<usize> {
        Self::alloc_tag_id(
            tag,
            index,
            &mut self.input_tag_ids,
            &mut self.input_id_to_tag,
            &mut self.input_variadic_tags,
            &mut self.input_untagged_variadic,
        )
    }

    pub(crate) fn alloc_output_tag_id(&mut self, tag: &str, index: usize) -> Option<usize> {
        Self::alloc_tag_id(
            tag,
            index,
            &mut self.output_tag_ids,
            &mut self.output_id_to_tag,
            &mut self.output_variadic_tags,
            &mut self.output_untagged_variadic,
        )
    }

    pub(crate) fn record_input_name_query(&mut self) {
        self.queried_input_names = true;
    }

    pub(crate) fn record_output_name_query(&mut self) {
        self.queried_output_names = true;
    }

    pub(crate) fn record_input_type(
        &mut self,
        idx: usize,
        type_id: u64,
    ) -> std::result::Result<(), String> {
        if let Some(tag_key) = self.input_id_to_tag.get(&idx).cloned() {
            self.input_tagged_types.insert(tag_key, type_id);
            Ok(())
        } else if idx < PROBE_MAX_POSITIONAL_INDEX {
            self.input_positional.insert(idx, type_id);
            Ok(())
        } else {
            Err(format!(
                "input port index {idx} is out of range during contract probe"
            ))
        }
    }

    pub(crate) fn record_output_type(
        &mut self,
        idx: usize,
        type_id: u64,
    ) -> std::result::Result<(), String> {
        if let Some(tag_key) = self.output_id_to_tag.get(&idx).cloned() {
            self.output_tagged_types.insert(tag_key, type_id);
            Ok(())
        } else if idx < PROBE_MAX_POSITIONAL_INDEX {
            self.output_positional.insert(idx, type_id);
            Ok(())
        } else {
            Err(format!(
                "output port index {idx} is out of range during contract probe"
            ))
        }
    }

    fn alloc_tag_id(
        tag: &str,
        index: usize,
        tag_ids: &mut BTreeMap<(String, usize), usize>,
        id_to_tag: &mut BTreeMap<usize, (String, usize)>,
        variadic_tags: &mut BTreeSet<String>,
        untagged_variadic: &mut bool,
    ) -> Option<usize> {
        if tag.is_empty() {
            if index >= PROBE_MAX_TAG_VARIADIC_INDEX {
                *untagged_variadic = true;
                return None;
            }
            return Some(index);
        }
        if index >= PROBE_MAX_TAG_VARIADIC_INDEX {
            variadic_tags.insert(tag.to_string());
            return None;
        }
        let key = (tag.to_string(), index);
        if let Some(&existing) = tag_ids.get(&key) {
            return Some(existing);
        }
        let next_id = PROBE_TAG_ID_BASE + id_to_tag.len();
        if next_id >= PROBE_TAG_ID_LIMIT {
            return None;
        }
        tag_ids.insert(key.clone(), next_id);
        id_to_tag.insert(next_id, key);
        Some(next_id)
    }
}

/// Classification of a static [`probe_kernel_contract`] result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractProbeStatus {
    /// Static `get_contract` declared a fixed set of ports and/or required side packets.
    Declared,
    /// Kernel has no `get_contract` callback or its callback declared no ports/side packets.
    Undeclared,
    /// `get_contract` inspected port counts/names or looped over variadic ports; reported
    /// entries reflect probed signatures and `inputs_dynamic`/`outputs_dynamic` flags.
    Dynamic,
    /// `get_contract` reported an error (or declared an invalid type id / side packet).
    Error,
}

impl ContractProbeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::Undeclared => "undeclared",
            Self::Dynamic => "dynamic",
            Self::Error => "error",
        }
    }
}

/// One declared input or output port discovered by [`probe_kernel_contract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractPortInfo {
    /// Positional port index when declared by flat index (`None` for tag-addressed ports).
    pub index: Option<usize>,
    /// Port tag when addressed via `input_id(tag, index)` / `output_id(tag, index)`.
    pub tag: Option<String>,
    /// Tag-local index (0-based) when `tag` is `Some`.
    pub tag_index: Option<usize>,
    /// Declared payload type id (`0` = any).
    pub type_id: u64,
    /// Human-readable payload type name (`"any"`, `"I64"`, `"Buffer"`, or registered custom name).
    pub type_name: String,
    /// True when the port was observed to be optional (absent at the minimum accepted arity).
    pub optional: bool,
    /// True when the port represents a repeating/variadic pattern (`i..N` or `TAG:0..N`).
    pub variadic: bool,
}

/// Static contract metadata probed from a registered kernel without instantiating it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelContractInfo {
    pub kernel: String,
    pub language: KernelLanguage,
    pub status: ContractProbeStatus,
    pub inputs: Vec<ContractPortInfo>,
    pub outputs: Vec<ContractPortInfo>,
    pub inputs_dynamic: bool,
    pub outputs_dynamic: bool,
    pub required_side_packets: Vec<String>,
    pub error: Option<String>,
}

struct SingleProbeOutcome {
    probe: ContractProbe,
    required_side_packets: Vec<String>,
    error: Option<String>,
}

impl SingleProbeOutcome {
    fn validate(&self) -> std::result::Result<(), String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        for (&idx, &type_id) in &self.probe.input_positional {
            crate::packet::validate_type_id(type_id)
                .map_err(|error| format!("input port {idx} declares an invalid type: {error}"))?;
        }
        for ((tag, idx), &type_id) in &self.probe.input_tagged_types {
            crate::packet::validate_type_id(type_id).map_err(|error| {
                format!("input port `{tag}:{idx}` declares an invalid type: {error}")
            })?;
        }
        for (&idx, &type_id) in &self.probe.output_positional {
            crate::packet::validate_type_id(type_id)
                .map_err(|error| format!("output port {idx} declares an invalid type: {error}"))?;
        }
        for ((tag, idx), &type_id) in &self.probe.output_tagged_types {
            crate::packet::validate_type_id(type_id).map_err(|error| {
                format!("output port `{tag}:{idx}` declares an invalid type: {error}")
            })?;
        }
        let mut seen = BTreeSet::new();
        for side_packet in &self.required_side_packets {
            if side_packet.is_empty() {
                return Err("GetContract declares an empty required side packet name".into());
            }
            if !seen.insert(side_packet.as_str()) {
                return Err(format!(
                    "GetContract declares required side packet `{side_packet}` more than once"
                ));
            }
        }
        Ok(())
    }
}

fn contract_type_name(type_id: u64) -> String {
    if type_id == crate::packet::type_id::NONE {
        "any".to_string()
    } else {
        crate::packet::type_name(type_id)
    }
}

fn run_single_contract_probe(
    kernel_name: &str,
    virtual_inputs: usize,
    virtual_outputs: usize,
) -> Result<SingleProbeOutcome> {
    let mut contract = Contract::new_probe(virtual_inputs, virtual_outputs);
    // SAFETY: contract is alive and exclusively borrowed during the static callback.
    unsafe {
        KernelInstance::fill_contract(kernel_name, &mut contract as *mut Contract as *mut c_void)
    }?;
    let (probe, required_side_packets, error) = contract
        .into_probe_state()
        .expect("probe contract must hold probe state");
    Ok(SingleProbeOutcome {
        probe,
        required_side_packets,
        error,
    })
}

fn build_tagged_ports(
    tag_ids: &BTreeMap<(String, usize), usize>,
    tagged_types: &BTreeMap<(String, usize), u64>,
    variadic_tags: &BTreeSet<String>,
) -> Vec<ContractPortInfo> {
    let mut ports = Vec::new();
    let mut emitted_variadic_tags = BTreeSet::new();
    for (tag, index) in tag_ids.keys() {
        if variadic_tags.contains(tag) {
            if !emitted_variadic_tags.insert(tag.clone()) {
                continue;
            }
            let type_id = tagged_types
                .get(&(tag.clone(), 0))
                .copied()
                .unwrap_or(crate::packet::type_id::NONE);
            ports.push(ContractPortInfo {
                index: None,
                tag: Some(tag.clone()),
                tag_index: Some(0),
                type_id,
                type_name: contract_type_name(type_id),
                optional: false,
                variadic: true,
            });
            continue;
        }
        let type_id = tagged_types
            .get(&(tag.clone(), *index))
            .copied()
            .unwrap_or(crate::packet::type_id::NONE);
        ports.push(ContractPortInfo {
            index: None,
            tag: Some(tag.clone()),
            tag_index: Some(*index),
            type_id,
            type_name: contract_type_name(type_id),
            optional: false,
            variadic: false,
        });
    }
    ports
}

fn build_positional_ports_single(
    positional: &BTreeMap<usize, u64>,
    untagged_variadic: bool,
) -> Vec<ContractPortInfo> {
    if untagged_variadic && !positional.is_empty() {
        let first_type = positional
            .get(&0)
            .copied()
            .unwrap_or(crate::packet::type_id::NONE);
        if positional.values().all(|&t| t == first_type) {
            return vec![ContractPortInfo {
                index: Some(0),
                tag: None,
                tag_index: None,
                type_id: first_type,
                type_name: contract_type_name(first_type),
                optional: false,
                variadic: true,
            }];
        }
    }
    positional
        .iter()
        .map(|(&index, &type_id)| ContractPortInfo {
            index: Some(index),
            tag: None,
            tag_index: None,
            type_id,
            type_name: contract_type_name(type_id),
            optional: false,
            variadic: false,
        })
        .collect()
}

/// Synthesize positional ports for one axis across a chain of succeeding arity probes
/// `[base, step1, step2, ...]` where each step increases that axis's virtual count by 1.
fn synthesize_dynamic_positional_ports(
    chain: &[&BTreeMap<usize, u64>],
    untagged_variadic: bool,
) -> Vec<ContractPortInfo> {
    let Some(&base) = chain.first() else {
        return Vec::new();
    };
    if chain.len() == 1 {
        return build_positional_ports_single(base, untagged_variadic);
    }

    let mut added: Vec<Vec<(usize, u64)>> = Vec::new();
    for pair in chain.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        let new_ports: Vec<(usize, u64)> = next
            .iter()
            .filter(|(idx, _)| !prev.contains_key(idx))
            .map(|(&idx, &ty)| (idx, ty))
            .collect();
        added.push(new_ports);
    }

    let mut variadic_tail: Option<(usize, u64, bool)> = None;
    for pair in added.windows(2) {
        if pair[0].len() == 1 && pair[1].len() == 1 {
            let (idx0, ty0) = pair[0][0];
            let (idx1, ty1) = pair[1][0];
            if idx1 == idx0 + 1 && ty0 == ty1 {
                if idx0 > 0
                    && !base.contains_key(&idx0)
                    && base.get(&(idx0 - 1)) == Some(&ty0)
                    && base.keys().next_back() == Some(&(idx0 - 1))
                {
                    variadic_tail = Some((idx0 - 1, ty0, false));
                } else {
                    variadic_tail = Some((idx0, ty0, !base.contains_key(&idx0)));
                }
                break;
            }
        }
    }

    if let Some((start_idx, tail_type, tail_optional)) = variadic_tail {
        let mut ports = Vec::new();
        for (&idx, &ty) in base {
            if idx < start_idx {
                ports.push(ContractPortInfo {
                    index: Some(idx),
                    tag: None,
                    tag_index: None,
                    type_id: ty,
                    type_name: contract_type_name(ty),
                    optional: false,
                    variadic: false,
                });
            }
        }
        for step_added in &added {
            for &(idx, ty) in step_added {
                if idx < start_idx && !ports.iter().any(|p| p.index == Some(idx)) {
                    ports.push(ContractPortInfo {
                        index: Some(idx),
                        tag: None,
                        tag_index: None,
                        type_id: ty,
                        type_name: contract_type_name(ty),
                        optional: true,
                        variadic: false,
                    });
                }
            }
        }
        ports.sort_by_key(|p| p.index.unwrap_or(usize::MAX));
        ports.push(ContractPortInfo {
            index: Some(start_idx),
            tag: None,
            tag_index: None,
            type_id: tail_type,
            type_name: contract_type_name(tail_type),
            optional: tail_optional,
            variadic: true,
        });
        return ports;
    }

    let mut merged = base.clone();
    for step in &chain[1..] {
        for (&idx, &ty) in *step {
            merged.entry(idx).or_insert(ty);
        }
    }
    merged
        .into_iter()
        .map(|(index, type_id)| ContractPortInfo {
            index: Some(index),
            tag: None,
            tag_index: None,
            type_id,
            type_name: contract_type_name(type_id),
            optional: !base.contains_key(&index),
            variadic: false,
        })
        .collect()
}

/// Statically probe a registered kernel's port contract without instantiating it.
///
/// Invokes the kernel's existing static `get_contract` vtable entry against a read-only
/// probing [`Contract`]. No kernel instances are created and no C ABI v6 / Plugin ABI v3
/// extensions are required.
///
/// Returns `Err(Error::NotFound)` if `kernel_name` is not registered. Errors reported by
/// the kernel's `get_contract` callback itself are returned as
/// `Ok(KernelContractInfo { status: ContractProbeStatus::Error, .. })`.
pub fn probe_kernel_contract(kernel_name: &str) -> Result<KernelContractInfo> {
    let reg = lookup(kernel_name).ok_or_else(|| not_registered(kernel_name))?;
    if reg.vtable.get_contract.is_none() {
        return Ok(KernelContractInfo {
            kernel: kernel_name.to_string(),
            language: reg.language,
            status: ContractProbeStatus::Undeclared,
            inputs: Vec::new(),
            outputs: Vec::new(),
            inputs_dynamic: false,
            outputs_dynamic: false,
            required_side_packets: Vec::new(),
            error: None,
        });
    }

    let p0 = run_single_contract_probe(kernel_name, 0, 0)?;

    // Fast path: static contract that never inspected port counts.
    if !p0.probe.queried_num_inputs && !p0.probe.queried_num_outputs {
        if let Err(error) = p0.validate() {
            return Ok(KernelContractInfo {
                kernel: kernel_name.to_string(),
                language: reg.language,
                status: ContractProbeStatus::Error,
                inputs: Vec::new(),
                outputs: Vec::new(),
                inputs_dynamic: p0.probe.input_untagged_variadic
                    || !p0.probe.input_variadic_tags.is_empty()
                    || p0.probe.queried_input_names,
                outputs_dynamic: p0.probe.output_untagged_variadic
                    || !p0.probe.output_variadic_tags.is_empty()
                    || p0.probe.queried_output_names,
                required_side_packets: Vec::new(),
                error: Some(error),
            });
        }

        let mut inputs = build_positional_ports_single(
            &p0.probe.input_positional,
            p0.probe.input_untagged_variadic,
        );
        inputs.extend(build_tagged_ports(
            &p0.probe.input_tag_ids,
            &p0.probe.input_tagged_types,
            &p0.probe.input_variadic_tags,
        ));

        let mut outputs = build_positional_ports_single(
            &p0.probe.output_positional,
            p0.probe.output_untagged_variadic,
        );
        outputs.extend(build_tagged_ports(
            &p0.probe.output_tag_ids,
            &p0.probe.output_tagged_types,
            &p0.probe.output_variadic_tags,
        ));

        let inputs_dynamic = p0.probe.input_untagged_variadic
            || !p0.probe.input_variadic_tags.is_empty()
            || p0.probe.queried_input_names;
        let outputs_dynamic = p0.probe.output_untagged_variadic
            || !p0.probe.output_variadic_tags.is_empty()
            || p0.probe.queried_output_names;

        let status = if inputs.is_empty()
            && outputs.is_empty()
            && p0.required_side_packets.is_empty()
            && !inputs_dynamic
            && !outputs_dynamic
        {
            ContractProbeStatus::Undeclared
        } else if inputs_dynamic || outputs_dynamic {
            ContractProbeStatus::Dynamic
        } else {
            ContractProbeStatus::Declared
        };

        return Ok(KernelContractInfo {
            kernel: kernel_name.to_string(),
            language: reg.language,
            status,
            inputs,
            outputs,
            inputs_dynamic,
            outputs_dynamic,
            required_side_packets: p0.required_side_packets,
            error: None,
        });
    }

    // Dynamic-arity path: get_contract queried num_inputs() and/or num_outputs().
    let q_in0 = p0.probe.queried_num_inputs;
    let q_out0 = p0.probe.queried_num_outputs;

    let (base_in, base_out, base) = if p0.validate().is_ok() {
        (0usize, 0usize, p0)
    } else {
        let initial_error = p0.validate().unwrap_err();
        let mut seen_in = q_in0;
        let mut seen_out = q_out0;
        let mut tried = BTreeSet::new();
        tried.insert((0usize, 0usize));
        let mut queue: std::collections::VecDeque<(usize, usize)> = match (q_in0, q_out0) {
            (true, false) => [(1, 0), (2, 0), (3, 0), (4, 0)].into(),
            (false, true) => [(0, 1), (0, 2), (0, 3), (0, 4)].into(),
            _ => [
                (1, 1),
                (1, 0),
                (0, 1),
                (2, 1),
                (1, 2),
                (2, 2),
                (3, 1),
                (1, 3),
                (3, 3),
                (4, 1),
                (1, 4),
                (4, 4),
            ]
            .into(),
        };
        let mut found = None;
        while let Some((ni, no)) = queue.pop_front() {
            if !tried.insert((ni, no)) {
                continue;
            }
            let trial = run_single_contract_probe(kernel_name, ni, no)?;
            if trial.validate().is_ok() {
                found = Some((ni, no, trial));
                break;
            }
            // A short-circuit guard (e.g. `num_inputs() == 0 || num_inputs() != num_outputs()`)
            // may only reach the second axis once the first axis is non-zero.
            let newly_in = trial.probe.queried_num_inputs && !seen_in;
            let newly_out = trial.probe.queried_num_outputs && !seen_out;
            seen_in |= trial.probe.queried_num_inputs;
            seen_out |= trial.probe.queried_num_outputs;
            if newly_in || newly_out {
                for pair in [
                    (1, 1),
                    (2, 1),
                    (1, 2),
                    (2, 2),
                    (3, 1),
                    (1, 3),
                    (3, 3),
                    (4, 1),
                    (1, 4),
                    (4, 4),
                ] {
                    if !tried.contains(&pair) {
                        queue.push_back(pair);
                    }
                }
            }
        }
        let Some(hit) = found else {
            return Ok(KernelContractInfo {
                kernel: kernel_name.to_string(),
                language: reg.language,
                status: ContractProbeStatus::Error,
                inputs: Vec::new(),
                outputs: Vec::new(),
                inputs_dynamic: q_in0,
                outputs_dynamic: q_out0,
                required_side_packets: Vec::new(),
                error: Some(initial_error),
            });
        };
        hit
    };

    let q_in = q_in0 || base.probe.queried_num_inputs;
    let q_out = q_out0 || base.probe.queried_num_outputs;

    let mut in_steps: Vec<SingleProbeOutcome> = Vec::new();
    let mut out_steps: Vec<SingleProbeOutcome> = Vec::new();
    let mut diag_steps: Vec<SingleProbeOutcome> = Vec::new();

    if q_in {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in + delta, base_out)?;
            if trial.validate().is_ok() {
                in_steps.push(trial);
            } else {
                break;
            }
        }
    }
    if q_out {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in, base_out + delta)?;
            if trial.validate().is_ok() {
                out_steps.push(trial);
            } else {
                break;
            }
        }
    }
    if q_in && q_out && in_steps.is_empty() && out_steps.is_empty() {
        for delta in 1..=3 {
            let trial = run_single_contract_probe(kernel_name, base_in + delta, base_out + delta)?;
            if trial.validate().is_ok() {
                diag_steps.push(trial);
            } else {
                break;
            }
        }
    }

    let mut in_chain: Vec<&BTreeMap<usize, u64>> = vec![&base.probe.input_positional];
    if !in_steps.is_empty() {
        in_chain.extend(in_steps.iter().map(|s| &s.probe.input_positional));
    } else if !diag_steps.is_empty() {
        in_chain.extend(diag_steps.iter().map(|s| &s.probe.input_positional));
    }

    let mut out_chain: Vec<&BTreeMap<usize, u64>> = vec![&base.probe.output_positional];
    if !out_steps.is_empty() {
        out_chain.extend(out_steps.iter().map(|s| &s.probe.output_positional));
    } else if !diag_steps.is_empty() {
        out_chain.extend(diag_steps.iter().map(|s| &s.probe.output_positional));
    }

    let mut inputs =
        synthesize_dynamic_positional_ports(&in_chain, base.probe.input_untagged_variadic);
    inputs.extend(build_tagged_ports(
        &base.probe.input_tag_ids,
        &base.probe.input_tagged_types,
        &base.probe.input_variadic_tags,
    ));

    let mut outputs =
        synthesize_dynamic_positional_ports(&out_chain, base.probe.output_untagged_variadic);
    outputs.extend(build_tagged_ports(
        &base.probe.output_tag_ids,
        &base.probe.output_tagged_types,
        &base.probe.output_variadic_tags,
    ));

    let inputs_dynamic = q_in
        || base.probe.input_untagged_variadic
        || !base.probe.input_variadic_tags.is_empty()
        || base.probe.queried_input_names;
    let outputs_dynamic = q_out
        || base.probe.output_untagged_variadic
        || !base.probe.output_variadic_tags.is_empty()
        || base.probe.queried_output_names;

    Ok(KernelContractInfo {
        kernel: kernel_name.to_string(),
        language: reg.language,
        status: ContractProbeStatus::Dynamic,
        inputs,
        outputs,
        inputs_dynamic,
        outputs_dynamic,
        required_side_packets: base.required_side_packets,
        error: None,
    })
}
