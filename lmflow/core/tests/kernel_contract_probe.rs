use std::ffi::c_void;

use lmflow::kernel::{
    probe_kernel_contract, register_kernel as register_raw_kernel, ContractProbeStatus,
    KernelLanguage, KernelVTable,
};
use lmflow::packet::{fnv1a_type_id, register_type_descriptor, type_id};
use lmflow::{register_kernel, Error, Kernel, KernelContract, KernelCtx};

#[derive(Default)]
struct FixedTypedKernel;

impl Kernel for FixedTypedKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::I64);
        c.input_any(1);
        c.output_type(0, type_id::BUFFER);
        c.require_side_packet("weights");
        c.require_side_packet("labels");
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct EmptyDefaultContractKernel;

impl Kernel for EmptyDefaultContractKernel {
    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct TaggedPortKernel;

impl Kernel for TaggedPortKernel {
    fn get_contract(c: &mut KernelContract) {
        if let Some(video) = c.input_id("VIDEO", 0) {
            c.input_type(video, type_id::BUFFER);
        }
        if let Some(m0) = c.input_id("MASK", 0) {
            c.input_type(m0, type_id::BUFFER);
        }
        if let Some(m1) = c.input_id("MASK", 1) {
            c.input_type(m1, type_id::BYTES);
        }
        // Presence-only tag lookup without set_type should report `any`.
        let _ = c.input_id("META", 0);
        if let Some(out) = c.output_id("OUT", 0) {
            c.output_type(out, type_id::STR);
        }
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct MixedPositionalAndTaggedKernel;

impl Kernel for MixedPositionalAndTaggedKernel {
    fn get_contract(c: &mut KernelContract) {
        if let Some(tag_in) = c.input_id("CTRL", 0) {
            c.input_type(tag_in, type_id::BOOL);
        }
        c.input_type(0, type_id::I64);
        c.output_type(0, type_id::F64);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct VariadicTaggedLoopKernel;

impl Kernel for VariadicTaggedLoopKernel {
    fn get_contract(c: &mut KernelContract) {
        let mut i = 0;
        while let Some(id) = c.input_id("STREAM", i) {
            c.input_type(id, type_id::BUFFER);
            i += 1;
        }
        c.output_type(0, type_id::BUFFER);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct SplitLikeVariadicOutputKernel;

impl Kernel for SplitLikeVariadicOutputKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_any(0);
        for i in 0..c.num_outputs() {
            c.output_any(i);
        }
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct ImageReadLikeOptionalInputKernel;

impl Kernel for ImageReadLikeOptionalInputKernel {
    fn get_contract(c: &mut KernelContract) {
        if c.num_inputs() != 0 {
            c.input_type(0, type_id::STR);
        }
        c.output_type(0, type_id::BUFFER);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct SumNLikeMinOneVariadicKernel;

impl Kernel for SumNLikeMinOneVariadicKernel {
    fn get_contract(c: &mut KernelContract) {
        if c.num_inputs() < 1 {
            c.set_error("requires at least 1 input");
            return;
        }
        for i in 0..c.num_inputs() {
            c.input_type(i, type_id::I64);
        }
        c.output_type(0, type_id::I64);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct CtrlPlusVariadicDataKernel;

impl Kernel for CtrlPlusVariadicDataKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::I64);
        for i in 1..c.num_inputs() {
            c.input_type(i, type_id::BUFFER);
        }
        c.output_type(0, type_id::BUFFER);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct StrictExactArityKernel;

impl Kernel for StrictExactArityKernel {
    fn get_contract(c: &mut KernelContract) {
        if c.num_inputs() != 2 {
            c.set_error("needs exactly 2 inputs");
            return;
        }
        c.input_type(0, type_id::I64);
        c.input_type(1, type_id::F64);
        c.output_type(0, type_id::F64);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct CoupledArityKernel;

impl Kernel for CoupledArityKernel {
    fn get_contract(c: &mut KernelContract) {
        if c.num_inputs() == 0 || c.num_inputs() != c.num_outputs() {
            c.set_error("inputs and outputs must have equal positive count");
            return;
        }
        for i in 0..c.num_inputs() {
            c.input_type(i, type_id::I64);
            c.output_type(i, type_id::I64);
        }
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct CustomTypeKernel;

const CUSTOM_TYPE_NAME: &str = "lmflow.test.ProbeCustomPayload";

impl Kernel for CustomTypeKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, fnv1a_type_id(CUSTOM_TYPE_NAME));
        c.output_type(0, type_id::BYTES);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct PanickingContractKernel;

impl Kernel for PanickingContractKernel {
    fn get_contract(_: &mut KernelContract) {
        panic!("probe contract panic");
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct InvalidTypeContractKernel;

impl Kernel for InvalidTypeContractKernel {
    fn get_contract(c: &mut KernelContract) {
        c.input_type(0, type_id::HOST_OBJECT);
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct DuplicateSidePacketKernel;

impl Kernel for DuplicateSidePacketKernel {
    fn get_contract(c: &mut KernelContract) {
        c.require_side_packet("dup");
        c.require_side_packet("dup");
    }

    fn process(&mut self, _: &mut KernelCtx) -> lmflow::Result<()> {
        Ok(())
    }
}

unsafe extern "C" fn raw_noop_process(_instance: *mut c_void, _ctx: *mut c_void) -> i32 {
    0
}

#[test]
fn probes_fixed_typed_and_side_packet_contract() {
    let name = "ProbeFixedTyped";
    register_kernel::<FixedTypedKernel>(name).unwrap();

    let info = probe_kernel_contract(name).unwrap();
    assert_eq!(info.kernel, name);
    assert_eq!(info.language, KernelLanguage::Rust);
    assert_eq!(info.status, ContractProbeStatus::Declared);
    assert!(!info.inputs_dynamic);
    assert!(!info.outputs_dynamic);
    assert_eq!(info.error, None);
    assert_eq!(info.inputs.len(), 2);
    assert_eq!(info.inputs[0].index, Some(0));
    assert_eq!(info.inputs[0].type_name, "I64");
    assert_eq!(info.inputs[0].type_id, type_id::I64);
    assert!(!info.inputs[0].optional && !info.inputs[0].variadic);
    assert_eq!(info.inputs[1].index, Some(1));
    assert_eq!(info.inputs[1].type_name, "any");
    assert_eq!(info.inputs[1].type_id, type_id::NONE);
    assert_eq!(info.outputs.len(), 1);
    assert_eq!(info.outputs[0].index, Some(0));
    assert_eq!(info.outputs[0].type_name, "Buffer");
    assert_eq!(info.required_side_packets, vec!["weights", "labels"]);
}

#[test]
fn probes_missing_and_empty_get_contract_as_undeclared() {
    let raw_name = "ProbeRawNoContract";
    let vt = KernelVTable {
        create: None,
        get_contract: None,
        initialize: None,
        begin_run: None,
        process: Some(raw_noop_process),
        end_run: None,
        shutdown: None,
        destroy: None,
    };
    unsafe { register_raw_kernel(raw_name, vt, std::ptr::null_mut(), KernelLanguage::C) }.unwrap();

    let raw_info = probe_kernel_contract(raw_name).unwrap();
    assert_eq!(raw_info.language, KernelLanguage::C);
    assert_eq!(raw_info.status, ContractProbeStatus::Undeclared);
    assert!(raw_info.inputs.is_empty() && raw_info.outputs.is_empty());

    let empty_name = "ProbeEmptyDefaultContract";
    register_kernel::<EmptyDefaultContractKernel>(empty_name).unwrap();
    let empty_info = probe_kernel_contract(empty_name).unwrap();
    assert_eq!(empty_info.status, ContractProbeStatus::Undeclared);
    assert!(empty_info.inputs.is_empty() && empty_info.outputs.is_empty());
}

#[test]
fn probes_tagged_mixed_and_variadic_tagged_ports() {
    let tagged_name = "ProbeTaggedPorts";
    register_kernel::<TaggedPortKernel>(tagged_name).unwrap();
    let info = probe_kernel_contract(tagged_name).unwrap();
    assert_eq!(info.status, ContractProbeStatus::Declared);
    assert_eq!(info.inputs.len(), 4);
    assert_eq!(info.inputs[0].tag.as_deref(), Some("MASK"));
    assert_eq!(info.inputs[0].tag_index, Some(0));
    assert_eq!(info.inputs[0].type_name, "Buffer");
    assert_eq!(info.inputs[1].tag.as_deref(), Some("MASK"));
    assert_eq!(info.inputs[1].tag_index, Some(1));
    assert_eq!(info.inputs[1].type_name, "Bytes");
    assert_eq!(info.inputs[2].tag.as_deref(), Some("META"));
    assert_eq!(info.inputs[2].type_name, "any");
    assert_eq!(info.inputs[3].tag.as_deref(), Some("VIDEO"));
    assert_eq!(info.inputs[3].type_name, "Buffer");
    assert_eq!(info.outputs.len(), 1);
    assert_eq!(info.outputs[0].tag.as_deref(), Some("OUT"));
    assert_eq!(info.outputs[0].type_name, "Str");

    // Mixed positional + tagged must not collide regardless of declaration order.
    let mixed_name = "ProbeMixedPositionalAndTagged";
    register_kernel::<MixedPositionalAndTaggedKernel>(mixed_name).unwrap();
    let mixed = probe_kernel_contract(mixed_name).unwrap();
    assert_eq!(mixed.status, ContractProbeStatus::Declared);
    assert_eq!(mixed.inputs.len(), 2);
    assert_eq!(mixed.inputs[0].index, Some(0));
    assert_eq!(mixed.inputs[0].type_name, "I64");
    assert_eq!(mixed.inputs[1].tag.as_deref(), Some("CTRL"));
    assert_eq!(mixed.inputs[1].type_name, "Bool");

    // Unbounded while-loop over InputId("STREAM", i) must terminate and collapse to variadic.
    let var_tag_name = "ProbeVariadicTaggedLoop";
    register_kernel::<VariadicTaggedLoopKernel>(var_tag_name).unwrap();
    let var_tag = probe_kernel_contract(var_tag_name).unwrap();
    assert_eq!(var_tag.status, ContractProbeStatus::Dynamic);
    assert!(var_tag.inputs_dynamic);
    assert!(!var_tag.outputs_dynamic);
    assert_eq!(var_tag.inputs.len(), 1);
    assert_eq!(var_tag.inputs[0].tag.as_deref(), Some("STREAM"));
    assert!(var_tag.inputs[0].variadic);
    assert_eq!(var_tag.inputs[0].type_name, "Buffer");
}

#[test]
fn probes_dynamic_optional_variadic_and_coupled_arity_patterns() {
    // 1. SplitKernel pattern: fixed input 0 (any), 0..N variadic outputs (any).
    let split = "ProbeSplitLike";
    register_kernel::<SplitLikeVariadicOutputKernel>(split).unwrap();
    let split_info = probe_kernel_contract(split).unwrap();
    assert_eq!(split_info.status, ContractProbeStatus::Dynamic);
    assert!(!split_info.inputs_dynamic);
    assert!(split_info.outputs_dynamic);
    assert_eq!(split_info.inputs.len(), 1);
    assert!(!split_info.inputs[0].variadic && !split_info.inputs[0].optional);
    assert_eq!(split_info.outputs.len(), 1);
    assert_eq!(split_info.outputs[0].index, Some(0));
    assert_eq!(split_info.outputs[0].type_name, "any");
    assert!(split_info.outputs[0].optional && split_info.outputs[0].variadic);

    // 2. ImageRead pattern: optional Str input 0, fixed Buffer output 0.
    let img = "ProbeImageReadLike";
    register_kernel::<ImageReadLikeOptionalInputKernel>(img).unwrap();
    let img_info = probe_kernel_contract(img).unwrap();
    assert_eq!(img_info.status, ContractProbeStatus::Dynamic);
    assert!(img_info.inputs_dynamic);
    assert!(!img_info.outputs_dynamic);
    assert_eq!(img_info.inputs.len(), 1);
    assert_eq!(img_info.inputs[0].index, Some(0));
    assert_eq!(img_info.inputs[0].type_name, "Str");
    assert!(img_info.inputs[0].optional && !img_info.inputs[0].variadic);
    assert_eq!(img_info.outputs.len(), 1);
    assert_eq!(img_info.outputs[0].type_name, "Buffer");

    // 3. SumN pattern: requires >= 1 I64 input, variadic.
    let sum_n = "ProbeSumNLike";
    register_kernel::<SumNLikeMinOneVariadicKernel>(sum_n).unwrap();
    let sum_info = probe_kernel_contract(sum_n).unwrap();
    assert_eq!(sum_info.status, ContractProbeStatus::Dynamic);
    assert!(sum_info.inputs_dynamic);
    assert_eq!(sum_info.inputs.len(), 1);
    assert_eq!(sum_info.inputs[0].index, Some(0));
    assert_eq!(sum_info.inputs[0].type_name, "I64");
    assert!(!sum_info.inputs[0].optional && sum_info.inputs[0].variadic);

    // 4. Fixed control input 0 (I64) + 0..N variadic Buffer inputs starting at index 1.
    let ctrl = "ProbeCtrlPlusVariadicData";
    register_kernel::<CtrlPlusVariadicDataKernel>(ctrl).unwrap();
    let ctrl_info = probe_kernel_contract(ctrl).unwrap();
    assert_eq!(ctrl_info.status, ContractProbeStatus::Dynamic);
    assert_eq!(ctrl_info.inputs.len(), 2);
    assert_eq!(ctrl_info.inputs[0].index, Some(0));
    assert_eq!(ctrl_info.inputs[0].type_name, "I64");
    assert!(!ctrl_info.inputs[0].optional && !ctrl_info.inputs[0].variadic);
    assert_eq!(ctrl_info.inputs[1].index, Some(1));
    assert_eq!(ctrl_info.inputs[1].type_name, "Buffer");
    assert!(ctrl_info.inputs[1].optional && ctrl_info.inputs[1].variadic);

    // 5. Exact arity check (num_inputs() != 2).
    let strict = "ProbeStrictExactArity";
    register_kernel::<StrictExactArityKernel>(strict).unwrap();
    let strict_info = probe_kernel_contract(strict).unwrap();
    assert_eq!(strict_info.status, ContractProbeStatus::Dynamic);
    assert_eq!(strict_info.inputs.len(), 2);
    assert_eq!(strict_info.inputs[0].type_name, "I64");
    assert_eq!(strict_info.inputs[1].type_name, "F64");
    assert!(!strict_info.inputs[0].variadic && !strict_info.inputs[1].variadic);

    // 6. Coupled num_inputs() == num_outputs() >= 1.
    let coupled = "ProbeCoupledArity";
    register_kernel::<CoupledArityKernel>(coupled).unwrap();
    let coupled_info = probe_kernel_contract(coupled).unwrap();
    assert_eq!(coupled_info.status, ContractProbeStatus::Dynamic);
    assert!(coupled_info.inputs_dynamic && coupled_info.outputs_dynamic);
    assert_eq!(coupled_info.inputs.len(), 1);
    assert!(coupled_info.inputs[0].variadic && !coupled_info.inputs[0].optional);
    assert_eq!(coupled_info.outputs.len(), 1);
    assert!(coupled_info.outputs[0].variadic && !coupled_info.outputs[0].optional);
}

#[test]
fn probes_custom_registered_type_and_reports_errors_gracefully() {
    let custom_id = fnv1a_type_id(CUSTOM_TYPE_NAME);
    register_type_descriptor(custom_id, CUSTOM_TYPE_NAME, 16, 8).unwrap();
    let custom_name = "ProbeCustomType";
    register_kernel::<CustomTypeKernel>(custom_name).unwrap();
    let custom_info = probe_kernel_contract(custom_name).unwrap();
    assert_eq!(custom_info.status, ContractProbeStatus::Declared);
    assert_eq!(custom_info.inputs[0].type_id, custom_id);
    assert_eq!(custom_info.inputs[0].type_name, CUSTOM_TYPE_NAME);

    let panic_name = "ProbePanickingContract";
    register_kernel::<PanickingContractKernel>(panic_name).unwrap();
    let panic_info = probe_kernel_contract(panic_name).unwrap();
    assert_eq!(panic_info.status, ContractProbeStatus::Error);
    assert!(
        panic_info
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("probe contract panic"),
        "{panic_info:?}"
    );

    let invalid_type_name = "ProbeInvalidHostObjectContract";
    register_kernel::<InvalidTypeContractKernel>(invalid_type_name).unwrap();
    let invalid_info = probe_kernel_contract(invalid_type_name).unwrap();
    assert_eq!(invalid_info.status, ContractProbeStatus::Error);
    assert!(
        invalid_info
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("LMFLOW_TYPE_HOST_OBJECT"),
        "{invalid_info:?}"
    );

    let dup_side_name = "ProbeDuplicateSidePacket";
    register_kernel::<DuplicateSidePacketKernel>(dup_side_name).unwrap();
    let dup_info = probe_kernel_contract(dup_side_name).unwrap();
    assert_eq!(dup_info.status, ContractProbeStatus::Error);
    assert!(
        dup_info
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("more than once"),
        "{dup_info:?}"
    );

    let missing = probe_kernel_contract("__definitely_unregistered_probe_kernel__").unwrap_err();
    assert!(matches!(missing, Error::NotFound(_)), "{missing:?}");
}
