//! TOSA 1.0 to OpenVINO IR lowering.
//!
//! This module intentionally owns the OpenVINO IR (version 11) XML and weights encoding.
//! Portable crates expose only the verified TOSA model and provider-neutral analysis; no
//! OpenVINO type, header, or dependency crosses the backend boundary, so this encoder compiles
//! and unit-tests on every platform.
//!
//! Emission order is load-bearing: `Parameter` layers are written first in input-slot order and
//! `Result` layers last in output-slot order, because the IR frontend builds its parameter and
//! result vectors in encounter order and those indices drive the runtime's
//! `set_input/output_tensor_by_index` calls. Every layer, tensor, and attribute string written
//! into the document is generated from fixed tables and integer IDs — TOSA-declared names never
//! reach the XML, so no escaping surface exists.

// Builds without a detected OpenVINO runtime type-check and unit-test this backend-local
// encoder, but only the native runtime modules call it from `load_program`.
#![cfg_attr(not(va_openvino), allow(dead_code))]

#[cfg(test)]
mod compressed_tests;
mod constant_weights;
mod gelu;
#[cfg(test)]
pub(crate) mod language_model_tests;
mod normalization;
mod packed_fp8;
#[cfg(test)]
pub(crate) mod residual_tests;
mod softmax;

use std::fmt;
use std::fmt::Write as _;

use virtio_accel_tosa::{
    AnalysisError, AnalyzedValueKind, CapabilityDescriptor, DType, DTypeCapability,
    DTypeConstraints, Error as ParseError, ExtensionSet, GraphCapabilities, Level,
    NanPropagationMode, Op, OpAttributes, OperatorCapability, OperatorConstraints, ProfileSet,
    RuntimeConditionSupport, Target, TosaAnalysis, ValueId, ValueRoles, Version, parse,
};

/// TOSA target currently lowered by the OpenVINO backend.
pub const OPENVINO_TOSA_TARGET: Target = Target::new(
    Version::TOSA_1_0,
    ProfileSet::FLOATING_POINT,
    Level::Level8K,
    ExtensionSet::NONE,
);

/// TOSA integer-profile target lowered with exact INT8 storage and INT32 arithmetic.
pub const OPENVINO_TOSA_INTEGER_TARGET: Target = Target::new(
    Version::TOSA_1_0,
    ProfileSet::INTEGER,
    Level::Level8K,
    ExtensionSet::NONE,
);

/// TOSA FP8 target (ADR 0009), mirroring `VULKAN_TOSA_FP8_TARGET` exactly.
///
/// TOSA gates FP8 legality on the `FP8E4M3` / `FP8E5M2` extensions rather than on the base
/// floating-point profile, so the FP8 envelope is a distinct *target* rather than a dtype
/// narrowing of [`OPENVINO_TOSA_TARGET`] -- unlike FP16, which shares the float target identity.
pub const OPENVINO_TOSA_FP8_TARGET: Target = Target::new(
    Version::TOSA_1_0,
    ProfileSet::FLOATING_POINT,
    Level::Level8K,
    ExtensionSet::FP8E4M3.union(ExtensionSet::FP8E5M2),
);

/// Mixed integer/float target for packed storage and graph-proven embedding indices.
pub const OPENVINO_TOSA_QUANTIZED_TARGET: Target = Target::new(
    Version::TOSA_1_0,
    ProfileSet::FLOATING_POINT.union(ProfileSet::INTEGER),
    Level::Level8K,
    ExtensionSet::NONE,
);
pub const OPENVINO_TOSA_QUANTIZED_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    target: OPENVINO_TOSA_QUANTIZED_TARGET,
    dtypes: &[
        DTypeCapability::new(DType::BOOL, ValueRoles::ALL),
        DTypeCapability::new(DType::INT8, ValueRoles::ALL),
        DTypeCapability::new(DType::INT32, ValueRoles::ALL),
        DTypeCapability::new(DType::FP32, ValueRoles::ALL),
        DTypeCapability::new(DType::FP16, ValueRoles::ALL),
    ],
    operators: OPENVINO_FLOAT_OPERATORS,
    graph: GraphCapabilities {
        max_regions: 1,
        max_blocks: 1,
        dynamic_shapes: false,
        runtime_conditions: RuntimeConditionSupport::ProvenBoundedOrByteLookup,
    },
};

/// Same packed-storage operations, with an explicitly FP16 numerical contract.
pub const OPENVINO_TOSA_QUANTIZED_FP16_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    dtypes: &[
        DTypeCapability::new(DType::INT8, ValueRoles::ALL),
        DTypeCapability::new(DType::INT32, ValueRoles::ALL),
        DTypeCapability::new(DType::FP16, ValueRoles::ALL),
    ],
    ..OPENVINO_TOSA_QUANTIZED_CAPABILITY
};
const FLOAT_DTYPES: &[DTypeCapability] = &[
    DTypeCapability::new(DType::FP16, ValueRoles::ALL),
    DTypeCapability::new(DType::FP32, ValueRoles::ALL),
    DTypeCapability::new(DType::BOOL, ValueRoles::ALL),
    DTypeCapability::new(DType::INT32, ValueRoles::ALL),
    DTypeCapability::constrained(
        DType::INT8,
        ValueRoles::CONSTANT,
        DTypeConstraints::PARAMETER_ONLY,
    ),
];

const INTEGER_DTYPES: &[DTypeCapability] = &[
    DTypeCapability::new(DType::INT8, ValueRoles::ALL),
    DTypeCapability::new(
        DType::INT32,
        ValueRoles::OUTPUT
            .union(ValueRoles::CONSTANT)
            .union(ValueRoles::INTERMEDIATE),
    ),
];

const FLOAT_OPERATORS: &[OperatorCapability] = &[
    OperatorCapability::constrained(Op::ARGMAX, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::constrained(Op::MATMUL, OperatorConstraints::ZERO_ZERO_POINTS),
    OperatorCapability::constrained(
        Op::MAX_POOL2D,
        OperatorConstraints::PROPAGATING_NAN.union(OperatorConstraints::ZERO_PADDING),
    ),
    OperatorCapability::constrained(Op::CLAMP, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::new(Op::ERF),
    OperatorCapability::new(Op::SIGMOID),
    OperatorCapability::new(Op::TANH),
    OperatorCapability::new(Op::ADD),
    OperatorCapability::new(Op::LOGICAL_AND),
    OperatorCapability::new(Op::LOGICAL_OR),
    OperatorCapability::new(Op::LOGICAL_XOR),
    OperatorCapability::constrained(Op::MAXIMUM, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::constrained(Op::MINIMUM, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::constrained(Op::MUL, OperatorConstraints::ZERO_SHIFT),
    OperatorCapability::new(Op::POW),
    OperatorCapability::new(Op::SUB),
    OperatorCapability::new(Op::ABS),
    OperatorCapability::new(Op::CEIL),
    OperatorCapability::new(Op::COS),
    OperatorCapability::new(Op::EXP),
    OperatorCapability::new(Op::FLOOR),
    OperatorCapability::new(Op::LOG),
    OperatorCapability::new(Op::LOGICAL_NOT),
    OperatorCapability::constrained(Op::NEGATE, OperatorConstraints::ZERO_ZERO_POINTS),
    OperatorCapability::new(Op::RECIPROCAL),
    OperatorCapability::new(Op::RSQRT),
    OperatorCapability::new(Op::SIN),
    OperatorCapability::new(Op::SELECT),
    OperatorCapability::new(Op::EQUAL),
    OperatorCapability::new(Op::GREATER),
    OperatorCapability::new(Op::GREATER_EQUAL),
    OperatorCapability::constrained(Op::REDUCE_MAX, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::constrained(Op::REDUCE_MIN, OperatorConstraints::PROPAGATING_NAN),
    OperatorCapability::new(Op::REDUCE_PRODUCT),
    OperatorCapability::new(Op::REDUCE_SUM),
    OperatorCapability::new(Op::CONCAT),
    OperatorCapability::constrained(Op::RESHAPE, OperatorConstraints::CONSTANT_PARAMETERS),
    OperatorCapability::new(Op::REVERSE),
    OperatorCapability::new(Op::TRANSPOSE),
    OperatorCapability::new(Op::CONST),
    OperatorCapability::new(Op::CONST_SHAPE),
    OperatorCapability::new(Op::IDENTITY),
];

// CAST extends the OpenVINO tiers without changing the historical common
// float list shared with other providers.
const CAST_CAPABILITY: OperatorCapability = OperatorCapability::new(Op::CAST);

// Backend-specific extensions leave the historical cross-provider common list
// unchanged. In particular, Core ML need not claim OpenVINO's integer lookup path.
const OPENVINO_FLOAT_OPERATORS: &[OperatorCapability] = &{
    let mut extended = [CAST_CAPABILITY; FLOAT_OPERATORS.len() + 3];
    extended[FLOAT_OPERATORS.len() + 1] =
        OperatorCapability::constrained(Op::SLICE, OperatorConstraints::CONSTANT_PARAMETERS);
    extended[FLOAT_OPERATORS.len() + 2] = OperatorCapability::new(Op::GATHER);
    let mut i = 0;
    while i < FLOAT_OPERATORS.len() {
        extended[i] = FLOAT_OPERATORS[i];
        i += 1;
    }
    extended
};

/// The FP8 tier's operators: every shared float operator, plus `CAST` as the narrowing path the
/// Vulkan FP8 tier also carries. Built from [`FLOAT_OPERATORS`] rather than restated, so the two
/// envelopes cannot drift.
const FLOAT8_OPERATORS: &[OperatorCapability] = &{
    let mut extended = [CAST_CAPABILITY; FLOAT_OPERATORS.len() + 2];
    extended[FLOAT_OPERATORS.len() + 1] =
        OperatorCapability::constrained(Op::SLICE, OperatorConstraints::CONSTANT_PARAMETERS);
    let mut index = 0;
    while index < FLOAT_OPERATORS.len() {
        extended[index] = FLOAT_OPERATORS[index];
        index += 1;
    }
    extended
};

/// The FP8 tier's dtypes: both encodings in every role, plus FP16 because TOSA's FP8 `MATMUL`
/// produces an FP16 result, INT32 for ARGMAX, and FP32 for explicit activation conversion.
/// Exact activation conversion requires the device's explicit FP32 precision policy.
const FLOAT8_DTYPES: &[DTypeCapability] = &[
    DTypeCapability::new(DType::FP8E4M3, ValueRoles::ALL),
    DTypeCapability::new(DType::FP8E5M2, ValueRoles::ALL),
    DTypeCapability::new(DType::FP16, ValueRoles::ALL),
    DTypeCapability::new(DType::INT32, ValueRoles::ALL),
    DTypeCapability::new(DType::FP32, ValueRoles::ALL),
    DTypeCapability::constrained(
        DType::INT8,
        ValueRoles::CONSTANT,
        DTypeConstraints::PARAMETER_ONLY,
    ),
];

// Native FP8 devices without an explicit FP32 policy retain the original FP16 envelope.
pub(crate) const OPENVINO_TOSA_FP8_FP16_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    dtypes: &[
        DTypeCapability::new(DType::FP8E4M3, ValueRoles::ALL),
        DTypeCapability::new(DType::FP8E5M2, ValueRoles::ALL),
        DTypeCapability::new(DType::FP16, ValueRoles::ALL),
        DTypeCapability::new(DType::INT32, ValueRoles::ALL),
        DTypeCapability::constrained(
            DType::INT8,
            ValueRoles::CONSTANT,
            DTypeConstraints::PARAMETER_ONLY,
        ),
    ],
    ..OPENVINO_TOSA_FP8_CAPABILITY
};

const INTEGER_OPERATORS: &[OperatorCapability] = &[
    OperatorCapability::new(Op::CONST),
    OperatorCapability::new(Op::IDENTITY),
    OperatorCapability::new(Op::MATMUL),
];

/// Conservative floating-profile capability boundary for OpenVINO lowering.
pub const OPENVINO_TOSA_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    target: OPENVINO_TOSA_TARGET,
    dtypes: FLOAT_DTYPES,
    operators: OPENVINO_FLOAT_OPERATORS,
    graph: GraphCapabilities {
        max_regions: 1,
        max_blocks: 1,
        dynamic_shapes: false,
        runtime_conditions: RuntimeConditionSupport::ProvenBoundedOrByteLookup,
    },
};

/// Conservative exact integer-profile capability boundary for OpenVINO lowering.
pub const OPENVINO_TOSA_INTEGER_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    target: OPENVINO_TOSA_INTEGER_TARGET,
    dtypes: INTEGER_DTYPES,
    operators: INTEGER_OPERATORS,
    graph: GraphCapabilities {
        max_regions: 1,
        max_blocks: 1,
        dynamic_shapes: false,
        runtime_conditions: RuntimeConditionSupport::None,
    },
};

/// FP8 capability boundary (ADR 0009): `(FP8, FP8) -> FP16` MATMUL and exact FP8 data movement.
pub const OPENVINO_TOSA_FP8_CAPABILITY: CapabilityDescriptor = CapabilityDescriptor {
    target: OPENVINO_TOSA_FP8_TARGET,
    dtypes: FLOAT8_DTYPES,
    // The float tier's envelope plus CAST, narrowed by dtype rather than by a restated list --
    // close to how the FP16 tier relates to FP32. TOSA's own per-operator dtype rules do the real
    // constraining: it admits no FP8 elementwise operator, so an FP8-typed ADD is rejected by
    // `analyze_for` even though ADD appears here. What that leaves reachable is FP8 MATMUL, FP8
    // data movement, FP8 CAST, and FP16 arithmetic over FP8-sourced operands -- a superset of the
    // Vulkan FP8 tier, so any graph Vulkan admits is admitted here too.
    operators: FLOAT8_OPERATORS,
    graph: GraphCapabilities {
        max_regions: 1,
        max_blocks: 1,
        dynamic_shapes: false,
        runtime_conditions: RuntimeConditionSupport::None,
    },
};

/// The descriptor that governs `target`, or `None` if this backend does not lower it.
///
/// Admission must consult the descriptor for the target actually being lowered rather than a
/// fixed one: the FP8 tier carries operators (`CAST`) the float tier does not, and rejects most
/// of the operators the float tier admits, so one hardcoded descriptor cannot gate both.
fn capability_for(target: Target) -> Option<&'static CapabilityDescriptor> {
    if target == OPENVINO_TOSA_TARGET {
        Some(&OPENVINO_TOSA_CAPABILITY)
    } else if target == OPENVINO_TOSA_INTEGER_TARGET {
        Some(&OPENVINO_TOSA_INTEGER_CAPABILITY)
    } else if target == OPENVINO_TOSA_QUANTIZED_TARGET {
        Some(&OPENVINO_TOSA_QUANTIZED_CAPABILITY)
    } else if target == OPENVINO_TOSA_FP8_TARGET {
        Some(&OPENVINO_TOSA_FP8_CAPABILITY)
    } else {
        None
    }
}

/// Weights-blob entries are aligned generously so every element type loads aligned.
const WEIGHTS_ALIGNMENT: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringError {
    Parse(ParseError),
    Analysis(AnalysisError),
    UnsupportedGraph,
    UnsupportedType(DType),
    UnsupportedOperator(Op),
    InvalidConstant,
    ResourceLimit,
}

impl fmt::Display for LoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for LoweringError {}

/// Element kinds this lowering writes into IR documents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OvElement {
    F32,
    F16,
    F8E4M3,
    F8E5M2,
    /// Internal constant storage only; never a model boundary or a TOSA dtype.
    I4,
    I8,
    I32,
    I64,
    Bool,
}

impl OvElement {
    /// The `element_type` attribute spelling.
    pub(crate) const fn element_type(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::F8E4M3 => "f8e4m3",
            Self::F8E5M2 => "f8e5m2",
            Self::I4 => "i4",
            Self::I8 => "i8",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::Bool => "boolean",
        }
    }

    /// The port `precision` attribute spelling.
    const fn precision(self) -> &'static str {
        match self {
            Self::F32 => "FP32",
            Self::F16 => "FP16",
            // Not "FP8E4M3": OpenVINO writes the FP8 port precisions without the FP prefix.
            Self::F8E4M3 => "F8E4M3",
            Self::F8E5M2 => "F8E5M2",
            Self::I4 => "I4",
            Self::I8 => "I8",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::Bool => "BOOL",
        }
    }

    /// Storage bytes per scalar.
    pub(crate) const fn scalar_bytes(self) -> u32 {
        match self {
            Self::I4 => panic!("packed constants have no whole-byte scalar size"),
            Self::F32 | Self::I32 => 4,
            Self::F16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 => 1,
            Self::I64 => 8,
            Self::Bool => 1,
        }
    }

    fn for_dtype(dtype: DType) -> Result<Self, LoweringError> {
        match dtype {
            DType::FP32 => Ok(Self::F32),
            DType::FP16 => Ok(Self::F16),
            DType::FP8E4M3 => Ok(Self::F8E4M3),
            DType::FP8E5M2 => Ok(Self::F8E5M2),
            DType::INT8 => Ok(Self::I8),
            DType::INT32 => Ok(Self::I32),
            DType::BOOL => Ok(Self::Bool),
            _ => Err(LoweringError::UnsupportedType(dtype)),
        }
    }
}

/// A model-boundary element type; I4 and I64 stay internal to the graph.
fn boundary_element(dtype: DType) -> Result<OvElement, LoweringError> {
    match dtype {
        DType::FP16 => Ok(OvElement::F16),
        DType::FP32 => Ok(OvElement::F32),
        DType::FP8E4M3 => Ok(OvElement::F8E4M3),
        DType::FP8E5M2 => Ok(OvElement::F8E5M2),
        DType::INT8 => Ok(OvElement::I8),
        DType::INT32 => Ok(OvElement::I32),
        DType::BOOL => Ok(OvElement::Bool),
        _ => Err(LoweringError::UnsupportedType(dtype)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoweredFeatureRole {
    Input,
    Output,
}

/// One model-boundary tensor and the binding slot that carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoweredFeature {
    pub slot: u32,
    pub role: LoweredFeatureRole,
    /// Index within the model's inputs or outputs, for `*_tensor_by_index` access.
    pub io_index: u32,
    pub element: OvElement,
    pub dims: Vec<i64>,
    /// Exact tensor bytes: the required length of a binding over this slot.
    pub byte_len: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct LoweredModel {
    pub requires_fp32: bool,
    pub xml: Vec<u8>,
    pub weights: Vec<u8>,
    pub features: Vec<LoweredFeature>,
}

/// A one-element FP8 `IDENTITY` document, for asking a device's compiler whether it accepts FP8
/// at all.
///
/// Built through the same [`IrBuilder`] the real lowering uses, so it cannot drift from the
/// document format that is known to work -- hand-written probe XML would be a second format to
/// keep correct. FP8E4M3 stands in for both encodings: a compiler with no FP8 support at all
/// rejects the type, and one that supports the extension supports both halves of it.
pub(crate) fn fp8_probe_document() -> LoweredModel {
    probe_document(OvElement::F8E4M3)
}
pub(crate) fn fp32_probe_document() -> LoweredModel {
    probe_document(OvElement::F32)
}
fn probe_document(element: OvElement) -> LoweredModel {
    const DIMS: &[i64] = &[1];
    // Three layers and two values: inside every bound `IrBuilder::new` checks.
    let mut builder = IrBuilder::new(2).expect("a three-layer document is always within bounds");
    let parameter = builder.emit_layer(
        "Parameter",
        "opset1",
        "fp8_probe_input",
        &format!("shape=\"1\" element_type=\"{}\"", element.element_type()),
        &[],
        &[(element, DIMS)],
    )[0];
    let identity = builder.emit_layer(
        "Convert",
        "opset1",
        "fp8_probe_identity",
        &format!("destination_type=\"{}\"", element.element_type()),
        &[(parameter, DIMS)],
        &[(element, DIMS)],
    )[0];
    builder.emit_layer(
        "Result",
        "opset1",
        "fp8_probe_output",
        "",
        &[(identity, DIMS)],
        &[],
    );
    builder.finish()
}

/// Whether the initial OpenVINO lowering tier can lower `op` for supported types and attributes.
pub const fn supports_tosa_operator(op: Op) -> bool {
    OPENVINO_TOSA_CAPABILITY.supports_operator(op)
}

/// Whether this lowering can expose `dtype` at an OpenVINO model boundary.
///
/// Operator-specific and target-specific validation still applies. INT8 is currently limited to
/// exact identity and zero-point-aware MATMUL; other integer operators are rejected instead of
/// silently dequantized.
pub const fn supports_tosa_dtype(dtype: DType) -> bool {
    OPENVINO_TOSA_CAPABILITY.supports_dtype(dtype, ValueRoles::INPUT)
        || OPENVINO_TOSA_CAPABILITY.supports_dtype(dtype, ValueRoles::OUTPUT)
        || OPENVINO_TOSA_INTEGER_CAPABILITY.supports_dtype(dtype, ValueRoles::INPUT)
        || OPENVINO_TOSA_INTEGER_CAPABILITY.supports_dtype(dtype, ValueRoles::OUTPUT)
        || OPENVINO_TOSA_FP8_CAPABILITY.supports_dtype(dtype, ValueRoles::INPUT)
        || OPENVINO_TOSA_FP8_CAPABILITY.supports_dtype(dtype, ValueRoles::OUTPUT)
}

/// A produced tensor inside the document: one output port of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortRef {
    layer: u32,
    port: u32,
}

/// Incremental IR v11 document builder.
struct IrBuilder {
    packed_fp8: bool,
    /// FP8 as Intel's NPU compiler keeps it: see [`lower_document_native_fp8`].
    native_fp8: bool,
    expand_weight_constants: bool,
    avoid_gpu_residual_sum: bool,
    layers: String,
    edges: String,
    weights: Vec<u8>,
    next_layer: u32,
    /// The producing port of each analyzed value, indexed by dense `ValueId`.
    sources: Vec<Option<PortRef>>,
}

impl IrBuilder {
    fn new(values: usize) -> Result<Self, LoweringError> {
        let mut sources = Vec::new();
        sources
            .try_reserve_exact(values)
            .map_err(|_| LoweringError::ResourceLimit)?;
        sources.resize(values, None);
        Ok(Self {
            packed_fp8: false,
            native_fp8: false,
            expand_weight_constants: false,
            avoid_gpu_residual_sum: false,
            layers: String::new(),
            edges: String::new(),
            weights: Vec::new(),
            next_layer: 0,
            sources,
        })
    }

    fn element(&self, dtype: DType) -> Result<OvElement, LoweringError> {
        if self.packed_fp8 && matches!(dtype, DType::FP8E4M3 | DType::FP8E5M2) {
            Ok(OvElement::I8)
        } else {
            OvElement::for_dtype(dtype)
        }
    }

    fn source(&self, value: ValueId) -> Result<PortRef, LoweringError> {
        self.sources[value.get() as usize].ok_or(LoweringError::UnsupportedGraph)
    }

    fn set_source(&mut self, value: ValueId, port: PortRef) {
        self.sources[value.get() as usize] = Some(port);
    }

    /// Emit one layer; input ports take `0..inputs.len()` and output ports follow.
    ///
    /// `data` is a preformatted attribute list (`key="value" ...`) built exclusively from fixed
    /// tables and integer formatting.
    fn emit_layer(
        &mut self,
        kind: &str,
        version: &str,
        name: &str,
        data: &str,
        inputs: &[(PortRef, &[i64])],
        outputs: &[(OvElement, &[i64])],
    ) -> Vec<PortRef> {
        let layer = self.next_layer;
        self.next_layer += 1;
        let _ = write!(
            self.layers,
            "<layer id=\"{layer}\" name=\"{name}\" type=\"{kind}\" version=\"{version}\">"
        );
        if !data.is_empty() {
            let _ = write!(self.layers, "<data {data}/>");
        }
        if !inputs.is_empty() {
            self.layers.push_str("<input>");
            for (port, (source, dims)) in inputs.iter().enumerate() {
                let port = port as u32;
                let _ = write!(self.layers, "<port id=\"{port}\">");
                Self::write_dims(&mut self.layers, dims);
                self.layers.push_str("</port>");
                let _ = write!(
                    self.edges,
                    "<edge from-layer=\"{}\" from-port=\"{}\" to-layer=\"{layer}\" to-port=\"{port}\"/>",
                    source.layer, source.port
                );
            }
            self.layers.push_str("</input>");
        }
        let mut ports = Vec::with_capacity(outputs.len());
        if !outputs.is_empty() {
            self.layers.push_str("<output>");
            for (index, (element, dims)) in outputs.iter().enumerate() {
                let port = (inputs.len() + index) as u32;
                let _ = write!(
                    self.layers,
                    "<port id=\"{port}\" precision=\"{}\">",
                    element.precision()
                );
                Self::write_dims(&mut self.layers, dims);
                self.layers.push_str("</port>");
                ports.push(PortRef { layer, port });
            }
            self.layers.push_str("</output>");
        }
        self.layers.push_str("</layer>");
        ports
    }

    fn write_dims(target: &mut String, dims: &[i64]) {
        for dim in dims {
            let _ = write!(target, "<dim>{dim}</dim>");
        }
    }

    /// Append raw constant bytes to the weights blob and emit its `Const` layer.
    fn emit_const(
        &mut self,
        name: &str,
        element: OvElement,
        dims: &[i64],
        bytes: &[u8],
    ) -> Result<PortRef, LoweringError> {
        let expected = element_byte_len(element, dims)?;
        if expected != bytes.len() as u64 {
            return Err(LoweringError::InvalidConstant);
        }
        let padding = self.weights.len().next_multiple_of(WEIGHTS_ALIGNMENT) - self.weights.len();
        self.weights
            .try_reserve_exact(padding + bytes.len())
            .map_err(|_| LoweringError::ResourceLimit)?;
        self.weights.resize(self.weights.len() + padding, 0);
        let offset = self.weights.len();
        self.weights.extend_from_slice(bytes);
        let mut shape = String::new();
        for (index, dim) in dims.iter().enumerate() {
            if index > 0 {
                shape.push(',');
            }
            let _ = write!(shape, "{dim}");
        }
        let data = format!(
            "element_type=\"{}\" shape=\"{shape}\" offset=\"{offset}\" size=\"{}\"",
            element.element_type(),
            bytes.len()
        );
        let ports = self.emit_layer("Const", "opset1", name, &data, &[], &[(element, dims)]);
        Ok(ports[0])
    }

    /// Emit an `i64` vector (or rank-0 scalar) constant used as an operator parameter input.
    fn emit_i64_const(
        &mut self,
        name: &str,
        values: &[i64],
        rank0: bool,
    ) -> Result<PortRef, LoweringError> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len() * 8)
            .map_err(|_| LoweringError::ResourceLimit)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let dims = [values.len() as i64];
        let dims: &[i64] = if rank0 { &[] } else { &dims };
        self.emit_const(name, OvElement::I64, dims, &bytes)
    }

    fn finish(self) -> LoweredModel {
        let mut document = String::with_capacity(
            self.layers.len()
                + self.edges.len()
                + "<net name=\"tosa\" version=\"11\"><layers></layers><edges></edges></net>".len()
                + 24,
        );
        document.push_str("<?xml version=\"1.0\"?>");
        document.push_str("<net name=\"tosa\" version=\"11\">");
        document.push_str("<layers>");
        document.push_str(&self.layers);
        document.push_str("</layers>");
        document.push_str("<edges>");
        document.push_str(&self.edges);
        document.push_str("</edges>");
        document.push_str("</net>");
        LoweredModel {
            requires_fp32: false,
            xml: document.into_bytes(),
            weights: self.weights,
            features: Vec::new(),
        }
    }
}

fn element_byte_len(element: OvElement, dims: &[i64]) -> Result<u64, LoweringError> {
    let mut total = 1u64;
    for dim in dims {
        let dim = u64::try_from(*dim).map_err(|_| LoweringError::UnsupportedGraph)?;
        total = total
            .checked_mul(dim)
            .ok_or(LoweringError::UnsupportedGraph)?;
    }
    if element == OvElement::I4 {
        Ok(total.div_ceil(2))
    } else {
        total
            .checked_mul(u64::from(element.scalar_bytes()))
            .ok_or(LoweringError::UnsupportedGraph)
    }
}

/// A TOSA artifact as the OpenVINO IR this backend compiles: what an offline compiler for a
/// device that is not in this machine takes. Its inputs and outputs keep the artifact's order.
#[derive(Clone, Debug)]
pub struct Document {
    pub xml: Vec<u8>,
    pub weights: Vec<u8>,
}

/// Lower `bytes`, an artifact for `target`, without opening a device or a runtime.
pub fn lower_document(bytes: &[u8], target: Target) -> Result<Document, LoweringError> {
    document(bytes, target, false)
}

/// [`lower_document`] for a compiler with FP8 multipliers, Intel's for NPU 5. FP8 stays FP8 where
/// the general lowering carries it as bytes, and a floating value rounded to FP8 and widened back
/// becomes one `FakeConvert`: the compiler drops two `Convert`s as a no-op and multiplies in FP16.
/// The round trip is the same for every value FP8 can hold. Past its largest, a `CAST` gives what
/// TOSA says and a `FakeConvert` that largest value, so a graph scales its values into range.
pub fn lower_document_native_fp8(bytes: &[u8]) -> Result<Document, LoweringError> {
    document(bytes, OPENVINO_TOSA_FP8_TARGET, true)
}

fn document(bytes: &[u8], target: Target, native_fp8: bool) -> Result<Document, LoweringError> {
    let lowered = lower_tosa_with(bytes, target, false, false, native_fp8)?;
    Ok(Document {
        xml: lowered.xml,
        weights: lowered.weights,
    })
}

#[cfg(test)]
pub(crate) fn lower_tosa(bytes: &[u8], target: Target) -> Result<LoweredModel, LoweringError> {
    lower_tosa_with_weights(bytes, target, false, false)
}

pub(crate) fn lower_tosa_with_weights(
    bytes: &[u8],
    target: Target,
    expand_weight_constants: bool,
    avoid_gpu_residual_sum: bool,
) -> Result<LoweredModel, LoweringError> {
    lower_tosa_with(
        bytes,
        target,
        expand_weight_constants,
        avoid_gpu_residual_sum,
        false,
    )
}

fn lower_tosa_with(
    bytes: &[u8],
    target: Target,
    expand_weight_constants: bool,
    avoid_gpu_residual_sum: bool,
    native_fp8: bool,
) -> Result<LoweredModel, LoweringError> {
    let capability = capability_for(target).ok_or(LoweringError::UnsupportedGraph)?;
    let model = parse(bytes).map_err(LoweringError::Parse)?;
    let analysis = model.analyze_for(target).map_err(LoweringError::Analysis)?;
    validate_target_types(&analysis, target)?;
    if analysis.regions().len() != 1
        || analysis.blocks().len() != 1
        || analysis.conditions().iter().any(|c| {
            !((target == OPENVINO_TOSA_QUANTIZED_TARGET && analysis.proves_byte_lookup_bounds(c))
                || (matches!(
                    target,
                    OPENVINO_TOSA_TARGET | OPENVINO_TOSA_QUANTIZED_TARGET
                ) && analysis.proves_integer_index_bounds(c)))
        })
    {
        return Err(LoweringError::UnsupportedGraph);
    }
    let block = analysis.blocks()[0].id();
    let inputs = analysis.block_inputs(block);
    let outputs = analysis.block_outputs(block);
    if inputs.is_empty()
        || outputs.is_empty()
        || inputs.iter().any(|input| outputs.contains(input))
        || inputs.len().checked_add(outputs.len()).is_none()
    {
        return Err(LoweringError::UnsupportedGraph);
    }

    let mut builder = IrBuilder::new(analysis.values().len())?;
    builder.expand_weight_constants = expand_weight_constants;
    builder.avoid_gpu_residual_sum = avoid_gpu_residual_sum;
    // Native Convert rounds through FP16 on some plugins, and GPU Slice rejects FP8.
    // Native GPU FP8 movement also canonicalizes some E5M2 NaN payloads. Pure
    // storage graphs use byte carriers so cache movement preserves every bit.
    let storage_only = analysis.execution_order(block).iter().all(|id| {
        matches!(
            analysis.operator(*id).op(),
            Op::CONST
                | Op::CONST_SHAPE
                | Op::IDENTITY
                | Op::RESHAPE
                | Op::TRANSPOSE
                | Op::CONCAT
                | Op::SLICE
        )
    });
    // A native FP8 Constant -> Convert -> MatMul RHS was misordered by the
    // tested GPU plugin ([1,2;3,4] behaved as its transpose). Byte carriers
    // and explicit decoding keep that constant off the native FP8 weight path.
    let packed_arithmetic = analysis.execution_order(block).iter().any(|id| {
        let op = analysis.operator(*id).op();
        op == Op::SLICE
            || (op == Op::CAST
                && analysis.operator_inputs(*id).iter().chain(analysis.operator_outputs(*id))
                    .any(|v| matches!(analysis.value(*v).kind(), AnalyzedValueKind::Tensor(t) if t.dtype() == DType::FP32)))
            || (avoid_gpu_residual_sum && op == Op::MATMUL
                && analysis.value(analysis.operator_inputs(*id)[1]).producer()
                    .is_some_and(|producer| analysis.operator(producer).op() == Op::CONST))
    });
    builder.native_fp8 = native_fp8;
    builder.packed_fp8 =
        target == OPENVINO_TOSA_FP8_TARGET && !native_fp8 && (storage_only || packed_arithmetic);
    let packed_fp8 = builder.packed_fp8;
    if packed_fp8
        && analysis.execution_order(block).iter().any(|id| {
            !matches!(
                analysis.operator(*id).op(),
                Op::CONST
                    | Op::CONST_SHAPE
                    | Op::CAST
                    | Op::IDENTITY
                    | Op::MATMUL
                    | Op::ADD
                    | Op::MUL
                    | Op::SLICE
                    | Op::CONCAT
                    | Op::RESHAPE
                    | Op::TRANSPOSE
            )
        })
    {
        return Err(LoweringError::UnsupportedGraph);
    }
    let mut features = Vec::new();
    features
        .try_reserve_exact(inputs.len() + outputs.len())
        .map_err(|_| LoweringError::ResourceLimit)?;

    for (index, value) in inputs.iter().copied().enumerate() {
        let tensor = tensor(&analysis, value)?;
        let element = if packed_fp8 {
            builder.element(tensor.dtype())?
        } else {
            boundary_element(tensor.dtype())?
        };
        let dims = feature_dims(tensor)?;
        let byte_len = element_byte_len(element, &dims)?;
        let name = format!("input_{index}");
        let mut shape = String::new();
        for (position, dim) in dims.iter().enumerate() {
            if position > 0 {
                shape.push(',');
            }
            let _ = write!(shape, "{dim}");
        }
        let data = format!(
            "shape=\"{shape}\" element_type=\"{}\"",
            element.element_type()
        );
        let ports = builder.emit_layer(
            "Parameter",
            "opset1",
            &name,
            &data,
            &[],
            &[(element, dims.as_slice())],
        );
        builder.set_source(value, ports[0]);
        features.push(LoweredFeature {
            slot: u32::try_from(index).map_err(|_| LoweringError::ResourceLimit)?,
            role: LoweredFeatureRole::Input,
            io_index: u32::try_from(index).map_err(|_| LoweringError::ResourceLimit)?,
            element,
            dims,
            byte_len,
        });
    }

    for operator in analysis.execution_order(block) {
        encode_operator(&mut builder, &analysis, *operator, capability)?;
    }

    for (index, value) in outputs.iter().copied().enumerate() {
        let tensor = tensor(&analysis, value)?;
        let element = if packed_fp8 {
            builder.element(tensor.dtype())?
        } else {
            boundary_element(tensor.dtype())?
        };
        let dims = feature_dims(tensor)?;
        let byte_len = element_byte_len(element, &dims)?;
        let source = builder.source(value)?;
        let name = format!("output_{index}");
        builder.emit_layer(
            "Result",
            "opset1",
            &name,
            "",
            &[(source, dims.as_slice())],
            &[],
        );
        features.push(LoweredFeature {
            slot: u32::try_from(inputs.len() + index).map_err(|_| LoweringError::ResourceLimit)?,
            role: LoweredFeatureRole::Output,
            io_index: u32::try_from(index).map_err(|_| LoweringError::ResourceLimit)?,
            element,
            dims,
            byte_len,
        });
    }

    let mut lowered = builder.finish();
    lowered.features = features;
    lowered.requires_fp32 = target == OPENVINO_TOSA_INTEGER_TARGET
        || (packed_fp8
            && analysis
                .execution_order(block)
                .iter()
                .any(|id| matches!(analysis.operator(*id).op(), Op::CAST | Op::MATMUL)))
        || analysis
            .values()
            .iter()
            .any(|v| matches!(v.kind(),AnalyzedValueKind::Tensor(t) if t.dtype()==DType::FP32));
    Ok(lowered)
}

/// Keep the artifact's declared TOSA profile load-bearing after individual operators gain support
/// for more than one dtype. TOSA profile analysis validates operator legality, but a simple op such
/// as IDENTITY can be legal for several profiles; the provider target still selects exactly one
/// lowering tier and must not be used to smuggle a differently typed graph into it.
fn validate_target_types(analysis: &TosaAnalysis<'_>, target: Target) -> Result<(), LoweringError> {
    for value in analysis.values() {
        let AnalyzedValueKind::Tensor(tensor) = value.kind() else {
            continue;
        };
        let dtype = tensor.dtype();
        let mismatched = if target == OPENVINO_TOSA_QUANTIZED_TARGET {
            !matches!(
                dtype,
                DType::BOOL | DType::INT8 | DType::INT32 | DType::FP16 | DType::FP32
            )
        } else if target == OPENVINO_TOSA_TARGET {
            dtype == DType::INT8
                && !(analysis.serialized_constant(value.id()).is_some()
                    && constant_is_parameter_only(analysis, value.id()))
        } else if target == OPENVINO_TOSA_FP8_TARGET {
            // The FP8 tier's own dtypes and no others. FP16 is legal here because TOSA's FP8
            // MATMUL produces an FP16 result, INT32 supports ARGMAX, and FP32 supports
            // direct activation conversion. INT8 is admitted only for serialized layer parameters.
            !matches!(
                dtype,
                DType::FP8E4M3 | DType::FP8E5M2 | DType::FP16 | DType::FP32 | DType::INT32
            ) && !(dtype == DType::INT8
                && analysis.serialized_constant(value.id()).is_some()
                && constant_is_parameter_only(analysis, value.id()))
        } else {
            matches!(dtype, DType::FP16 | DType::FP32)
        };
        if mismatched {
            return Err(LoweringError::UnsupportedType(dtype));
        }
    }
    Ok(())
}

fn tensor<'a>(
    analysis: &'a TosaAnalysis<'a>,
    value: ValueId,
) -> Result<virtio_accel_tosa::Tensor<'a>, LoweringError> {
    match analysis.value(value).kind() {
        AnalyzedValueKind::Tensor(tensor) => Ok(tensor),
        AnalyzedValueKind::Shape(_) => Err(LoweringError::UnsupportedGraph),
    }
}

/// Static, positive dimensions of a tensor; empty (rank-0) is allowed only inside the graph.
fn static_dims(tensor: virtio_accel_tosa::Tensor<'_>) -> Result<Vec<i64>, LoweringError> {
    tensor.rank().ok_or(LoweringError::UnsupportedGraph)?;
    let dims = tensor.dimensions().map(i64::from).collect::<Vec<_>>();
    if dims.iter().any(|dimension| *dimension <= 0) {
        return Err(LoweringError::UnsupportedGraph);
    }
    Ok(dims)
}

/// Model-boundary tensors additionally reject rank-0.
fn feature_dims(tensor: virtio_accel_tosa::Tensor<'_>) -> Result<Vec<i64>, LoweringError> {
    let dims = static_dims(tensor)?;
    if dims.is_empty() {
        return Err(LoweringError::UnsupportedGraph);
    }
    Ok(dims)
}

fn value_port_dims(
    builder: &IrBuilder,
    analysis: &TosaAnalysis<'_>,
    value: ValueId,
) -> Result<(PortRef, Vec<i64>), LoweringError> {
    Ok((
        builder.source(value)?,
        static_dims(tensor(analysis, value)?)?,
    ))
}

fn encode_operator(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    operator_id: virtio_accel_tosa::OperatorId,
    capability: &CapabilityDescriptor,
) -> Result<(), LoweringError> {
    let operator = analysis.operator(operator_id);
    let op = operator.op();
    if !capability.supports_operator(op) {
        return Err(LoweringError::UnsupportedOperator(op));
    }
    let all_inputs = analysis.operator_inputs(operator_id);
    let outputs = analysis.operator_outputs(operator_id);
    if op == Op::MATMUL && tensor(analysis, all_inputs[0])?.dtype() == DType::INT8 {
        return encode_int8_matmul(builder, analysis, operator_id, all_inputs, outputs);
    }
    let inputs = match op {
        Op::MATMUL => {
            for zero_point in &all_inputs[2..4] {
                let bytes = analysis
                    .serialized_constant(*zero_point)
                    .ok_or(LoweringError::UnsupportedGraph)?;
                if !serialized_float_is_zero(tensor(analysis, *zero_point)?.dtype(), bytes) {
                    return Err(LoweringError::UnsupportedGraph);
                }
            }
            &all_inputs[..2]
        }
        Op::MUL => {
            let shift = analysis
                .serialized_constant(all_inputs[2])
                .ok_or(LoweringError::UnsupportedGraph)?;
            if shift.iter().any(|byte| *byte != 0) {
                return Err(LoweringError::UnsupportedGraph);
            }
            &all_inputs[..2]
        }
        Op::NEGATE => {
            for zero_point in &all_inputs[1..3] {
                let bytes = analysis
                    .serialized_constant(*zero_point)
                    .ok_or(LoweringError::UnsupportedGraph)?;
                if bytes.iter().any(|byte| *byte != 0) {
                    return Err(LoweringError::UnsupportedGraph);
                }
            }
            &all_inputs[..1]
        }
        Op::SLICE => {
            analysis
                .serialized_constant(all_inputs[1])
                .ok_or(LoweringError::UnsupportedGraph)?;
            analysis
                .serialized_constant(all_inputs[2])
                .ok_or(LoweringError::UnsupportedGraph)?;
            &all_inputs[..1]
        }
        Op::RESHAPE => {
            analysis
                .serialized_constant(all_inputs[1])
                .ok_or(LoweringError::UnsupportedGraph)?;
            &all_inputs[..1]
        }
        _ => all_inputs,
    };

    // Compile-time constants consumed only by a layer parameter are deliberately absent from the
    // OpenVINO graph. They have already been validated by TOSA analysis.
    if op == Op::CONST_SHAPE {
        return Ok(());
    }
    if op == Op::CONST {
        let output = outputs[0];
        if constant_is_parameter_only(analysis, output) {
            return Ok(());
        }
        return encode_tosa_constant(builder, analysis, operator_id, output);
    }

    if capability.target == OPENVINO_TOSA_QUANTIZED_TARGET {
        validate_quantized_types(analysis, op, inputs, outputs)?;
    } else {
        validate_operator_types(analysis, op, inputs, outputs)?;
    }
    match operator.source().attributes() {
        OpAttributes::Maximum { nan_mode } | OpAttributes::Minimum { nan_mode } => {
            require_propagating_nan(nan_mode)?;
        }
        _ => {}
    }

    let stem = format!("tosa_{}_{}", operator_id.get(), op.name().unwrap_or("op"));
    if op == Op::MUL
        && (normalization::emit(builder, analysis, inputs, outputs[0], &stem)?
            || softmax::emit(builder, analysis, inputs, outputs[0], &stem)?
            || gelu::emit(builder, analysis, inputs, outputs[0], &stem)?)
    {
        return Ok(());
    }
    if builder.expand_weight_constants
        && op == Op::MUL
        && constant_weights::fold(builder, analysis, inputs, outputs[0], &stem)?
    {
        return Ok(());
    }
    if op == Op::MATMUL
        && matches!(
            tensor(analysis, inputs[0])?.dtype(),
            DType::FP16 | DType::FP32
        )
        && (encode_transposed_matmul(builder, analysis, inputs, outputs, &stem)?
            || encode_batched_matmul(builder, analysis, inputs, outputs, &stem)?)
    {
        return Ok(());
    }
    if op == Op::MAX_POOL2D {
        return encode_max_pool2d(builder, analysis, operator_id, inputs, outputs, &stem);
    }
    if op == Op::ARGMAX {
        return encode_argmax(builder, analysis, operator_id, inputs, outputs, &stem);
    }
    if matches!(op, Op::RECIPROCAL | Op::RSQRT) {
        return encode_negative_power(builder, analysis, op, inputs, outputs, &stem);
    }

    let output_tensor = tensor(analysis, outputs[0])?;
    if builder.packed_fp8 && op == Op::CAST {
        let dtype = tensor(analysis, inputs[0])?.dtype();
        let shape = static_dims(output_tensor)?;
        let source = builder.source(inputs[0])?;
        let port = packed_fp8::cast(builder, source, dtype, output_tensor.dtype(), &shape)?;
        builder.set_source(outputs[0], port);
        return Ok(());
    }
    let output_element = builder.element(output_tensor.dtype())?;
    let output_dims = static_dims(output_tensor)?;

    if builder.native_fp8
        && op == Op::CAST
        && encode_fp8_round_trip(builder, analysis, inputs[0], outputs[0], &stem)?
    {
        return Ok(());
    }

    // Panther Lake / OpenVINO 2026.4 GPU fuses an external residual Add into
    // a fully-connected sum post-op that reads the old destination instead of
    // the residual input. Reused requests then accumulate stale output. Keep
    // the workaround in vendor lowering, without changing the TOSA contract:
    // x + y == x - (-y), including signed zeros and infinities (NaN payloads
    // are not promised). Negation is exact and needs no host staging.
    if builder.avoid_gpu_residual_sum && op == Op::ADD && output_element == OvElement::F32 {
        for (product, residual) in [(inputs[0], inputs[1]), (inputs[1], inputs[0])] {
            let is_matmul = analysis
                .value(product)
                .producer()
                .is_some_and(|id| analysis.operator(id).op() == Op::MATMUL);
            if is_matmul && analysis.value(residual).producer().is_none() {
                let (product, product_dims) = value_port_dims(builder, analysis, product)?;
                let (residual, residual_dims) = value_port_dims(builder, analysis, residual)?;
                let negative = builder.emit_layer(
                    "Negative",
                    "opset1",
                    &format!("{stem}_negative_residual"),
                    "",
                    &[(residual, &residual_dims)],
                    &[(output_element, &residual_dims)],
                )[0];
                let result = builder.emit_layer(
                    "Subtract",
                    "opset1",
                    &stem,
                    "auto_broadcast=\"numpy\"",
                    &[(product, &product_dims), (negative, &residual_dims)],
                    &[(output_element, &output_dims)],
                )[0];
                builder.set_source(outputs[0], result);
                return Ok(());
            }
        }
    }

    if op == Op::GREATER_EQUAL {
        // OpenVINO 2026.4.1 on Lunar Lake NPU compiles GreaterEqual with a BOOL
        // result but returns FP16 storage. A caller-bound byte tensor then fails
        // at inference. Both ordered comparisons below return actual BOOL bytes.
        // Unlike !(x < y), (x > y) || (x == y) stays false for unordered NaNs;
        // equality also preserves the required +0 == -0 behavior.
        let (left, left_dims) = value_port_dims(builder, analysis, inputs[0])?;
        let (right, right_dims) = value_port_dims(builder, analysis, inputs[1])?;
        let operands = [(left, left_dims.as_slice()), (right, right_dims.as_slice())];
        let greater = builder.emit_layer(
            "Greater",
            "opset1",
            &format!("{stem}_greater"),
            "auto_broadcast=\"numpy\"",
            &operands,
            &[(OvElement::Bool, &output_dims)],
        )[0];
        let equal = builder.emit_layer(
            "Equal",
            "opset1",
            &format!("{stem}_equal"),
            "auto_broadcast=\"numpy\"",
            &operands,
            &[(OvElement::Bool, &output_dims)],
        )[0];
        let result = builder.emit_layer(
            "LogicalOr",
            "opset1",
            &stem,
            "auto_broadcast=\"numpy\"",
            &[(greater, &output_dims), (equal, &output_dims)],
            &[(OvElement::Bool, &output_dims)],
        )[0];
        // Some CPU ISA paths implement unordered comparisons as true. Guard NaNs
        // explicitly instead of relying on an optimizer's comparison predicate.
        let left_nan = builder.emit_layer(
            "IsNaN",
            "opset10",
            &format!("{stem}_left_nan"),
            "",
            &[(left, &left_dims)],
            &[(OvElement::Bool, &left_dims)],
        )[0];
        let right_nan = builder.emit_layer(
            "IsNaN",
            "opset10",
            &format!("{stem}_right_nan"),
            "",
            &[(right, &right_dims)],
            &[(OvElement::Bool, &right_dims)],
        )[0];
        let unordered = builder.emit_layer(
            "LogicalOr",
            "opset1",
            &format!("{stem}_unordered"),
            "auto_broadcast=\"numpy\"",
            &[(left_nan, &left_dims), (right_nan, &right_dims)],
            &[(OvElement::Bool, &output_dims)],
        )[0];
        let ordered = builder.emit_layer(
            "LogicalNot",
            "opset1",
            &format!("{stem}_ordered"),
            "",
            &[(unordered, &output_dims)],
            &[(OvElement::Bool, &output_dims)],
        )[0];
        let result = builder.emit_layer(
            "LogicalAnd",
            "opset1",
            &format!("{stem}_result"),
            "auto_broadcast=\"numpy\"",
            &[(result, &output_dims), (ordered, &output_dims)],
            &[(OvElement::Bool, &output_dims)],
        )[0];
        builder.set_source(outputs[0], result);
        return Ok(());
    }

    // (layer type, extra `<data .../>` attributes)
    const NUMPY: &str = "auto_broadcast=\"numpy\"";
    let (kind, data) = match op {
        // A same-type Convert materializes the copy. Identity must not become a bare
        // parameter-to-result edge: the runtime accepts that document but completes without
        // writing a caller-bound output tensor (observed with the 2026.3 CPU plugin), which the
        // output-pointer honesty check cannot detect.
        Op::IDENTITY => (
            "Convert",
            format!("destination_type=\"{}\"", output_element.element_type()),
        ),
        Op::CAST => (
            "Convert",
            format!("destination_type=\"{}\"", output_element.element_type()),
        ),
        Op::ADD => ("Add", NUMPY.to_owned()),
        Op::SUB => ("Subtract", NUMPY.to_owned()),
        Op::MUL => ("Multiply", NUMPY.to_owned()),
        Op::POW => ("Power", NUMPY.to_owned()),
        Op::MAXIMUM => ("Maximum", NUMPY.to_owned()),
        Op::MINIMUM => ("Minimum", NUMPY.to_owned()),
        Op::EQUAL => ("Equal", NUMPY.to_owned()),
        Op::GREATER => ("Greater", NUMPY.to_owned()),
        Op::LOGICAL_AND => ("LogicalAnd", NUMPY.to_owned()),
        Op::LOGICAL_OR => ("LogicalOr", NUMPY.to_owned()),
        Op::LOGICAL_XOR => ("LogicalXor", NUMPY.to_owned()),
        Op::SELECT => ("Select", NUMPY.to_owned()),
        Op::LOGICAL_NOT => ("LogicalNot", String::new()),
        Op::ABS => ("Abs", String::new()),
        Op::CEIL => ("Ceiling", String::new()),
        Op::COS => ("Cos", String::new()),
        Op::ERF => ("Erf", String::new()),
        Op::EXP => ("Exp", String::new()),
        Op::FLOOR => ("Floor", String::new()),
        Op::LOG => ("Log", String::new()),
        Op::NEGATE => ("Negative", String::new()),
        Op::SIN => ("Sin", String::new()),
        Op::SIGMOID => ("Sigmoid", String::new()),
        Op::TANH => ("Tanh", String::new()),
        Op::MATMUL => (
            "MatMul",
            "transpose_a=\"false\" transpose_b=\"false\"".to_owned(),
        ),
        Op::CLAMP => {
            let OpAttributes::Clamp {
                min_val,
                max_val,
                nan_mode,
            } = operator.source().attributes()
            else {
                return Err(LoweringError::UnsupportedGraph);
            };
            require_propagating_nan(nan_mode)?;
            let dtype = tensor(analysis, inputs[0])?.dtype();
            let min = attr_float(decode_float(dtype, min_val)?)?;
            let max = attr_float(decode_float(dtype, max_val)?)?;
            ("Clamp", format!("min=\"{min}\" max=\"{max}\""))
        }
        Op::CONCAT => {
            let OpAttributes::Concat { axis } = operator.source().attributes() else {
                return Err(LoweringError::UnsupportedGraph);
            };
            ("Concat", format!("axis=\"{axis}\""))
        }
        Op::REDUCE_MAX | Op::REDUCE_MIN | Op::REDUCE_PRODUCT | Op::REDUCE_SUM => {
            let axis = match operator.source().attributes() {
                OpAttributes::ReduceMax { axis, nan_mode }
                | OpAttributes::ReduceMin { axis, nan_mode } => {
                    require_propagating_nan(nan_mode)?;
                    axis
                }
                OpAttributes::ReduceProduct { axis } | OpAttributes::ReduceSum { axis } => axis,
                _ => return Err(LoweringError::UnsupportedGraph),
            };
            let axes =
                builder.emit_i64_const(&format!("{stem}_axes"), &[i64::from(axis)], false)?;
            let (source, dims) = value_port_dims(builder, analysis, inputs[0])?;
            let kind = match op {
                Op::REDUCE_MAX => "ReduceMax",
                Op::REDUCE_MIN => "ReduceMin",
                Op::REDUCE_SUM => "ReduceSum",
                _ => "ReduceProd",
            };
            let ports = builder.emit_layer(
                kind,
                "opset1",
                &stem,
                "keep_dims=\"true\"",
                &[(source, dims.as_slice()), (axes, &[1])],
                &[(output_element, output_dims.as_slice())],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        Op::RESHAPE => {
            let shape = builder.emit_i64_const(&format!("{stem}_shape"), &output_dims, false)?;
            let (source, dims) = value_port_dims(builder, analysis, inputs[0])?;
            let ports = builder.emit_layer(
                "Reshape",
                "opset1",
                &stem,
                "special_zero=\"false\"",
                &[
                    (source, dims.as_slice()),
                    (shape, &[output_dims.len() as i64]),
                ],
                &[(output_element, output_dims.as_slice())],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        Op::REVERSE => {
            let OpAttributes::Reverse { axis } = operator.source().attributes() else {
                return Err(LoweringError::UnsupportedGraph);
            };
            let axes =
                builder.emit_i64_const(&format!("{stem}_axes"), &[i64::from(axis)], false)?;
            let (source, dims) = value_port_dims(builder, analysis, inputs[0])?;
            let ports = builder.emit_layer(
                "Reverse",
                "opset1",
                &stem,
                "mode=\"index\"",
                &[(source, dims.as_slice()), (axes, &[1])],
                &[(output_element, output_dims.as_slice())],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        Op::SLICE => {
            let starts = analysis
                .serialized_constant(all_inputs[1])
                .ok_or(LoweringError::UnsupportedGraph)?
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>();
            let ends = starts
                .iter()
                .zip(&output_dims)
                .map(|(s, d)| s.checked_add(*d).ok_or(LoweringError::UnsupportedGraph))
                .collect::<Result<Vec<_>, _>>()?;
            let rank = starts.len() as i64;
            let begin = builder.emit_i64_const(&format!("{stem}_begin"), &starts, false)?;
            let end = builder.emit_i64_const(&format!("{stem}_end"), &ends, false)?;
            let step =
                builder.emit_i64_const(&format!("{stem}_step"), &vec![1; starts.len()], false)?;
            let (source, dims) = value_port_dims(builder, analysis, inputs[0])?;
            let ports = builder.emit_layer(
                "Slice",
                "opset8",
                &stem,
                "",
                &[
                    (source, &dims),
                    (begin, &[rank]),
                    (end, &[rank]),
                    (step, &[rank]),
                ],
                &[(output_element, &output_dims)],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        Op::GATHER => {
            let (data, data_dims) = value_port_dims(builder, analysis, inputs[0])?;
            let (indices, index_dims) = value_port_dims(builder, analysis, inputs[1])?;
            // A one-batch TOSA lookup is an ordinary Gather with the leading
            // index dimension removed. Avoid the CPU plugin's batched Gather
            // kernel, which corrupts short index tails and can read out of bounds.
            let (indices, index_dims, batch_dims) = if data_dims[0] == 1 {
                let dims = vec![index_dims[1]];
                let pattern =
                    builder.emit_i64_const(&format!("{stem}_index_shape"), &dims, false)?;
                let reshaped = builder.emit_layer(
                    "Reshape",
                    "opset1",
                    &format!("{stem}_flat_indices"),
                    "special_zero=\"false\"",
                    &[(indices, &index_dims), (pattern, &[1])],
                    &[(OvElement::I32, &dims)],
                )[0];
                (reshaped, dims, "batch_dims=\"0\"")
            } else {
                (indices, index_dims, "batch_dims=\"1\"")
            };
            let axis = builder.emit_i64_const(&format!("{stem}_axis"), &[1], true)?;
            let ports = builder.emit_layer(
                "Gather",
                "opset8",
                &stem,
                batch_dims,
                &[(data, &data_dims), (indices, &index_dims), (axis, &[])],
                &[(output_element, &output_dims)],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        Op::TRANSPOSE => {
            let OpAttributes::Transpose { perms } = operator.source().attributes() else {
                return Err(LoweringError::UnsupportedGraph);
            };
            let perms = perms.iter().map(i64::from).collect::<Vec<_>>();
            let order = builder.emit_i64_const(&format!("{stem}_perms"), &perms, false)?;
            let (source, dims) = value_port_dims(builder, analysis, inputs[0])?;
            let ports = builder.emit_layer(
                "Transpose",
                "opset1",
                &stem,
                "",
                &[(source, dims.as_slice()), (order, &[perms.len() as i64])],
                &[(output_element, output_dims.as_slice())],
            );
            builder.set_source(outputs[0], ports[0]);
            return Ok(());
        }
        _ => return Err(LoweringError::UnsupportedOperator(op)),
    };

    let mut connected = Vec::with_capacity(inputs.len());
    for (index, value) in inputs.iter().enumerate() {
        let (mut source, dims) = value_port_dims(builder, analysis, *value)?;
        if let Some(widened) = fp8_widening(op, tensor(analysis, *value)?.dtype()) {
            if builder.packed_fp8 {
                source = packed_fp8::cast(
                    builder,
                    source,
                    tensor(analysis, *value)?.dtype(),
                    DType::FP16,
                    &dims,
                )?;
                connected.push((source, dims));
                continue;
            }
            source = builder.emit_layer(
                "Convert",
                "opset1",
                &format!("{stem}_widen_{index}"),
                &format!("destination_type=\"{}\"", widened.element_type()),
                &[(source, dims.as_slice())],
                &[(widened, dims.as_slice())],
            )[0];
        }
        connected.push((source, dims));
    }
    let connected = connected
        .iter()
        .map(|(source, dims)| (*source, dims.as_slice()))
        .collect::<Vec<_>>();
    let ports = builder.emit_layer(
        kind,
        "opset1",
        &stem,
        &data,
        &connected,
        &[(output_element, output_dims.as_slice())],
    );
    builder.set_source(outputs[0], ports[0]);
    Ok(())
}

fn encode_max_pool2d(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    operator_id: virtio_accel_tosa::OperatorId,
    inputs: &[ValueId],
    outputs: &[ValueId],
    stem: &str,
) -> Result<(), LoweringError> {
    let OpAttributes::MaxPool2d {
        kernel,
        stride,
        pad,
        nan_mode,
    } = analysis.operator(operator_id).source().attributes()
    else {
        return Err(LoweringError::UnsupportedGraph);
    };
    require_propagating_nan(nan_mode)?;
    let kernel = kernel.iter().collect::<Vec<_>>();
    let stride = stride.iter().collect::<Vec<_>>();
    let pad = pad.iter().collect::<Vec<_>>();
    if kernel.len() != 2
        || stride.len() != 2
        || pad.len() != 4
        || kernel.iter().chain(&stride).any(|value| *value <= 0)
        || pad.iter().any(|value| *value != 0)
    {
        return Err(LoweringError::UnsupportedGraph);
    }

    let input_tensor = tensor(analysis, inputs[0])?;
    let element = OvElement::for_dtype(input_tensor.dtype())?;
    // No plugin has an FP8 pooling primitive -- the NPU compiler's IE dialect admits FP8 on
    // MaxPool only as an optional scale, and the CPU plugin reports an empty primitive list --
    // so the window itself runs in binary16 while the transposes around it stay FP8. That keeps
    // the bytes that move narrow, and the round trip is exact for every finite value: each
    // widened tap is an exact FP8 value, the maximum is therefore one of them, and narrowing an
    // exactly-representable value returns it. A NaN that propagates through the window may come
    // back canonicalized, losing its sign.
    let pool_element = match element {
        OvElement::F8E4M3 | OvElement::F8E5M2 => OvElement::F16,
        other => other,
    };
    let widens = pool_element != element;
    let nhwc_in = static_dims(input_tensor)?;
    let nhwc_out = static_dims(tensor(analysis, outputs[0])?)?;
    if nhwc_in.len() != 4 || nhwc_out.len() != 4 {
        return Err(LoweringError::UnsupportedGraph);
    }
    let permute = |dims: &[i64], perms: [usize; 4]| perms.map(|axis| dims[axis]);
    let nchw_in = permute(&nhwc_in, [0, 3, 1, 2]);
    let nchw_out = permute(&nhwc_out, [0, 3, 1, 2]);

    let to_nchw = builder.emit_i64_const(&format!("{stem}_nchw_perms"), &[0, 3, 1, 2], false)?;
    let source = builder.source(inputs[0])?;
    let nchw_input = builder.emit_layer(
        "Transpose",
        "opset1",
        &format!("{stem}_to_nchw"),
        "",
        &[(source, nhwc_in.as_slice()), (to_nchw, &[4])],
        &[(element, nchw_in.as_slice())],
    )[0];

    let data = format!(
        "strides=\"{},{}\" kernel=\"{},{}\" pads_begin=\"0,0\" pads_end=\"0,0\" \
         rounding_type=\"floor\" auto_pad=\"explicit\"",
        stride[0], stride[1], kernel[0], kernel[1]
    );
    let widened_input = if widens {
        builder.emit_layer(
            "Convert",
            "opset1",
            &format!("{stem}_widen"),
            &format!("destination_type=\"{}\"", pool_element.element_type()),
            &[(nchw_input, nchw_in.as_slice())],
            &[(pool_element, nchw_in.as_slice())],
        )[0]
    } else {
        nchw_input
    };
    let pooled = builder.emit_layer(
        "MaxPool",
        "opset1",
        stem,
        &data,
        &[(widened_input, nchw_in.as_slice())],
        &[(pool_element, nchw_out.as_slice())],
    )[0];
    let pooled = if widens {
        builder.emit_layer(
            "Convert",
            "opset1",
            &format!("{stem}_narrow"),
            &format!("destination_type=\"{}\"", element.element_type()),
            &[(pooled, nchw_out.as_slice())],
            &[(element, nchw_out.as_slice())],
        )[0]
    } else {
        pooled
    };

    let to_nhwc = builder.emit_i64_const(&format!("{stem}_nhwc_perms"), &[0, 2, 3, 1], false)?;
    let restored = builder.emit_layer(
        "Transpose",
        "opset1",
        &format!("{stem}_to_nhwc"),
        "",
        &[(pooled, nchw_out.as_slice()), (to_nhwc, &[4])],
        &[(element, nhwc_out.as_slice())],
    )[0];
    builder.set_source(outputs[0], restored);
    Ok(())
}

/// Lower TOSA INT8 MATMUL without relying on provider-specific implicit quantization.
///
/// TOSA requires `(a - a_zp) * (b - b_zp)` with exact INT32 accumulation. OpenVINO's ordinary
/// MatMul does not carry TOSA zero points, so both operands are widened and adjusted explicitly.
/// This preserves the integer-profile contract on every plugin; a plugin may fuse the pattern when
/// it can prove an equivalent optimized kernel.
fn encode_int8_matmul(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    operator_id: virtio_accel_tosa::OperatorId,
    inputs: &[ValueId],
    outputs: &[ValueId],
) -> Result<(), LoweringError> {
    if inputs.len() != 4 || outputs.len() != 1 {
        return Err(LoweringError::UnsupportedGraph);
    }
    let output = tensor(analysis, outputs[0])?;
    if tensor(analysis, inputs[0])?.dtype() != DType::INT8
        || tensor(analysis, inputs[1])?.dtype() != DType::INT8
        || output.dtype() != DType::INT32
    {
        return Err(LoweringError::UnsupportedGraph);
    }
    let read_zero_point = |value| {
        let bytes = analysis
            .serialized_constant(value)
            .ok_or(LoweringError::UnsupportedGraph)?;
        if bytes.len() != 1 || tensor(analysis, value)?.dtype() != DType::INT8 {
            return Err(LoweringError::UnsupportedGraph);
        }
        Ok(i32::from(bytes[0] as i8))
    };
    let zero_points = [read_zero_point(inputs[2])?, read_zero_point(inputs[3])?];
    // CPU plugins can execute integer MatMul through FP32. Preserve exactness
    // for every possible input and partial sum, including nonzero zero points.
    let magnitude = |zero: i32| i64::from((128 + zero).max(127 - zero));
    let k = static_dims(tensor(analysis, inputs[0])?)?[2];
    if k * magnitude(zero_points[0]) * magnitude(zero_points[1]) > (1 << 24) {
        return Err(LoweringError::UnsupportedGraph);
    }
    let stem = format!("tosa_{}_matmul", operator_id.get());
    let mut adjusted = Vec::with_capacity(2);
    for index in 0..2 {
        let dims = static_dims(tensor(analysis, inputs[index])?)?;
        let source = builder.source(inputs[index])?;
        let widened = builder.emit_layer(
            "Convert",
            "opset1",
            &format!("{stem}_widen_{index}"),
            "destination_type=\"i32\"",
            &[(source, dims.as_slice())],
            &[(OvElement::I32, dims.as_slice())],
        )[0];
        let zero_point = builder.emit_const(
            &format!("{stem}_zero_point_{index}"),
            OvElement::I32,
            &[],
            &zero_points[index].to_le_bytes(),
        )?;
        let shifted = builder.emit_layer(
            "Subtract",
            "opset1",
            &format!("{stem}_shift_{index}"),
            "auto_broadcast=\"numpy\"",
            &[(widened, dims.as_slice()), (zero_point, &[])],
            &[(OvElement::I32, dims.as_slice())],
        )[0];
        adjusted.push((shifted, dims));
    }
    let output_dims = static_dims(output)?;
    let result = builder.emit_layer(
        "MatMul",
        "opset1",
        &stem,
        "transpose_a=\"false\" transpose_b=\"false\"",
        &[
            (adjusted[0].0, adjusted[0].1.as_slice()),
            (adjusted[1].0, adjusted[1].1.as_slice()),
        ],
        &[(OvElement::I32, output_dims.as_slice())],
    )[0];
    builder.set_source(outputs[0], result);
    Ok(())
}

/// TOSA `ARGMAX` lowers to `TopK` (k = 1, stable lowest-index ties) plus a `Squeeze` that drops
/// the kept axis; only the TopK indices output is consumed and the values port dangles, which
/// the runtime accepts (pinned by a native unit test).
fn encode_argmax(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    operator_id: virtio_accel_tosa::OperatorId,
    inputs: &[ValueId],
    outputs: &[ValueId],
    stem: &str,
) -> Result<(), LoweringError> {
    let OpAttributes::ArgMax { axis, nan_mode } =
        analysis.operator(operator_id).source().attributes()
    else {
        return Err(LoweringError::UnsupportedGraph);
    };
    require_propagating_nan(nan_mode)?;
    let input_tensor = tensor(analysis, inputs[0])?;
    let element = OvElement::for_dtype(input_tensor.dtype())?;
    let input_dims = static_dims(input_tensor)?;
    let axis_index = usize::try_from(axis).map_err(|_| LoweringError::UnsupportedGraph)?;
    if axis_index >= input_dims.len() {
        return Err(LoweringError::UnsupportedGraph);
    }
    let mut kept_dims = input_dims.clone();
    kept_dims[axis_index] = 1;

    let k = builder.emit_i64_const(&format!("{stem}_k"), &[1], true)?;
    let source = builder.source(inputs[0])?;
    let data = format!(
        "axis=\"{axis}\" mode=\"max\" sort=\"value\" stable=\"true\" index_element_type=\"i32\""
    );
    let topk = builder.emit_layer(
        "TopK",
        "opset11",
        &format!("{stem}_topk"),
        &data,
        &[(source, input_dims.as_slice()), (k, &[])],
        &[
            (element, kept_dims.as_slice()),
            (OvElement::I32, kept_dims.as_slice()),
        ],
    );
    let indices = topk[1];

    let output_dims = static_dims(tensor(analysis, outputs[0])?)?;
    let axes = builder.emit_i64_const(&format!("{stem}_axes"), &[i64::from(axis)], false)?;
    let squeezed = builder.emit_layer(
        "Squeeze",
        "opset1",
        &format!("{stem}_squeeze"),
        "",
        &[(indices, kept_dims.as_slice()), (axes, &[1])],
        &[(OvElement::I32, output_dims.as_slice())],
    )[0];
    builder.set_source(outputs[0], squeezed);
    Ok(())
}

/// `RECIPROCAL` and `RSQRT` lower through `Power` with a `-1` exponent.
///
/// `RSQRT` deliberately becomes `Sqrt` followed by `Power(x, -1)` rather than `Power(x, -0.5)`:
/// IEEE `pow(-0.0, -0.5)` is `+inf`, while TOSA `rsqrt(-0.0)` is `-inf`. `sqrt(-0.0) = -0.0`
/// and `pow(-0.0, -1) = -inf` preserve the signed-zero edge, and negative inputs still produce
/// NaN through `Sqrt`.
fn encode_negative_power(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    op: Op,
    inputs: &[ValueId],
    outputs: &[ValueId],
    stem: &str,
) -> Result<(), LoweringError> {
    let input_tensor = tensor(analysis, inputs[0])?;
    let element = OvElement::for_dtype(input_tensor.dtype())?;
    let dims = static_dims(input_tensor)?;
    let exponent_bytes: &[u8] = match element {
        OvElement::F32 => &(-1.0f32).to_le_bytes(),
        OvElement::F16 => &0xbc00u16.to_le_bytes(),
        _ => return Err(LoweringError::UnsupportedType(input_tensor.dtype())),
    };
    let exponent = builder.emit_const(&format!("{stem}_exponent"), element, &[], exponent_bytes)?;

    let mut source = builder.source(inputs[0])?;
    if op == Op::RSQRT {
        source = builder.emit_layer(
            "Sqrt",
            "opset1",
            &format!("{stem}_sqrt"),
            "",
            &[(source, dims.as_slice())],
            &[(element, dims.as_slice())],
        )[0];
    }
    let output_dims = static_dims(tensor(analysis, outputs[0])?)?;
    let powered = builder.emit_layer(
        "Power",
        "opset1",
        stem,
        "auto_broadcast=\"numpy\"",
        &[(source, dims.as_slice()), (exponent, &[])],
        &[(element, output_dims.as_slice())],
    )[0];
    builder.set_source(outputs[0], powered);
    Ok(())
}

fn encode_tosa_constant(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    operator_id: virtio_accel_tosa::OperatorId,
    output: ValueId,
) -> Result<(), LoweringError> {
    let tensor = tensor(analysis, output)?;
    let dtype = tensor.dtype();
    if !matches!(
        dtype,
        DType::FP16
            | DType::FP32
            | DType::INT8
            | DType::INT32
            | DType::BOOL
            | DType::FP8E4M3
            | DType::FP8E5M2
    ) {
        return Err(LoweringError::UnsupportedType(dtype));
    }
    let element = builder.element(dtype)?;
    let data = analysis
        .serialized_constant(output)
        .ok_or(LoweringError::InvalidConstant)?;
    let dims = static_dims(tensor)?;
    let name = format!("tosa_{}_const", operator_id.get());
    let port = if element == OvElement::I8 && can_pack_i4(analysis, output, data) {
        // Exact storage rewrite, not quantization: every signed INT8 value fits
        // native i4, and all consumers immediately convert it to floating point.
        // Keep Convert -> Multiply -> Reshape visible to the plugin's compressed
        // weight matcher instead of pre-expanding weights to FP16 constants.
        let packed = data
            .chunks(2)
            .map(|pair| (pair[0] & 15) | (pair.get(1).copied().unwrap_or(0) & 15) << 4)
            .collect::<Vec<_>>();
        builder.emit_const(&name, OvElement::I4, &dims, &packed)?
    } else if element == OvElement::Bool {
        // Normalize TOSA bool serialization to strict 0/1 storage bytes.
        let mut normalized = Vec::new();
        normalized
            .try_reserve_exact(data.len())
            .map_err(|_| LoweringError::ResourceLimit)?;
        normalized.extend(data.iter().map(|byte| u8::from(*byte != 0)));
        builder.emit_const(&name, element, &dims, &normalized)?
    } else {
        builder.emit_const(&name, element, &dims, data)?
    };
    builder.set_source(output, port);
    Ok(())
}

fn can_pack_i4(analysis: &TosaAnalysis<'_>, value: ValueId, data: &[u8]) -> bool {
    if data.iter().any(|v| !(-8..=7).contains(&(*v as i8)))
        || analysis
            .blocks()
            .iter()
            .any(|b| analysis.block_outputs(b.id()).contains(&value))
    {
        return false;
    }
    let mut consumed = false;
    for operator in analysis.operators() {
        if !analysis.operator_inputs(operator.id()).contains(&value) {
            continue;
        }
        consumed = true;
        if operator.op() != Op::CAST
            || !matches!(
                tensor(analysis, analysis.operator_outputs(operator.id())[0]).map(|t| t.dtype()),
                Ok(DType::FP16 | DType::FP32)
            )
        {
            return false;
        }
    }
    consumed
}

/// Fold a shared RHS's explicit TOSA transpose into native MatMul. In particular,
/// expose `[N,groups,group]` -> `[N,K]` compressed weights to OpenVINO's FC matcher;
/// retaining the redundant batch-one axis prevents compressed kernel selection.
/// Only this consumer changes: any other users keep the original graph values.
fn encode_transposed_matmul(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    inputs: &[ValueId],
    outputs: &[ValueId],
    stem: &str,
) -> Result<bool, LoweringError> {
    let Some(transpose) = analysis.value(inputs[1]).producer() else {
        return Ok(false);
    };
    let OpAttributes::Transpose { perms } = analysis.operator(transpose).source().attributes()
    else {
        return Ok(false);
    };
    if perms.iter().collect::<Vec<_>>() != [0, 2, 1] {
        return Ok(false);
    }
    let matrix = analysis.operator_inputs(transpose)[0];
    let matrix_dims = static_dims(tensor(analysis, matrix)?)?;
    if matrix_dims.len() != 3 || matrix_dims[0] != 1 {
        return Ok(false);
    }
    let source = match analysis.value(matrix).producer() {
        Some(op) if analysis.operator(op).op() == Op::RESHAPE => analysis.operator_inputs(op)[0],
        _ => matrix,
    };
    let (source, dims) = value_port_dims(builder, analysis, source)?;
    let shape = &matrix_dims[1..];
    let shape_port = builder.emit_i64_const(&format!("{stem}_rhs_shape"), shape, false)?;
    let element = builder.element(tensor(analysis, matrix)?.dtype())?;
    let rhs = builder.emit_layer(
        "Reshape",
        "opset1",
        &format!("{stem}_rhs"),
        "special_zero=\"false\"",
        &[(source, &dims), (shape_port, &[2])],
        &[(element, shape)],
    )[0];
    let (lhs, lhs_dims) = value_port_dims(builder, analysis, inputs[0])?;
    let out_dims = static_dims(tensor(analysis, outputs[0])?)?;
    let result = builder.emit_layer(
        "MatMul",
        "opset1",
        stem,
        "transpose_a=\"false\" transpose_b=\"true\"",
        &[(lhs, &lhs_dims), (rhs, shape)],
        &[(element, &out_dims)],
    )[0];
    builder.set_source(outputs[0], result);
    Ok(true)
}

/// `x` rounded to FP8 and widened back to its own type: a `FakeConvert` of scale one.
fn encode_fp8_round_trip(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    narrow: ValueId,
    output: ValueId,
    stem: &str,
) -> Result<bool, LoweringError> {
    let kind = OvElement::for_dtype(tensor(analysis, narrow)?.dtype())?;
    let Some(cast) = analysis.value(narrow).producer() else {
        return Ok(false);
    };
    if !matches!(kind, OvElement::F8E4M3 | OvElement::F8E5M2)
        || analysis.operator(cast).op() != Op::CAST
    {
        return Ok(false);
    }
    let x = analysis.operator_inputs(cast)[0];
    let element = OvElement::for_dtype(tensor(analysis, output)?.dtype())?;
    if OvElement::for_dtype(tensor(analysis, x)?.dtype())? != element {
        return Ok(false);
    }
    let one: &[u8] = match element {
        OvElement::F16 => &[0x00, 0x3c],
        OvElement::F32 => &[0x00, 0x00, 0x80, 0x3f],
        _ => return Ok(false),
    };
    let scale = builder.emit_const(&format!("{stem}_scale"), element, &[], one)?;
    let (x, dims) = value_port_dims(builder, analysis, x)?;
    let port = builder.emit_layer(
        "FakeConvert",
        "opset13",
        stem,
        &format!("destination_type=\"{}\"", kind.element_type()),
        &[(x, &dims), (scale, &[])],
        &[(element, &dims)],
    )[0];
    builder.set_source(output, port);
    Ok(true)
}

/// Emit a product of `[batch, ...]` operands as `[1, batch, ...]`, a transposed right-hand side
/// folded in. The NPU compiler runs a leading dimension one entry after another and tiles the
/// others over its engines: an attention's heads belong to those.
fn encode_batched_matmul(
    builder: &mut IrBuilder,
    analysis: &TosaAnalysis<'_>,
    inputs: &[ValueId],
    outputs: &[ValueId],
    stem: &str,
) -> Result<bool, LoweringError> {
    let result = static_dims(tensor(analysis, outputs[0])?)?;
    if result.len() != 3 || result[0] == 1 {
        return Ok(false);
    }
    let element = builder.element(tensor(analysis, outputs[0])?.dtype())?;
    let transposed = analysis.value(inputs[1]).producer().filter(|id| {
        matches!(analysis.operator(*id).source().attributes(),
            OpAttributes::Transpose { perms } if perms.iter().eq([0, 2, 1]))
    });
    let right = transposed.map_or(inputs[1], |id| analysis.operator_inputs(id)[0]);
    let widen = |dims: &[i64]| [&[1], dims].concat();
    let mut operands = Vec::with_capacity(2);
    for (value, side) in [(inputs[0], "lhs"), (right, "rhs")] {
        let (source, dims) = value_port_dims(builder, analysis, value)?;
        let wide = widen(&dims);
        let shape = builder.emit_i64_const(&format!("{stem}_{side}_shape"), &wide, false)?;
        let port = builder.emit_layer(
            "Reshape",
            "opset1",
            &format!("{stem}_{side}"),
            "special_zero=\"false\"",
            &[(source, &dims), (shape, &[4])],
            &[(element, &wide)],
        )[0];
        operands.push((port, wide));
    }
    let wide = widen(&result);
    let product = builder.emit_layer(
        "MatMul",
        "opset1",
        stem,
        &format!(
            "transpose_a=\"false\" transpose_b=\"{}\"",
            transposed.is_some()
        ),
        &[
            (operands[0].0, &operands[0].1),
            (operands[1].0, &operands[1].1),
        ],
        &[(element, &wide)],
    )[0];
    let shape = builder.emit_i64_const(&format!("{stem}_out_shape"), &result, false)?;
    let port = builder.emit_layer(
        "Reshape",
        "opset1",
        &format!("{stem}_out"),
        "special_zero=\"false\"",
        &[(product, &wide), (shape, &[3])],
        &[(element, &result)],
    )[0];
    builder.set_source(outputs[0], port);
    Ok(true)
}

fn constant_is_parameter_only(analysis: &TosaAnalysis<'_>, value: ValueId) -> bool {
    let mut consumed = false;
    for operator in analysis.operators() {
        for (index, input) in analysis.operator_inputs(operator.id()).iter().enumerate() {
            if *input != value {
                continue;
            }
            consumed = true;
            if !matches!(
                (operator.op(), index),
                (Op::MATMUL, 2 | 3) | (Op::MUL, 2) | (Op::NEGATE, 1 | 2) | (Op::RESHAPE, 1)
            ) {
                return false;
            }
        }
    }
    consumed
}

/// The element type an FP8 operand of `op` must be widened to before emission, if any.
///
/// The NPU compiler's IE dialect declares `MatMul` operands as
/// `RankedTensorOf<[F16, F32, F64, SI32, quant_QuantizedType]>`, so MLIR's own verifier rejects a
/// MatMul over raw FP8 before any hardware question is asked. Widening is exact -- every FP8
/// value is representable in binary16 -- and costs nothing semantically, because TOSA's FP8
/// `MATMUL` already accumulates into FP16: the widened operands and the declared output type
/// agree, so nothing narrows back. Data movement is deliberately absent here; it must stay FP8
/// to remain bit-exact, since a widen/narrow round trip may canonicalize a NaN payload.
fn fp8_widening(op: Op, dtype: DType) -> Option<OvElement> {
    let is_fp8 = matches!(dtype, DType::FP8E4M3 | DType::FP8E5M2);
    (is_fp8 && op == Op::MATMUL).then_some(OvElement::F16)
}

fn validate_quantized_types(
    analysis: &TosaAnalysis<'_>,
    op: Op,
    inputs: &[ValueId],
    outputs: &[ValueId],
) -> Result<(), LoweringError> {
    let input = tensor(analysis, inputs[0])?.dtype();
    let output = tensor(analysis, outputs[0])?.dtype();
    let float = |d| matches!(d, DType::FP16 | DType::FP32);
    let valid = match op {
        Op::CAST => {
            (input == DType::INT8 && (output == DType::INT32 || float(output)))
                || (float(input) && float(output))
                || (float(input) && output == DType::INT32)
                || (input == DType::INT32 && float(output))
        }
        Op::ADD => input == DType::INT32 || float(input),
        Op::MUL | Op::MATMUL => float(input),
        Op::GATHER => float(input),
        Op::RESHAPE | Op::TRANSPOSE | Op::CONCAT | Op::SLICE => true,
        _ => return validate_operator_types(analysis, op, inputs, outputs),
    };
    if valid {
        Ok(())
    } else {
        Err(LoweringError::UnsupportedType(input))
    }
}

fn validate_operator_types(
    analysis: &TosaAnalysis<'_>,
    op: Op,
    inputs: &[ValueId],
    outputs: &[ValueId],
) -> Result<(), LoweringError> {
    let require = |value, predicate: fn(DType) -> bool| {
        let dtype = tensor(analysis, value)?.dtype();
        if predicate(dtype) {
            Ok(())
        } else {
            Err(LoweringError::UnsupportedType(dtype))
        }
    };
    let is_float = |dtype| matches!(dtype, DType::FP16 | DType::FP32);
    let is_float_or_fp8 = |dtype| {
        matches!(
            dtype,
            DType::FP16 | DType::FP32 | DType::FP8E4M3 | DType::FP8E5M2
        )
    };
    let is_movable = |dtype| {
        matches!(
            dtype,
            DType::FP16 | DType::FP32 | DType::INT8 | DType::FP8E4M3 | DType::FP8E5M2
        )
    };
    let is_bool = |dtype| dtype == DType::BOOL;
    let is_int32 = |dtype| dtype == DType::INT32;

    match op {
        Op::IDENTITY => {
            for value in inputs.iter().chain(outputs) {
                require(*value, is_movable)?;
            }
        }
        // CAST is the one operator whose input and output types are *meant* to differ, so each
        // side is checked independently rather than against a shared predicate.
        Op::CAST => {
            for value in inputs.iter().chain(outputs) {
                require(*value, |t| {
                    matches!(
                        t,
                        DType::FP16 | DType::FP32 | DType::FP8E4M3 | DType::FP8E5M2 | DType::INT32
                    )
                })?;
            }
        }
        Op::GATHER => {
            require(inputs[0], is_float)?;
            require(inputs[1], is_int32)?;
            require(outputs[0], is_float)?;
        }
        Op::MINIMUM | Op::MAXIMUM => {
            for value in inputs.iter().chain(outputs) {
                require(*value, |t| {
                    matches!(t, DType::FP16 | DType::FP32 | DType::INT32)
                })?;
            }
        }
        // FP8 operands are legal and widened at emission; the result is not FP8. TOSA's FP8
        // MATMUL accumulates into FP16, so requiring a float output states that rule locally.
        Op::MATMUL => {
            for value in inputs {
                require(*value, is_float_or_fp8)?;
            }
            require(outputs[0], is_float)?;
        }
        // Data movement and pooling carry FP8 through unchanged: these are the operators whose
        // FP8 form must stay bit-exact, so nothing widens and nothing rounds.
        Op::CONCAT | Op::RESHAPE | Op::REVERSE | Op::TRANSPOSE | Op::SLICE | Op::MAX_POOL2D => {
            for value in inputs.iter().chain(outputs) {
                require(*value, is_float_or_fp8)?;
            }
        }
        Op::LOGICAL_AND | Op::LOGICAL_OR | Op::LOGICAL_XOR | Op::LOGICAL_NOT => {
            for value in inputs.iter().chain(outputs) {
                require(*value, is_bool)?;
            }
        }
        Op::EQUAL | Op::GREATER | Op::GREATER_EQUAL => {
            for value in inputs {
                require(*value, is_float)?;
            }
            require(outputs[0], is_bool)?;
        }
        Op::SELECT => {
            require(inputs[0], is_bool)?;
            for value in inputs[1..].iter().chain(outputs) {
                require(*value, is_float)?;
            }
        }
        Op::ARGMAX => {
            require(inputs[0], is_float_or_fp8)?;
            require(outputs[0], is_int32)?;
        }
        _ => {
            for value in inputs.iter().chain(outputs) {
                require(*value, is_float)?;
            }
        }
    }
    Ok(())
}

fn require_propagating_nan(nan_mode: NanPropagationMode) -> Result<(), LoweringError> {
    if nan_mode == NanPropagationMode::PROPAGATE {
        Ok(())
    } else {
        Err(LoweringError::UnsupportedGraph)
    }
}

/// Format a float attribute value; IR attribute text has no NaN spelling this crate relies on.
fn attr_float(value: f32) -> Result<String, LoweringError> {
    if value.is_nan() {
        return Err(LoweringError::UnsupportedGraph);
    }
    Ok(format!("{value}"))
}

fn decode_float(dtype: DType, bytes: &[u8]) -> Result<f32, LoweringError> {
    match dtype {
        DType::FP16 if bytes.len() == 2 => Ok(f16_to_f32(u16::from_le_bytes(
            bytes.try_into().expect("length checked"),
        ))),
        DType::FP32 if bytes.len() == 4 => Ok(f32::from_le_bytes(bytes.try_into().unwrap())),
        _ => Err(LoweringError::UnsupportedType(dtype)),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = u32::from(bits & 0x03ff);
    let converted = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let shift = fraction.leading_zeros() - 21;
            let normalized = fraction << shift;
            sign | ((127 - 15 - shift + 1) << 23) | ((normalized & 0x03ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((u32::from(exponent) + 127 - 15) << 23) | (fraction << 13),
    };
    f32::from_bits(converted)
}

fn serialized_float_is_zero(dtype: DType, bytes: &[u8]) -> bool {
    match dtype {
        DType::FP16 if bytes.len() == 2 => {
            u16::from_le_bytes(bytes.try_into().expect("length checked")) & 0x7fff == 0
        }
        DType::FP32 if bytes.len() == 4 => {
            u32::from_le_bytes(bytes.try_into().expect("length checked")) & 0x7fff_ffff == 0
        }
        DType::FP8E4M3 | DType::FP8E5M2 if bytes.len() == 1 => bytes[0] & 0x7f == 0,
        _ => false,
    }
}

#[cfg(test)]
mod fp8_graphs_impl {
    use super::*;
    use virtio_accel_tosa_build::{OperatorKind, OwnedGraph, OwnedOperator, OwnedTensor};
    pub(crate) fn fp8_matmul_graph(dtype: DType) -> Vec<u8> {
        let (m, k, n) = (4, 6, 2);
        let mut graph = OwnedGraph::new("main");
        graph
            .push_tensor(OwnedTensor::new("a", vec![1, m, k], dtype))
            .push_tensor(OwnedTensor::new("b", vec![1, k, n], dtype))
            .push_tensor(OwnedTensor::constant("a_zp", vec![1], dtype, vec![0]))
            .push_tensor(OwnedTensor::constant("b_zp", vec![1], dtype, vec![0]))
            .push_tensor(OwnedTensor::new("y", vec![1, m, n], DType::FP16))
            .push_operator(OwnedOperator::new(
                OperatorKind::Const,
                vec![],
                vec!["a_zp".into()],
            ))
            .push_operator(OwnedOperator::new(
                OperatorKind::Const,
                vec![],
                vec!["b_zp".into()],
            ))
            .push_operator(OwnedOperator::new(
                OperatorKind::MatMul,
                vec!["a".into(), "b".into(), "a_zp".into(), "b_zp".into()],
                vec!["y".into()],
            ))
            .push_input("a")
            .push_input("b")
            .push_output("y");
        graph.build(OPENVINO_TOSA_FP8_TARGET).unwrap()
    }

    pub(crate) fn fp8_pool_graph(dtype: DType) -> Vec<u8> {
        let mut graph = OwnedGraph::new("main");
        graph
            .push_tensor(OwnedTensor::new("x", vec![1, 4, 4, 1], dtype))
            .push_tensor(OwnedTensor::new("y", vec![1, 2, 2, 1], dtype))
            .push_operator(OwnedOperator::new(
                OperatorKind::MaxPool2d {
                    kernel: [2, 2],
                    stride: [2, 2],
                    pad: [0; 4],
                    nan_mode: NanPropagationMode::PROPAGATE,
                },
                vec!["x".into()],
                vec!["y".into()],
            ))
            .push_input("x")
            .push_output("y");
        graph.build(OPENVINO_TOSA_FP8_TARGET).unwrap()
    }

    pub(crate) fn fp8_transpose_graph(dtype: DType) -> Vec<u8> {
        let mut graph = OwnedGraph::new("main");
        graph
            .push_tensor(OwnedTensor::new("x", vec![2, 3], dtype))
            .push_tensor(OwnedTensor::new("y", vec![3, 2], dtype))
            .push_operator(OwnedOperator::new(
                OperatorKind::Transpose {
                    perms: [1, 0, 0, 0, 0, 0],
                    rank: 2,
                },
                vec!["x".into()],
                vec!["y".into()],
            ))
            .push_input("x")
            .push_output("y");
        graph.build(OPENVINO_TOSA_FP8_TARGET).unwrap()
    }
}

#[cfg(test)]
pub(crate) use fp8_graphs_impl::{fp8_matmul_graph, fp8_pool_graph, fp8_transpose_graph};

#[cfg(test)]
mod tests {
    use super::*;

    use virtio_accel_conformance::numerics::{
        HEXAGON_LOGICAL_CASES, IDENTITY_EDGES_FP16, IDENTITY_EDGES_FP32, IDENTITY_FP8E4M3,
        IDENTITY_FP8E5M2, IDENTITY_INT4, IDENTITY_INT8, MATMUL_FP16, MATMUL_FP32, MATMUL_INT8,
        MAX_POOL2D_FP16, MAX_POOL2D_FP32, MUL_FP16,
    };

    const IDENTITY_FP32_LOCAL: &[u8] = include_bytes!("../tests/data/identity-fp32-v1.0.0.tosa");

    fn xml_str(lowered: &LoweredModel) -> &str {
        core::str::from_utf8(&lowered.xml).expect("lowered documents are UTF-8")
    }

    #[test]
    fn lowers_a_verified_tosa_model_without_host_dependencies() {
        let lowered = lower_tosa(IDENTITY_FP32_LOCAL, OPENVINO_TOSA_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert!(xml.starts_with("<?xml version=\"1.0\"?><net name=\"tosa\" version=\"11\">"));
        assert_eq!(xml.matches("type=\"Parameter\"").count(), 1);
        assert_eq!(xml.matches("type=\"Result\"").count(), 1);
        assert_eq!(xml.matches("type=\"Const\"").count(), 0);
        // Identity materializes as a same-type Convert; a bare parameter-to-result edge would
        // complete without writing a caller-bound output tensor.
        assert_eq!(xml.matches("type=\"Convert\"").count(), 1);
        assert!(xml.contains("destination_type=\"f32\""));
        assert!(
            xml.contains("<edge from-layer=\"0\" from-port=\"0\" to-layer=\"1\" to-port=\"0\"/>")
        );
        assert!(
            xml.contains("<edge from-layer=\"1\" from-port=\"1\" to-layer=\"2\" to-port=\"0\"/>")
        );
        assert!(lowered.weights.is_empty());
        assert_eq!(lowered.features.len(), 2);
        assert_eq!(
            (lowered.features[0].slot, lowered.features[0].role),
            (0, LoweredFeatureRole::Input)
        );
        assert_eq!(
            (lowered.features[1].slot, lowered.features[1].role),
            (1, LoweredFeatureRole::Output)
        );
        assert_eq!(lowered.features[0].io_index, 0);
        assert_eq!(lowered.features[1].io_index, 0);
        assert_eq!(lowered.features[0].element, OvElement::F32);
        assert_eq!(lowered.features[0].byte_len, lowered.features[1].byte_len);
    }

    #[test]
    fn rejects_a_different_tosa_target_before_parsing() {
        let integer_target = Target::new(
            Version::TOSA_1_0,
            ProfileSet::INTEGER,
            Level::Level8K,
            ExtensionSet::INT4,
        );
        assert_eq!(
            lower_tosa(IDENTITY_FP32_LOCAL, integer_target).unwrap_err(),
            LoweringError::UnsupportedGraph
        );
    }

    /// FP8 MATMUL must reach the device as an FP16 MatMul fed by two explicit widening Converts.
    /// The NPU compiler's IE dialect declares MatMul operands without the FP8 types, so emitting
    /// a raw FP8 MatMul is rejected by MLIR's verifier -- this asserts the structure that avoids
    /// it, rather than numerics the plugin is free to accumulate its own way.
    #[test]
    fn fp8_matmul_reaches_the_device_widened() {
        for dtype in [DType::FP8E4M3, DType::FP8E5M2] {
            let lowered = lower_tosa(&fp8_matmul_graph(dtype), OPENVINO_TOSA_FP8_TARGET)
                .unwrap_or_else(|error| panic!("{dtype:?}: {error:?}"));
            let xml = xml_str(&lowered);
            assert_eq!(
                xml.matches("type=\"Convert\"").count(),
                2,
                "{dtype:?}: expected one widening Convert per operand\n{xml}"
            );
            assert_eq!(xml.matches("type=\"MatMul\"").count(), 1, "{dtype:?}");
            assert!(xml.contains("destination_type=\"f16\""), "{dtype:?}");
            // The FP8 boundary survives: the parameters are still FP8 at the model edge, which
            // is where the bandwidth saving lives.
            let spelling = if dtype == DType::FP8E4M3 {
                "F8E4M3"
            } else {
                "F8E5M2"
            };
            assert!(
                xml.contains(spelling),
                "{dtype:?}: boundary lost its FP8 type"
            );
        }
    }

    /// Pooling widens around the window only. No plugin has an FP8 pooling primitive, but the
    /// transposes either side stay FP8, so the bytes that move stay narrow.
    #[test]
    fn fp8_pooling_widens_only_around_the_window() {
        for dtype in [DType::FP8E4M3, DType::FP8E5M2] {
            let lowered = lower_tosa(&fp8_pool_graph(dtype), OPENVINO_TOSA_FP8_TARGET)
                .unwrap_or_else(|error| panic!("{dtype:?}: {error:?}"));
            let xml = xml_str(&lowered);
            assert_eq!(
                xml.matches("type=\"Convert\"").count(),
                2,
                "{dtype:?}: expected a widen and a narrow\n{xml}"
            );
            assert_eq!(xml.matches("type=\"MaxPool\"").count(), 1, "{dtype:?}");
            assert_eq!(xml.matches("type=\"Transpose\"").count(), 2, "{dtype:?}");
        }
    }

    /// Data movement must not widen: a round trip through binary16 could canonicalize a NaN
    /// payload, and the tier's claim for movement is that it is bit-exact.
    #[test]
    fn fp8_data_movement_never_widens() {
        for dtype in [DType::FP8E4M3, DType::FP8E5M2] {
            let lowered = lower_tosa(&fp8_transpose_graph(dtype), OPENVINO_TOSA_FP8_TARGET)
                .unwrap_or_else(|error| panic!("{dtype:?}: {error:?}"));
            let xml = xml_str(&lowered);
            assert_eq!(
                xml.matches("type=\"Convert\"").count(),
                0,
                "{dtype:?}: FP8 movement was widened\n{xml}"
            );
            assert_eq!(xml.matches("type=\"Transpose\"").count(), 1, "{dtype:?}");
            assert_eq!(lowered.features[0].element, OvElement::I8);
            assert_eq!(lowered.features[1].element, OvElement::I8);
        }
    }

    #[test]
    fn reports_the_exact_integer_boundary_independently_of_other_low_precision_types() {
        // INT4 has no tier here and must stay out of the reported boundary. FP8 left this list
        // when the FP8 tier landed (ADR 0009); it is now reported like any other admitted dtype.
        assert!(!supports_tosa_dtype(DType::INT4), "INT4");
        for dtype in [
            DType::FP16,
            DType::FP32,
            DType::FP8E4M3,
            DType::FP8E5M2,
            DType::INT8,
            DType::INT32,
            DType::BOOL,
        ] {
            assert!(supports_tosa_dtype(dtype), "{dtype:?}");
        }
    }

    #[test]
    fn descriptors_separate_parameter_constants_and_integer_boundaries() {
        let parameter = OPENVINO_TOSA_CAPABILITY.dtype(DType::INT8).unwrap();
        assert_eq!(parameter.roles, ValueRoles::CONSTANT);
        assert!(
            parameter
                .constraints
                .contains(DTypeConstraints::PARAMETER_ONLY)
        );
        assert!(OPENVINO_TOSA_INTEGER_CAPABILITY.supports_dtype(DType::INT8, ValueRoles::INPUT));
        assert!(!OPENVINO_TOSA_INTEGER_CAPABILITY.supports_operator(Op::ADD));
        let pool = OPENVINO_TOSA_CAPABILITY.operator(Op::MAX_POOL2D).unwrap();
        assert!(
            pool.constraints
                .contains(OperatorConstraints::PROPAGATING_NAN)
        );
        assert!(pool.constraints.contains(OperatorConstraints::ZERO_PADDING));
    }

    #[test]
    fn lowers_boolean_model_boundaries_as_direct_bytes() {
        let case = HEXAGON_LOGICAL_CASES
            .iter()
            .find(|case| case.name == "logical-or")
            .unwrap();
        let lowered = lower_tosa(case.artifact, OPENVINO_TOSA_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert_eq!(xml.matches("type=\"Parameter\"").count(), 2);
        assert_eq!(xml.matches("type=\"LogicalOr\"").count(), 1);
        assert_eq!(xml.matches("type=\"Result\"").count(), 1);
        assert!(xml.contains("element_type=\"boolean\""));
        assert!(xml.contains("precision=\"BOOL\""));
        assert_eq!(lowered.features.len(), 3);
        for feature in &lowered.features {
            assert_eq!(feature.element, OvElement::Bool);
            assert_eq!(feature.byte_len, 4);
        }
    }

    #[test]
    fn rejects_unimplemented_low_precision_extensions_at_the_declared_target_boundary() {
        for (case, extensions, profiles) in [
            (IDENTITY_INT4, ExtensionSet::INT4, ProfileSet::INTEGER),
            (
                IDENTITY_FP8E4M3,
                ExtensionSet::FP8E4M3,
                ProfileSet::FLOATING_POINT,
            ),
            (
                IDENTITY_FP8E5M2,
                ExtensionSet::FP8E5M2,
                ProfileSet::FLOATING_POINT,
            ),
        ] {
            let target = Target::new(Version::TOSA_1_0, profiles, Level::Level8K, extensions);
            assert_eq!(
                lower_tosa(case.artifact, target).unwrap_err(),
                LoweringError::UnsupportedGraph,
                "{}",
                case.name
            );
        }
    }

    #[test]
    fn lowers_int8_identity_with_direct_byte_boundaries() {
        let lowered = lower_tosa(IDENTITY_INT8.artifact, OPENVINO_TOSA_INTEGER_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert!(xml.contains("element_type=\"i8\""));
        assert!(xml.contains("precision=\"I8\""));
        assert!(xml.contains("destination_type=\"i8\""));
        assert_eq!(lowered.features[0].element, OvElement::I8);
        assert_eq!(lowered.features[0].byte_len, 8);
        assert_eq!(lowered.features[1].byte_len, 8);
    }

    #[test]
    fn target_profiles_cannot_admit_the_other_tiers_tensor_types() {
        assert_eq!(
            lower_tosa(IDENTITY_INT8.artifact, OPENVINO_TOSA_TARGET).unwrap_err(),
            LoweringError::UnsupportedType(DType::INT8)
        );
        assert!(matches!(
            lower_tosa(IDENTITY_FP32_LOCAL, OPENVINO_TOSA_INTEGER_TARGET),
            Err(LoweringError::Analysis(_))
        ));
    }

    #[test]
    fn floating_target_admits_only_parameter_only_int8_constants() {
        let lowered = lower_tosa(MUL_FP16.artifact, OPENVINO_TOSA_TARGET).unwrap();
        assert!(xml_str(&lowered).contains("type=\"Multiply\""));

        // A graph-visible INT8 boundary remains an integer-tier program.
        assert_eq!(
            lower_tosa(IDENTITY_INT8.artifact, OPENVINO_TOSA_TARGET).unwrap_err(),
            LoweringError::UnsupportedType(DType::INT8)
        );
    }

    #[test]
    fn single_batch_byte_lookups_avoid_batched_gather() {
        let bytes =
            virtio_accel_tosa_build::quantized::nvfp4_matmul_fp16(1, 1, 16, 0x3c00).unwrap();
        let lowered = lower_tosa(&bytes, OPENVINO_TOSA_QUANTIZED_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert_eq!(xml.matches("batch_dims=\"0\"").count(), 3);
        assert!(!xml.contains("batch_dims=\"1\""));
        assert_eq!(xml.matches("_flat_indices").count(), 3);
    }

    #[test]
    fn rejects_integer_dots_outside_exact_binary32_range() {
        use virtio_accel_tosa_build::{OperatorKind, OwnedGraph, OwnedOperator, OwnedTensor};
        for (k, zero, accepted) in [
            (1024, 0i8, true),
            (1025, 0, false),
            (258, -128, true),
            (259, -128, false),
        ] {
            let mut graph = OwnedGraph::new("integer_dot");
            for (name, shape, dtype) in [
                ("a", vec![1, 1, k], DType::INT8),
                ("b", vec![1, k, 1], DType::INT8),
                ("out", vec![1, 1, 1], DType::INT32),
            ] {
                graph.push_tensor(OwnedTensor::new(name, shape, dtype));
            }
            graph.push_tensor(OwnedTensor::constant(
                "zero",
                vec![1],
                DType::INT8,
                vec![zero as u8],
            ));
            graph.push_operator(OwnedOperator::new(
                OperatorKind::Const,
                vec![],
                vec!["zero".into()],
            ));
            graph.push_operator(OwnedOperator::new(
                OperatorKind::MatMul,
                vec!["a".into(), "b".into(), "zero".into(), "zero".into()],
                vec!["out".into()],
            ));
            graph.push_input("a");
            graph.push_input("b");
            graph.push_output("out");
            let bytes = graph.build(OPENVINO_TOSA_INTEGER_TARGET).unwrap();
            assert_eq!(
                lower_tosa(&bytes, OPENVINO_TOSA_INTEGER_TARGET).is_ok(),
                accepted,
                "K={k}, zero={zero}"
            );
        }
    }

    #[test]
    fn lowers_int8_matmul_with_explicit_zero_point_legalization() {
        let lowered = lower_tosa(MATMUL_INT8.artifact, OPENVINO_TOSA_INTEGER_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert_eq!(xml.matches("type=\"Parameter\"").count(), 2);
        assert_eq!(xml.matches("type=\"Convert\"").count(), 2);
        assert_eq!(xml.matches("type=\"Subtract\"").count(), 2);
        assert_eq!(xml.matches("type=\"MatMul\"").count(), 1);
        assert!(xml.contains("destination_type=\"i32\""));
        assert!(xml.contains("element_type=\"i8\""));
        assert!(xml.contains("element_type=\"i32\""));
        assert_eq!(lowered.features[0].element, OvElement::I8);
        assert_eq!(lowered.features[1].element, OvElement::I8);
        assert_eq!(lowered.features[2].element, OvElement::I32);
        assert_eq!(lowered.features[2].byte_len, 16);
        let zero_points = [
            i32::from_le_bytes(lowered.weights[0..4].try_into().unwrap()),
            i32::from_le_bytes(lowered.weights[64..68].try_into().unwrap()),
        ];
        assert_eq!(zero_points, MATMUL_INT8.zero_points.map(i32::from));
    }

    #[test]
    fn lowers_batched_matmul_without_encoding_parameter_constants() {
        let lowered = lower_tosa(MATMUL_FP32.artifact, OPENVINO_TOSA_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert_eq!(xml.matches("type=\"Parameter\"").count(), 2);
        assert_eq!(xml.matches("type=\"Result\"").count(), 1);
        assert!(xml.contains("type=\"MatMul\""));
        assert!(xml.contains("transpose_a=\"false\" transpose_b=\"false\""));
        // The zero-point operands are parameter-only constants and never become Const layers.
        assert_eq!(xml.matches("type=\"Const\"").count(), 0);
        assert!(lowered.weights.is_empty());
        assert_eq!(lowered.features.len(), 3);
        assert_eq!(lowered.features[2].io_index, 0);
    }

    #[test]
    fn lowers_the_shared_fp32_edge_identity_artifact() {
        let lowered = lower_tosa(IDENTITY_EDGES_FP32.artifact, OPENVINO_TOSA_TARGET).unwrap();
        assert_eq!(lowered.features.len(), 2);
        assert_eq!(lowered.features[0].byte_len, 32);
    }

    #[test]
    fn lowers_nhwc_max_pool_through_explicit_layout_transposes() {
        let lowered = lower_tosa(MAX_POOL2D_FP32.artifact, OPENVINO_TOSA_TARGET).unwrap();
        let xml = xml_str(&lowered);
        assert_eq!(xml.matches("type=\"Transpose\"").count(), 2);
        assert_eq!(xml.matches("type=\"MaxPool\"").count(), 1);
        assert!(xml.contains(
            "strides=\"2,2\" kernel=\"2,2\" pads_begin=\"0,0\" pads_end=\"0,0\" \
             rounding_type=\"floor\" auto_pad=\"explicit\""
        ));
        // Two i64 permutation constants, each 64-byte aligned in the weights blob.
        assert_eq!(xml.matches("type=\"Const\"").count(), 2);
        assert!(xml.contains("offset=\"0\" size=\"32\""));
        assert!(xml.contains("offset=\"64\" size=\"32\""));
        assert_eq!(lowered.weights.len(), 96);
        let perms = |offset: usize| {
            (0..4)
                .map(|index| {
                    i64::from_le_bytes(
                        lowered.weights[offset + index * 8..offset + index * 8 + 8]
                            .try_into()
                            .unwrap(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(perms(0), [0, 3, 1, 2]);
        assert_eq!(perms(64), [0, 2, 3, 1]);
    }

    #[test]
    fn lowers_every_shared_fp16_numerical_artifact() {
        for (name, artifact) in [
            ("identity", IDENTITY_EDGES_FP16.artifact),
            ("matmul", MATMUL_FP16.artifact),
            ("max_pool2d", MAX_POOL2D_FP16.artifact),
        ] {
            let lowered = lower_tosa(artifact, OPENVINO_TOSA_TARGET).unwrap_or_else(|error| {
                panic!("fp16 {name} failed to lower: {error}");
            });
            let xml = xml_str(&lowered);
            assert!(xml.contains("element_type=\"f16\""), "{name}");
            assert!(xml.contains("precision=\"FP16\""), "{name}");
            assert_eq!(lowered.features[0].element, OvElement::F16, "{name}");
        }
    }

    #[test]
    fn fp16_constant_bytes_are_preserved_bit_exactly() {
        let mut builder = IrBuilder::new(0).unwrap();
        // A quiet NaN with a payload, negative zero, and a subnormal: raw storage must survive.
        let bytes: [u8; 6] = [0x01, 0x7e, 0x00, 0x80, 0x01, 0x00];
        let port = builder
            .emit_const("payload", OvElement::F16, &[3], &bytes)
            .unwrap();
        assert_eq!(port, PortRef { layer: 0, port: 0 });
        assert_eq!(&builder.weights[..6], &bytes);
        // A second constant lands at the next 64-byte boundary.
        builder
            .emit_const("aligned", OvElement::F32, &[1], &1.0f32.to_le_bytes())
            .unwrap();
        assert_eq!(builder.weights.len(), 68);
        assert_eq!(&builder.weights[64..68], &1.0f32.to_le_bytes());
        assert!(builder.layers.contains("offset=\"64\" size=\"4\""));
    }

    #[test]
    fn scalar_constants_are_rank_zero() {
        let mut builder = IrBuilder::new(0).unwrap();
        builder.emit_i64_const("k", &[1], true).unwrap();
        assert!(builder.layers.contains("shape=\"\""));
        assert!(builder.layers.contains("size=\"8\""));
        assert!(!builder.layers.contains("<dim>"));
        assert_eq!(
            builder
                .emit_const("wrong", OvElement::F32, &[2], &[0u8; 4])
                .unwrap_err(),
            LoweringError::InvalidConstant
        );
    }

    #[test]
    fn f16_to_f32_preserves_zero_finite_and_nan_classes() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e01).is_nan());
    }

    #[test]
    fn attribute_floats_reject_nan_and_render_infinities() {
        assert_eq!(attr_float(1.5).unwrap(), "1.5");
        assert_eq!(attr_float(f32::INFINITY).unwrap(), "inf");
        assert_eq!(attr_float(f32::NEG_INFINITY).unwrap(), "-inf");
        assert_eq!(
            attr_float(f32::NAN).unwrap_err(),
            LoweringError::UnsupportedGraph
        );
    }

    #[test]
    fn generated_documents_never_contain_escapable_text() {
        for artifact in [
            IDENTITY_FP32_LOCAL,
            MATMUL_FP32.artifact,
            MAX_POOL2D_FP32.artifact,
        ] {
            let lowered = lower_tosa(artifact, OPENVINO_TOSA_TARGET).unwrap();
            let xml = xml_str(&lowered);
            assert!(!xml.contains('&'));
            assert!(!xml.contains('\''));
            assert_eq!(xml.matches('<').count(), xml.matches('>').count());
        }
    }
}

#[cfg(test)]
mod quantized_tests {
    use super::*;
    #[test]
    fn packed_nvfp4_lowering_keeps_byte_boundaries() {
        let bytes = virtio_accel_tosa_build::quantized::nvfp4_matmul(2, 16, 32, 0.125).unwrap();
        let lowered = lower_tosa(&bytes, OPENVINO_TOSA_QUANTIZED_TARGET).unwrap();
        assert_eq!(lowered.features[1].element, OvElement::I8);
        assert_eq!(lowered.features[2].element, OvElement::I8);
    }
}
