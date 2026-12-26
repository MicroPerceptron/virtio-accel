//! Recognize a softmax spelled in TOSA, which has no operator for it:
//! `e = exp(x - reduce_max(x)); y = e * reciprocal(reduce_sum(e))`, over one axis.
//! The NPU compiler does not see through the spelling, and an attention block ran about
//! 1.5 times as long with it (Lunar Lake, OpenVINO 2026.4). Without the maximum's
//! subtraction the expression can overflow where a softmax does not, so that one stays
//! as written. Source operations stay for their other users.
use super::*;

fn inputs_of<'a>(a: &'a TosaAnalysis<'_>, value: ValueId, op: Op) -> Option<&'a [ValueId]> {
    let p = a.value(value).producer()?;
    (a.operator(p).op() == op).then(|| a.operator_inputs(p))
}

fn axis_of(a: &TosaAnalysis<'_>, value: ValueId) -> Option<i32> {
    match a.operator(a.value(value).producer()?).source().attributes() {
        OpAttributes::ReduceSum { axis } | OpAttributes::ReduceMax { axis, .. } => Some(axis),
        _ => None,
    }
}

/// The softmax's operand and axis, if `exp * inverse` is one.
fn matched(a: &TosaAnalysis<'_>, exp: ValueId, inverse: ValueId) -> Option<(ValueId, i32)> {
    let shifted = inputs_of(a, exp, Op::EXP)?[0];
    let sum = inputs_of(a, inverse, Op::RECIPROCAL)?[0];
    if inputs_of(a, sum, Op::REDUCE_SUM)? != [exp] {
        return None;
    }
    let axis = axis_of(a, sum)?;
    let [x, most] = *inputs_of(a, shifted, Op::SUB)? else {
        return None;
    };
    (inputs_of(a, most, Op::REDUCE_MAX)? == [x] && axis_of(a, most) == Some(axis))
        .then_some((x, axis))
}

pub(super) fn emit(
    builder: &mut IrBuilder,
    a: &TosaAnalysis<'_>,
    inputs: &[ValueId],
    output: ValueId,
    stem: &str,
) -> Result<bool, LoweringError> {
    let dtype = tensor(a, output)?.dtype();
    if !matches!(dtype, DType::FP16 | DType::FP32) {
        return Ok(false);
    }
    let Some((x, axis)) =
        matched(a, inputs[0], inputs[1]).or_else(|| matched(a, inputs[1], inputs[0]))
    else {
        return Ok(false);
    };
    let shape = static_dims(tensor(a, x)?)?;
    if tensor(a, x)?.dtype() != dtype || static_dims(tensor(a, output)?)? != shape {
        return Ok(false);
    }
    let port = builder.emit_layer(
        "SoftMax",
        "opset8",
        stem,
        &format!("axis=\"{axis}\""),
        &[(builder.source(x)?, &shape)],
        &[(builder.element(dtype)?, &shape)],
    )[0];
    builder.set_source(output, port);
    Ok(true)
}
