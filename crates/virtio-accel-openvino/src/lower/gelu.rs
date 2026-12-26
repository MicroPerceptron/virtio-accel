//! Recognize GELU, which TOSA has no operator for, in its two usual spellings:
//! `x * 0.5 * (1 + erf(x / sqrt 2))` and
//! `x * 0.5 * (1 + tanh(sqrt(2 / pi) * x * (1 + 0.044715 * x * x)))`.
//! The NPU compiler has an activation for it: a vision block with the second spelling took
//! 1.4 times as long on Lunar Lake (OpenVINO 2026.4). Source operations stay for their other
//! users.
use super::*;

/// The operands of `value`'s producer, if that is a two-operand `op`, in both orders.
fn pair(a: &TosaAnalysis<'_>, value: ValueId, op: Op) -> Option<[(ValueId, ValueId); 2]> {
    let id = a.value(value).producer()?;
    if a.operator(id).op() != op {
        return None;
    }
    let i = a.operator_inputs(id);
    // A MUL's third input is its shift, which must be 0 for any float.
    Some([(i[0], i[1]), (i[1], i[0])])
}

fn unary(a: &TosaAnalysis<'_>, value: ValueId, op: Op) -> Option<ValueId> {
    let id = a.value(value).producer()?;
    (a.operator(id).op() == op).then(|| a.operator_inputs(id)[0])
}

/// `value`'s other operand, if `op` combines it with the one number `number`.
fn with(a: &TosaAnalysis<'_>, value: ValueId, op: Op, number: f32) -> Option<ValueId> {
    pair(a, value, op)?
        .into_iter()
        .find_map(|(other, constant)| {
            let t = tensor(a, constant).ok()?;
            let bytes = a.serialized_constant(constant)?;
            let one = static_dims(t).ok()?.iter().all(|d| *d == 1);
            // Two roundings of the same number may differ in their last bit.
            let near = match t.dtype() {
                DType::FP32 => f32::EPSILON,
                DType::FP16 => 1.0 / 1024.0,
                _ => return None,
            };
            let found = decode_float(t.dtype(), bytes).ok()?;
            (one && (found - number).abs() <= near * number.abs()).then_some(other)
        })
}

/// The bend's operand and its OpenVINO name.
fn bend(a: &TosaAnalysis<'_>, value: ValueId) -> Option<(ValueId, &'static str)> {
    if let Some(inside) = unary(a, value, Op::ERF) {
        return Some((
            with(a, inside, Op::MUL, core::f32::consts::FRAC_1_SQRT_2)?,
            "ERF",
        ));
    }
    let inside = with(
        a,
        unary(a, value, Op::TANH)?,
        Op::MUL,
        (2.0 / core::f32::consts::PI).sqrt(),
    )?;
    pair(a, inside, Op::MUL)?.into_iter().find_map(|(x, more)| {
        let square = with(a, with(a, more, Op::ADD, 1.0)?, Op::MUL, 0.044715)?;
        (pair(a, square, Op::MUL)?[0] == (x, x)).then_some((x, "TANH"))
    })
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
    for (half, gate) in [(inputs[0], inputs[1]), (inputs[1], inputs[0])] {
        let Some(x) = with(a, half, Op::MUL, 0.5) else {
            continue;
        };
        let Some((of, mode)) = with(a, gate, Op::ADD, 1.0).and_then(|v| bend(a, v)) else {
            continue;
        };
        let shape = static_dims(tensor(a, x)?)?;
        if of != x || static_dims(tensor(a, output)?)? != shape {
            continue;
        }
        let port = builder.emit_layer(
            "Gelu",
            "opset7",
            stem,
            &format!("approximation_mode=\"{mode}\""),
            &[(builder.source(x)?, &shape)],
            &[(builder.element(dtype)?, &shape)],
        )[0];
        builder.set_source(output, port);
        return Ok(true);
    }
    Ok(false)
}
