use super::*;
use virtio_accel_tosa_build::{
    OperatorKind as K, OwnedGraph, OwnedOperator, OwnedShape, OwnedTensor,
};

pub(crate) fn lookup(low: i32, high: i32) -> Vec<u8> {
    let mut g = OwnedGraph::new("bounded_lookup");
    for (name, shape, dtype) in [
        ("x", vec![1, 2], DType::FP32),
        ("cast", vec![1, 2], DType::INT32),
        ("lo", vec![1, 2], DType::INT32),
        ("index", vec![1, 2], DType::INT32),
        ("y", vec![1, 2, 2], DType::FP32),
    ] {
        g.tensors.push(OwnedTensor::new(name, shape, dtype));
    }
    for (name, shape, dtype, bytes) in [
        (
            "lower",
            vec![1, 1],
            DType::INT32,
            low.to_le_bytes().to_vec(),
        ),
        (
            "upper",
            vec![1, 1],
            DType::INT32,
            high.to_le_bytes().to_vec(),
        ),
        (
            "weights",
            vec![1, 4, 2],
            DType::FP32,
            (0..8).flat_map(|i| (i as f32).to_le_bytes()).collect(),
        ),
    ] {
        g.tensors
            .push(OwnedTensor::constant(name, shape, dtype, bytes));
        g.operators
            .push(OwnedOperator::new(K::Const, vec![], vec![name.into()]));
    }
    for (op, inputs, out) in [
        (K::Cast, vec!["x"], "cast"),
        (
            K::Maximum {
                nan_mode: NanPropagationMode::PROPAGATE,
            },
            vec!["cast", "lower"],
            "lo",
        ),
        (
            K::Minimum {
                nan_mode: NanPropagationMode::PROPAGATE,
            },
            vec!["lo", "upper"],
            "index",
        ),
        (K::Gather, vec!["weights", "index"], "y"),
    ] {
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.push("x".into());
    g.outputs.push("y".into());
    g.build(OPENVINO_TOSA_QUANTIZED_TARGET).unwrap()
}

#[test]
fn lookup_bounds_are_proven_from_integer_operations_not_fixture_values() {
    for (lo, hi, accepted) in [
        (0, 3, true),
        (1, 2, true),
        (6, 3, true), // the outer minimum still bounds every result
        (-1, 3, false),
        (-6, -1, false),
        (0, 4, false),
        (i32::MIN, i32::MAX, false),
    ] {
        let bytes = lookup(lo, hi);
        let model = parse(&bytes).unwrap();
        let analysis = model.analyze_for(OPENVINO_TOSA_QUANTIZED_TARGET).unwrap();
        assert_eq!(analysis.conditions().len(), 1);
        assert_eq!(
            analysis.proves_integer_index_bounds(&analysis.conditions()[0]),
            accepted
        );
        let result = lower_tosa(&bytes, OPENVINO_TOSA_QUANTIZED_TARGET);
        assert_eq!(result.is_ok(), accepted, "{lo}..={hi}: {:?}", result.err());
    }
}

/// Optional production-lowering inspection of the pinned eight-layer fixture.
/// No checkpoint is embedded in the crate or fetched by the test suite.
#[test]
fn inspect_pretrained_language_model_normalization() {
    let Ok(path) = std::env::var("VIRTIO_ACCEL_OPENVINO_TEST_LANGUAGE_MODEL") else {
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    for gpu in [false, true] {
        let lowered =
            lower_tosa_with_weights(&bytes, OPENVINO_TOSA_QUANTIZED_TARGET, !gpu, gpu).unwrap();
        let count = std::str::from_utf8(&lowered.xml)
            .unwrap()
            .matches("type=\"MVN\"")
            .count();
        assert_eq!(
            count, 17,
            "eight pre-attention norms, eight pre-MLP norms and the final norm"
        );
        eprintln!("TinyStories gpu={gpu}: fused_normalizations={count}");
        if let Ok(dir) = std::env::var("VIRTIO_ACCEL_OPENVINO_TEST_IR_DIR") {
            let dir = std::path::Path::new(&dir);
            std::fs::create_dir_all(dir).unwrap();
            let stem = if gpu {
                "language-model-GPU"
            } else {
                "language-model-CPU"
            };
            std::fs::write(dir.join(format!("{stem}.xml")), lowered.xml).unwrap();
            std::fs::write(dir.join(format!("{stem}.bin")), lowered.weights).unwrap();
        }
    }
}

#[test]
fn fp32_slice_uses_static_shape_parameters() {
    let mut g = OwnedGraph::new("slice");
    g.tensors
        .push(OwnedTensor::new("x", vec![1, 4], DType::FP32));
    g.tensors
        .push(OwnedTensor::new("y", vec![1, 2], DType::FP32));
    for (name, values) in [("start", vec![0, 1]), ("size", vec![1, 2])] {
        g.shapes.push(OwnedShape::new(name, values));
        g.operators
            .push(OwnedOperator::new(K::ConstShape, vec![], vec![name.into()]));
    }
    g.operators.push(OwnedOperator::new(
        K::Slice,
        vec!["x".into(), "start".into(), "size".into()],
        vec!["y".into()],
    ));
    g.inputs.push("x".into());
    g.outputs.push("y".into());
    let lowered = lower_tosa(
        &g.build(OPENVINO_TOSA_TARGET).unwrap(),
        OPENVINO_TOSA_TARGET,
    )
    .unwrap();
    assert!(
        std::str::from_utf8(&lowered.xml)
            .unwrap()
            .contains("type=\"Slice\"")
    );
}

pub(crate) fn normalization_graph(scale: f32, eps: f32, wrong_square: bool) -> Vec<u8> {
    let mut g = OwnedGraph::new("normalization");
    for (name, shape) in [
        ("x", vec![1, 2, 4]),
        ("sum", vec![1, 2, 1]),
        ("mean", vec![1, 2, 1]),
        ("centered", vec![1, 2, 4]),
        ("square", vec![1, 2, 4]),
        ("variance_sum", vec![1, 2, 1]),
        ("variance", vec![1, 2, 1]),
        ("eps_added", vec![1, 2, 1]),
        ("inverse", vec![1, 2, 1]),
        ("y", vec![1, 2, 4]),
    ] {
        g.tensors.push(OwnedTensor::new(name, shape, DType::FP32));
    }
    for (name, value) in [("scale", scale), ("epsilon", eps)] {
        g.tensors.push(OwnedTensor::constant(
            name,
            vec![1, 1, 1],
            DType::FP32,
            value.to_le_bytes().to_vec(),
        ));
        g.operators
            .push(OwnedOperator::new(K::Const, vec![], vec![name.into()]));
    }
    g.tensors.push(OwnedTensor::constant(
        "shift",
        vec![1],
        DType::INT8,
        vec![0],
    ));
    g.operators
        .push(OwnedOperator::new(K::Const, vec![], vec!["shift".into()]));
    for (op, inputs, out) in [
        (K::ReduceSum { axis: 2 }, vec!["x"], "sum"),
        (K::Mul, vec!["sum", "scale", "shift"], "mean"),
        (K::Sub, vec!["x", "mean"], "centered"),
        (
            K::Mul,
            vec![
                "centered",
                if wrong_square { "x" } else { "centered" },
                "shift",
            ],
            "square",
        ),
        (K::ReduceSum { axis: 2 }, vec!["square"], "variance_sum"),
        (K::Mul, vec!["variance_sum", "scale", "shift"], "variance"),
        (K::Add, vec!["variance", "epsilon"], "eps_added"),
        (K::Rsqrt, vec!["eps_added"], "inverse"),
        (K::Mul, vec!["centered", "inverse", "shift"], "y"),
    ] {
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.push("x".into());
    g.outputs.push("y".into());
    g.build(OPENVINO_TOSA_TARGET).unwrap()
}

#[test]
fn normalization_fusion_requires_matching_mean_variance_and_positive_epsilon() {
    for (scale, eps, wrong_square, fused) in [
        (0.25, 1e-5, false, true),
        (0.5, 1e-5, false, false),
        (0.25, 0., false, false),
        (0.25, 1e-5, true, false),
    ] {
        let model = lower_tosa(
            &normalization_graph(scale, eps, wrong_square),
            OPENVINO_TOSA_TARGET,
        )
        .unwrap();
        let xml = std::str::from_utf8(&model.xml).unwrap();
        assert_eq!(xml.contains("type=\"MVN\""), fused);
        if fused {
            assert!(xml.contains("eps_mode=\"inside_sqrt\""));
        }
    }
}

/// `x` through a softmax over `axis`, its maximum subtracted first when `shifted`, its sum taken
/// over `sum_axis`.
fn softmax_graph(axis: i32, sum_axis: i32, shifted: bool) -> Vec<u8> {
    let mut g = OwnedGraph::new("softmax");
    let over = |axis: i32| (0..3).map(move |i| if i == axis { 1 } else { [2, 3, 4][i as usize] });
    for (name, shape) in [
        ("x", vec![2, 3, 4]),
        ("max", over(axis).collect()),
        ("shifted", vec![2, 3, 4]),
        ("exp", vec![2, 3, 4]),
        ("sum", over(sum_axis).collect()),
        ("inverse", over(sum_axis).collect()),
        ("y", vec![2, 3, 4]),
    ] {
        if shifted || !matches!(name, "max" | "shifted") {
            g.tensors.push(OwnedTensor::new(name, shape, DType::FP32));
        }
    }
    g.tensors.push(OwnedTensor::constant(
        "shift",
        vec![1],
        DType::INT8,
        vec![0],
    ));
    g.operators
        .push(OwnedOperator::new(K::Const, vec![], vec!["shift".into()]));
    let nan_mode = virtio_accel_tosa::NanPropagationMode::PROPAGATE;
    let mut ops = vec![];
    if shifted {
        ops.push((K::ReduceMax { axis, nan_mode }, vec!["x"], "max"));
        ops.push((K::Sub, vec!["x", "max"], "shifted"));
    }
    ops.push((K::Exp, vec![if shifted { "shifted" } else { "x" }], "exp"));
    ops.push((K::ReduceSum { axis: sum_axis }, vec!["exp"], "sum"));
    ops.push((K::Reciprocal, vec!["sum"], "inverse"));
    ops.push((K::Mul, vec!["inverse", "exp", "shift"], "y"));
    for (op, inputs, out) in ops {
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.push("x".into());
    g.outputs.push("y".into());
    g.build(OPENVINO_TOSA_TARGET).unwrap()
}

#[test]
fn softmax_is_recognized_only_where_it_cannot_overflow() {
    for (axis, sum_axis, shifted, fused) in [
        (2, 2, true, true),
        (1, 1, true, true),
        (2, 1, true, false),
        (2, 2, false, false),
    ] {
        let model = crate::lower_document(
            &softmax_graph(axis, sum_axis, shifted),
            OPENVINO_TOSA_TARGET,
        )
        .unwrap();
        let xml = std::str::from_utf8(&model.xml).unwrap();
        assert_eq!(xml.contains("type=\"SoftMax\""), fused);
        assert!(!fused || xml.contains(&format!("axis=\"{axis}\"")));
    }
}

/// A GELU by `erf` or by tanh, its half and its cube's factor as given.
fn gelu_graph(erf: bool, half: f32, cube: f32) -> Vec<u8> {
    let mut g = OwnedGraph::new("gelu");
    let inner = if erf {
        core::f32::consts::FRAC_1_SQRT_2
    } else {
        (2.0 / core::f32::consts::PI).sqrt()
    };
    for (name, v) in [
        ("half", half),
        ("one", 1.0),
        ("inner", inner),
        ("cube", cube),
    ] {
        g.tensors.push(OwnedTensor::constant(
            name,
            vec![1, 1],
            DType::FP32,
            v.to_le_bytes().to_vec(),
        ));
        g.operators
            .push(OwnedOperator::new(K::Const, vec![], vec![name.into()]));
    }
    g.tensors.push(OwnedTensor::constant(
        "shift",
        vec![1],
        DType::INT8,
        vec![0],
    ));
    g.operators
        .push(OwnedOperator::new(K::Const, vec![], vec!["shift".into()]));
    let mut ops = if erf {
        vec![
            (K::Mul, vec!["x", "inner", "shift"], "scaled"),
            (K::Erf, vec!["scaled"], "bend"),
        ]
    } else {
        vec![
            (K::Mul, vec!["x", "x", "shift"], "square"),
            (K::Mul, vec!["cube", "square", "shift"], "small"),
            (K::Add, vec!["small", "one"], "more"),
            (K::Mul, vec!["more", "x", "shift"], "bent"),
            (K::Mul, vec!["bent", "inner", "shift"], "scaled"),
            (K::Tanh, vec!["scaled"], "bend"),
        ]
    };
    ops.push((K::Add, vec!["one", "bend"], "gate"));
    ops.push((K::Mul, vec!["x", "half", "shift"], "halved"));
    ops.push((K::Mul, vec!["gate", "halved", "shift"], "y"));
    g.tensors
        .push(OwnedTensor::new("x", vec![2, 4], DType::FP32));
    for (op, inputs, out) in ops {
        g.tensors
            .push(OwnedTensor::new(out, vec![2, 4], DType::FP32));
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.push("x".into());
    g.outputs.push("y".into());
    g.build(OPENVINO_TOSA_TARGET).unwrap()
}

#[test]
fn gelu_is_recognized_in_both_spellings_and_only_with_its_numbers() {
    for (erf, half, cube, mode) in [
        (true, 0.5, 0.044715, Some("ERF")),
        (false, 0.5, 0.044715, Some("TANH")),
        (true, 1.0, 0.044715, None),
        (false, 0.5, 0.05, None),
    ] {
        let model =
            crate::lower_document(&gelu_graph(erf, half, cube), OPENVINO_TOSA_TARGET).unwrap();
        let xml = std::str::from_utf8(&model.xml).unwrap();
        assert_eq!(xml.contains("type=\"Gelu\""), mode.is_some());
        assert!(mode.is_none_or(|m| xml.contains(&format!("approximation_mode=\"{m}\""))));
    }
}

/// `[heads, m, k]` by the transpose of `[heads, n, k]`.
#[test]
fn a_batched_product_keeps_its_heads_off_the_leading_dimension() {
    let mut g = OwnedGraph::new("heads");
    for (name, shape) in [
        ("q", vec![2, 3, 4]),
        ("k", vec![2, 5, 4]),
        ("turned", vec![2, 4, 5]),
        ("y", vec![2, 3, 5]),
    ] {
        g.tensors.push(OwnedTensor::new(name, shape, DType::FP32));
    }
    g.tensors.push(OwnedTensor::constant(
        "zero",
        vec![1],
        DType::FP32,
        vec![0; 4],
    ));
    g.operators
        .push(OwnedOperator::new(K::Const, vec![], vec!["zero".into()]));
    let perms = [0, 2, 1, 0, 0, 0];
    for (op, inputs, out) in [
        (K::Transpose { perms, rank: 3 }, vec!["k"], "turned"),
        (K::MatMul, vec!["q", "turned", "zero", "zero"], "y"),
    ] {
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.extend(["q".into(), "k".into()]);
    g.outputs.push("y".into());
    let bytes = g.build(OPENVINO_TOSA_TARGET).unwrap();
    let model = crate::lower_document(&bytes, OPENVINO_TOSA_TARGET).unwrap();
    let xml = std::str::from_utf8(&model.xml).unwrap();
    assert!(xml.contains("transpose_a=\"false\" transpose_b=\"true\""));
    assert!(xml.contains("<dim>1</dim><dim>2</dim><dim>3</dim><dim>5</dim>"));
}

/// `x`, rounded to FP8 and widened, by a slice of an FP8 port of weights, widened and scaled.
fn fp8_product_graph() -> Vec<u8> {
    let mut g = OwnedGraph::new("product");
    let e4m3 = DType::FP8E4M3;
    for (name, shape, dtype) in [
        ("x", vec![1, 2, 4], DType::FP32),
        ("w", vec![1, 8, 4], e4m3),
        ("narrow", vec![1, 2, 4], e4m3),
        ("rounded", vec![1, 2, 4], DType::FP32),
        ("part", vec![1, 4, 4], e4m3),
        ("wide", vec![1, 4, 4], DType::FP32),
        ("scaled", vec![1, 4, 4], DType::FP32),
        ("y", vec![1, 2, 4], DType::FP32),
    ] {
        g.tensors.push(OwnedTensor::new(name, shape, dtype));
    }
    for (name, shape, dtype, bytes) in [
        ("shift", vec![1], DType::INT8, vec![0]),
        ("zero", vec![1], DType::FP32, vec![0; 4]),
        (
            "scale",
            vec![1, 1, 1],
            DType::FP32,
            0.125f32.to_le_bytes().to_vec(),
        ),
    ] {
        g.tensors
            .push(OwnedTensor::constant(name, shape, dtype, bytes));
        g.operators
            .push(OwnedOperator::new(K::Const, vec![], vec![name.into()]));
    }
    for (name, values) in [("start", vec![0, 4, 0]), ("size", vec![1, 4, 4])] {
        g.shapes.push(OwnedShape::new(name, values));
        g.operators
            .push(OwnedOperator::new(K::ConstShape, vec![], vec![name.into()]));
    }
    for (op, inputs, out) in [
        (K::Cast, vec!["x"], "narrow"),
        (K::Cast, vec!["narrow"], "rounded"),
        (K::Slice, vec!["w", "start", "size"], "part"),
        (K::Cast, vec!["part"], "wide"),
        (K::Mul, vec!["wide", "scale", "shift"], "scaled"),
        (K::MatMul, vec!["rounded", "scaled", "zero", "zero"], "y"),
    ] {
        g.operators.push(OwnedOperator::new(
            op,
            inputs.into_iter().map(Into::into).collect(),
            vec![out.into()],
        ));
    }
    g.inputs.extend(["x".into(), "w".into()]);
    g.outputs.push("y".into());
    g.build(crate::OPENVINO_TOSA_FP8_TARGET).unwrap()
}

#[test]
fn fp8_stays_fp8_for_a_compiler_that_multiplies_in_it() {
    let graph = fp8_product_graph();
    let native = crate::lower_document_native_fp8(&graph).unwrap();
    let xml = std::str::from_utf8(&native.xml).unwrap();
    assert_eq!(xml.matches("type=\"FakeConvert\"").count(), 1);
    assert!(xml.contains("shape=\"1,8,4\" element_type=\"f8e4m3\""));
    assert!(!xml.contains("\"i8\"") && !xml.contains("precision=\"I8\""));
    // The general lowering carries the same graph's FP8 as bytes.
    let general = crate::lower_document(&graph, crate::OPENVINO_TOSA_FP8_TARGET).unwrap();
    let xml = std::str::from_utf8(&general.xml).unwrap();
    assert!(!xml.contains("FakeConvert") && xml.contains("element_type=\"i8\""));
}
