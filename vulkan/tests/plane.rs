// SPDX-License-Identifier: AGPL-3.0-only
//! A shifted correction must never ground a disconnected aquifer.
use std::process::Command;

fn doubles(bytes: &mut Vec<u8>, values: &[f64]) {
    for value in values {
        bytes.extend(value.to_le_bytes());
    }
}

fn plane(floating: bool) -> Vec<u8> {
    // Two isolated pairs. Drain at the initial DEM on the first
    // cell, GHB on the second and optionally the last.
    let mut bytes = b"DWVK0006".to_vec();
    for v in [5u32, 1, 1] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend([1, 1, 0, 1, 1]);
    doubles(&mut bytes, &[10.; 5]);
    doubles(&mut bytes, &[0.75, 0., 0., 0., 0.]);
    doubles(&mut bytes, &[1., 1., 0., 1., 1.]);
    doubles(&mut bytes, &[1., 0., 0., 1., 0.]);
    doubles(&mut bytes, &[0.; 10]);
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0.; 4]);
    doubles(&mut bytes, &[10.; 4]);
    doubles(&mut bytes, &[0.08, 1., 50.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0.75, 0., 0., 0., 0.75, 0., 0., 0.]);
    doubles(&mut bytes, &[0.; 4]);
    doubles(&mut bytes, &[0., 1., 0., if floating { 0. } else { 1. }]);
    doubles(&mut bytes, &[10.; 4]);
    doubles(&mut bytes, &[0., 1., 1., 1., 1.]);
    doubles(&mut bytes, &[1., 10., 0., 0.]);
    doubles(&mut bytes, &[0.; 4]);
    bytes
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn shifted_drain_is_grounded_before_correction_and_at_endpoint() {
    for floating in [true, false] {
        let input =
            std::env::temp_dir().join(format!("dwvk-drain-{}-{floating}", std::process::id()));
        let heads = input.with_extension("head");
        std::fs::write(&input, plane(floating)).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_dw-vulkan"))
            .arg(&input)
            .arg(&heads)
            .args(["4", "1"])
            .output()
            .unwrap();
        std::fs::remove_file(input).unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        if floating {
            assert!(
                !result.status.success() && error.contains("solver guard [10."),
                "{error}"
            );
            assert!(!heads.exists());
            continue;
        }
        assert!(result.status.success(), "{error}");
        let log = String::from_utf8(result.stdout).unwrap();
        assert_eq!(log.matches("\"shift\":0.08,").count(), 2);
        let data = std::fs::read(&heads).unwrap();
        std::fs::remove_file(heads).unwrap();
        assert_eq!(data.len(), 32);
        for (&value, expected) in data.as_chunks::<8>().0.iter().zip([10.5, 10.25, 10., 10.]) {
            assert!((f64::from_le_bytes(value) - expected).abs() < 1e-10);
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn isolated_recharge_opens_the_drain_without_a_face_diagonal() {
    let mut bytes = b"DWVK0006".to_vec();
    for _ in 0..3 {
        bytes.extend(1u32.to_le_bytes());
    }
    bytes.push(1);
    doubles(&mut bytes, &[10., 1., 0., 0., 0., 0.]);
    bytes.extend(1u32.to_le_bytes());
    doubles(&mut bytes, &[0., 10., 0.08, 1., 50.]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    doubles(
        &mut bytes,
        &[1., 1., 0., 0., 0., 0., 1., 1., 10., 0., 0., 0.],
    );
    let path = std::env::temp_dir().join(format!("dwvk-isolated-{}", std::process::id()));
    let heads = path.with_extension("heads");
    std::fs::write(&path, bytes).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_dw-vulkan"))
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let data = std::fs::read(&heads).unwrap();
    std::fs::remove_file(heads).unwrap();
    assert_eq!(f64::from_le_bytes(data.try_into().unwrap()), 11.);
}
