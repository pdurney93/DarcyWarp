// SPDX-License-Identifier: AGPL-3.0-only
//! One free cell has h=10+4/2=12. Equal half resistances of 1/4 give
//! dc/d(log K_free)=1. The second pair has zero forcing in both directions.
use std::process::Command;

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn harmonic_boundary_and_zero_repeat() {
    let path = std::env::temp_dir().join(format!("dw-derive-{}", std::process::id()));
    let heads = path.with_extension("heads");
    let mut data = b"DWVK0004".to_vec();
    for v in [2u32, 1, 1] {
        data.extend(v.to_le_bytes());
    }
    data.extend([1, 2]);
    for v in [10.0f64, 10., 4., 0., 2., 2., 2., 0., 0., 0., 0., 0.] {
        data.extend(v.to_le_bytes());
    }
    data.extend(2u32.to_le_bytes());
    for v in [0.25f64, 0.25, 0.25, 1., 0.5, 11., 2., 0., 0., 0., 0.] {
        data.extend(v.to_le_bytes());
    }
    std::fs::write(&path, data).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_dw-vulkan"))
        .arg(&path)
        .arg(&heads)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&heads).unwrap();
    std::fs::remove_file(&heads).unwrap();
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(f64::from_le_bytes)
        .collect();
    assert_eq!(values, [12., -0.75, 2., -4., 0., 0., 0.]);
    let log = String::from_utf8(output.stdout).unwrap();
    assert_eq!(log.matches("\"loss\":2,").count(), 2);
    assert_eq!(log.matches("\"iterations\":0,").count(), 4);
}
