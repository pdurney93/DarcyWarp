// SPDX-License-Identifier: AGPL-3.0-only
//! Two cells suffice to switch DRN, cross a RIV bed and force rejection
//! of the first two line-search trials. Exercise both colours and replay.
use std::process::Command;

fn doubles(bytes: &mut Vec<u8>, values: &[f64]) {
    for &v in values {
        bytes.extend(v.to_le_bytes());
    }
}

fn fixture(bad_offset: bool, reverse: bool) -> Vec<u8> {
    let mut bytes = b"DWVK0002".to_vec();
    for v in [2u32, 1, 1] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(if reverse { [2, 1] } else { [1, 2] });
    doubles(
        &mut bytes,
        &[0., 0., 0., 0., 1., 1., 1., 0., 0., 0., 0., 0.],
    );
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    // Steady. h + 99 max(h - 1, 0) = 4.
    doubles(
        &mut bytes,
        &[
            4.,
            4.,
            0.,
            0.,
            0.,
            0.,
            if bad_offset { 0.5 } else { 1. },
            99.,
            1.,
            0.,
            0.,
            0.,
        ],
    );
    bytes.extend(1u32.to_le_bytes());
    // Transient. 2(h-1) + 2(h-1.03) + 4(max(h,0.5)-1.5) = -7.
    doubles(
        &mut bytes,
        &[-7., 7., 2., 1., 1., 0., 1., 4., 1.5, 0.5, 1., 1.],
    );
    bytes
}

fn run(bad_offset: bool, reverse: bool) -> std::process::Output {
    let path = std::env::temp_dir().join(format!(
        "dwvk-{}-{bad_offset}-{reverse}",
        std::process::id()
    ));
    let output = path.with_extension("heads");
    std::fs::write(&path, fixture(bad_offset, reverse)).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_dw-vulkan"))
        .arg(&path)
        .arg(&output)
        .args(["4", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    if result.status.success() {
        let heads = std::fs::read(&output).unwrap();
        std::fs::remove_file(output).unwrap();
        assert_eq!(heads.len(), 16);
        for (b, expected) in heads.as_chunks::<8>().0.iter().zip([1.03, 0.265]) {
            assert!((f64::from_le_bytes(*b) - expected).abs() < 1e-12);
        }
    }
    result
}

#[test]
fn malformed_schedule_fails_before_device_creation() {
    let result = run(true, false);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("CSR offset"));
}

#[test]
#[ignore = "requires a Vulkan device with shaderFloat64"]
fn drain_backtracking_then_storage_and_river_bed() {
    for reverse in [false, true] {
        let result = run(false, reverse);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = String::from_utf8(result.stdout).unwrap();
        assert_eq!(log.matches("\"backtracks\":2").count(), 2);
        assert_eq!(log.matches("\"step\":1").count(), 2);
    }
}
