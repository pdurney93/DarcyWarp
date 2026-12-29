// SPDX-License-Identifier: AGPL-3.0-only
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut list = String::new();
    for (group, kernels) in [
        (
            "multigrid",
            "stage diagonal aggregate initialize relax restrict_grid prolong residual gather coarse factor_lines solve_lines solve_triplet restrict_lines",
        ),
        ("vector", "physical jacobian verify project combine metrics seed seed_norm"),
        ("scalar", "rotate backsolve correction trial gradient check_gradient"),
    ] {
        for name in kernels.split_whitespace() {
            for mode in if group == "vector" {
                &["shared", "shuffle", "lanes", "tree"][..]
            } else {
                &[""][..]
            } {
                // Only shaders that access live preconditioned vectors
                // need a storage variant. The trial always backs up FP64
                // heads in the dead Z allocation.
                let widths: &[u32] = match name {
                    "initialize" | "relax" | "coarse" | "residual" | "restrict_grid"
                    | "solve_lines" | "solve_triplet" | "restrict_lines" | "prolong" | "jacobian" | "correction" => &[32, 64],
                    _ => &[0],
                };
                for &width in widths {
                    let variants = match name {
                        "stage" | "physical" | "jacobian" | "verify" => &[false, true][..],
                        _ => &[false][..],
                    };
                    for &convertible in variants {
                        compile(&out, group, name, mode, width, convertible);
                        let id = format!("{name}{mode}");
                        let file = format!("/{id}{width}{convertible}.spv");
                        list.push_str(&format!(
                            r#"("{name}","{mode}",{width},{convertible},include_bytes!(concat!(env!("OUT_DIR"),"{file}"))),"#
                        ));
                    }
                }
            }
        }
    }
    std::fs::write(
        out.join("shaders.rs"),
        format!("const SHADERS:&[(&str,&str,u32,bool,&[u8])]=&[{list}];"),
    )
    .unwrap();
}

fn compile(
    out: &std::path::Path,
    group: &str,
    name: &str,
    mode: &str,
    width: u32,
    convertible: bool,
) {
    let id = format!("{name}{mode}{width}{convertible}");
    let file = out.join(format!("{id}.spv"));
    let output = Command::new("glslangValidator")
        .args(["--target-env", "vulkan1.1", "-V", "-Ishaders"])
        .arg(format!("-D{}=1", name.to_uppercase()))
        .arg(format!("-DMODE_{}=1", mode.to_uppercase()))
        .arg(format!("-DZ_WIDTH={width}"))
        .arg(format!("-DCONVERTIBLE={}", u8::from(convertible)))
        .arg(format!("shaders/{group}.comp"))
        .arg("-o")
        .arg(&file)
        .output()
        .expect("install glslangValidator");
    assert!(
        output.status.success(),
        "{} {} {}",
        name,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(file)
        .status()
        .expect("install SPIR-V Tools");
    assert!(status.success());
}
