use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let obj = manifest_dir.join("gpu_kernels.o");
    println!("cargo:rustc-link-arg={}", obj.display());
    println!("cargo:rerun-if-changed={}", obj.display());
    let fpu_obj = manifest_dir.join("w21_fpu_kernel.o");
    println!("cargo:rustc-link-arg={}", fpu_obj.display());
    println!("cargo:rerun-if-changed={}", fpu_obj.display());
}
