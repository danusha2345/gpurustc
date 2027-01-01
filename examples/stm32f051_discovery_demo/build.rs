use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rustc-link-search={}", manifest_dir.display());
    println!("cargo:rerun-if-changed=link.x");
    let obj = manifest_dir.join("stm32f051_gpu_kernels.o");
    println!("cargo:rerun-if-changed={}", obj.display());
    if obj.exists() {
        println!("cargo:rustc-link-arg={}", obj.display());
    } else {
        panic!("Missing {} — compile src/gpu_kernels.rs with gpurustc --target thumbv6m first", obj.display());
    }
}
