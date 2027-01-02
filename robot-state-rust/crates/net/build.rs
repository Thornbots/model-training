fn main() {
    let lib = std::env::var("DEP_TCH_LIBTORCH_LIB").expect("torch-sys names its library folder");
    let inc = std::path::Path::new(&lib).join("../include");
    println!("cargo:rerun-if-changed=src/shim.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .warnings(false)
        .include(&inc)
        .include(inc.join("torch/csrc/api/include"))
        .file("src/shim.cpp")
        .compile("netshim");
}
