fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_BLAS");
    if std::env::var_os("CARGO_FEATURE_BLAS").is_some() {
        let has_unversioned = [
            "/usr/lib/x86_64-linux-gnu/libblas.so",
            "/lib/x86_64-linux-gnu/libblas.so",
            "/usr/lib/libblas.so",
            "/usr/lib64/libblas.so",
        ]
        .iter()
        .any(|p| std::path::Path::new(p).exists());

        if has_unversioned {
            println!("cargo:rustc-link-lib=blas");
        } else if std::path::Path::new("/lib/x86_64-linux-gnu/libblas.so.3").exists()
            || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libblas.so.3").exists()
        {
            println!("cargo:rustc-link-lib=dylib:+verbatim=libblas.so.3");
        } else {
            println!("cargo:rustc-link-lib=blas");
        }
    }
}
