fn main() -> Result<(), Box<dyn std::error::Error>> {
    // protoc tizimga o'rnatilmaydi: protoc-bin-vendored paketidagi binar ishlatiladi
    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    // SAFETY: build skripti bitta oqimda ishlaydi
    unsafe { std::env::set_var("PROTOC", protoc) };
    println!("cargo:rerun-if-changed=proto");
    tonic_prost_build::configure()
        .build_client(true)
        .compile_protos(&["proto/ovoz/v1/speech.proto"], &["proto"])?;
    Ok(())
}
