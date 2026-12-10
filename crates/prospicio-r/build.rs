//! Sets `PROSPICIO_BUILD`, the build identity the library registers when it
//! loads (#1323); the rules are in `build_identity.rs`.

#[path = "build_identity.rs"]
mod build_identity;

fn main() {
    build_identity::emit();
}
