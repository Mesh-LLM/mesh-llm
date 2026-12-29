// napi registration glue requires generated unsafe code; handwritten unsafe remains denied.
#![deny(unsafe_code)]

#[cfg(feature = "embedded-runtime")]
pub mod embedded;

#[cfg(all(feature = "client-only", not(feature = "embedded-runtime")))]
pub mod client;

#[cfg(not(any(feature = "embedded-runtime", feature = "client-only")))]
compile_error!("select an addon profile: embedded-runtime or client-only");
