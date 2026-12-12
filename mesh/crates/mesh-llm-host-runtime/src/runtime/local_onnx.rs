//! Run a Skippy ONNX bundle as a dedicated Mesh serving instance.
//!
//! Serving a task model needs the Skippy ONNX runtime, which is a large native
//! dependency. Builds that must not carry it (the language SDKs and lean
//! distribution packages) compile the `unavailable` implementation instead and
//! route task requests to peers that advertise the model.

#[cfg(feature = "onnx-task-runtime")]
mod serving;
#[cfg(not(feature = "onnx-task-runtime"))]
mod unavailable;

#[cfg(feature = "onnx-task-runtime")]
pub(super) use serving::{bundle, device_selection, is_cpu_execution, start};
#[cfg(not(feature = "onnx-task-runtime"))]
pub(super) use unavailable::{bundle, device_selection, is_cpu_execution, start};

#[cfg(feature = "onnx-task-runtime")]
pub(crate) use serving::{bundle_bytes, is_bundle_path};
#[cfg(not(feature = "onnx-task-runtime"))]
pub(crate) use unavailable::{bundle_bytes, is_bundle_path};
