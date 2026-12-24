//! Tells a node that lost its GPU from one that lacks GPU memory.
//!
//! A driver update restarts an NVIDIA card. The CUDA context a running node
//! opened before then gets no memory any more: every load fails as "out of
//! memory", while the card has room and other programs can use it. Only a new
//! process gets the card back, which nothing in that error says.

use skippy_runtime::BackendDevice;

/// What ggml logs when a CUDA card refuses an allocation.
const CUDA_ALLOCATION_REFUSED: &str = "cudaMalloc failed";

const MIB: u64 = 1024 * 1024;

/// Adds the likely cause to a load a CUDA card refused while it reports no free
/// memory at all. The refusal itself stays in the error.
pub(super) fn explain(error: anyhow::Error) -> anyhow::Error {
    explain_with(error, || {
        skippy_runtime::backend_devices().unwrap_or_default()
    })
}

fn explain_with(
    error: anyhow::Error,
    devices: impl FnOnce() -> Vec<BackendDevice>,
) -> anyhow::Error {
    if !format!("{error:#}").contains(CUDA_ALLOCATION_REFUSED) {
        return error;
    }
    let Some(device) = devices().into_iter().find(reports_no_free_memory) else {
        return error;
    };
    // A card that other programs fill to the last MiB reads the same.
    error.context(format!(
        "{} reports no free memory at all: unless other programs fill it, the connection to the \
         GPU was lost, for example after a driver update, and the node must be restarted",
        device.name
    ))
}

fn reports_no_free_memory(device: &BackendDevice) -> bool {
    device.name.starts_with("CUDA") && device.memory_free < MIB
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(name: &str, free_mib: u64) -> BackendDevice {
        BackendDevice {
            name: name.into(),
            description: None,
            device_id: None,
            memory_free: free_mib * MIB,
            memory_total: 12_282 * MIB,
            device_type: skippy_runtime::BackendDeviceType::Gpu,
            caps: 0,
        }
    }

    /// The refusal of a node whose card had restarted under it.
    fn refused() -> anyhow::Error {
        anyhow::anyhow!(
            "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1407.73 MiB on device 0: \
             cudaMalloc failed: out of memory"
        )
        .context(skippy_runtime::NativeError {
            status: skippy_runtime::Status::ModelError,
            message: "failed to load llama model".into(),
        })
        .context("load Skippy runtime for model org/model")
    }

    #[test]
    fn a_card_that_reports_no_free_memory_is_named_with_what_to_do() {
        let error = explain_with(refused(), || vec![device("CUDA0", 0)]);
        let text = format!("{error:#}");
        assert!(text.starts_with("CUDA0 reports no free memory"), "{text}");
        assert!(text.contains("the node must be restarted"), "{text}");
        assert!(text.contains("cudaMalloc failed: out of memory"), "{text}");
        assert!(skippy_runtime::NativeError::find(&error).is_some());
    }

    #[test]
    fn other_failures_keep_their_own_text() {
        let before = format!("{:#}", refused());
        // A model too large for what is left, and a card CUDA does not drive.
        for devices in [
            vec![device("CUDA0", 900)],
            vec![device("Vulkan0", 0), device("CUDA0", 11_056)],
            vec![],
        ] {
            let error = explain_with(refused(), || devices);
            assert_eq!(format!("{error:#}"), before);
        }
        let error = explain_with(anyhow::anyhow!("no such file"), || {
            panic!("the devices do not matter here")
        });
        assert_eq!(format!("{error:#}"), "no such file");
    }
}
