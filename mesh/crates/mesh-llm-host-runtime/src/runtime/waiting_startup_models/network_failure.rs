//! Tells a failure of the network from one that would come back every time.

use crate::models::resolve::UnreadCatalog;
use hf_hub::HFError;

/// Whether a model could not be fetched because Hugging Face was unreachable, cut
/// the transfer or was overloaded, or because no catalog could be read to look up
/// its name.
///
/// Only typed errors count. A failure that arrives as text, such as one from Xet
/// or from a model source plugin, is taken as final, and so is anything that
/// fails while the user asked for offline mode.
pub(in crate::runtime) fn is_network_failure(error: &anyhow::Error) -> bool {
    !crate::models::download_policy::is_offline_mode()
        && error
            .chain()
            .any(|cause| cause.is::<UnreadCatalog>() || is_hub_failure(cause))
}

fn is_hub_failure(cause: &(dyn std::error::Error + 'static)) -> bool {
    match cause.downcast_ref::<HFError>() {
        Some(HFError::Request { source, .. }) => is_transport_failure(source),
        Some(HFError::Http { context }) => {
            matches!(context.status.as_u16(), 500 | 502 | 503 | 504)
        }
        Some(HFError::RateLimited { .. }) => true,
        _ => false,
    }
}

fn is_transport_failure(error: &reqwest::Error) -> bool {
    error.is_connect()
        || error.is_timeout()
        || error.is_request()
        || error.is_body()
        // `reqwest` reports a body that was cut and one that is no JSON the same way.
        || (error.is_decode() && !is_invalid_json(error))
}

fn is_invalid_json(error: &reqwest::Error) -> bool {
    let mut cause = std::error::Error::source(error);
    while let Some(error) = cause {
        if error.is::<serde_json::Error>() {
            return true;
        }
        cause = error.source();
    }
    false
}
