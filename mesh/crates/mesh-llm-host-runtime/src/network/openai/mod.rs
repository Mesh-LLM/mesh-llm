pub(crate) mod accept;
pub(crate) mod auto_route;
pub(crate) mod automatic;
mod automatic_retry;
pub(crate) mod client_nonce;
pub(crate) mod client_stream;
pub(crate) mod compaction_key;
mod context_budget;
mod exchange_admission;
mod forwarded_request;
pub(crate) mod ingress;
mod legacy_reasoning_budget;
mod managed_reacquire;
pub(crate) mod model_discovery;
pub(crate) mod model_names;
mod nested_inference;
mod parse_failure;
mod request_normalize;
pub(crate) mod request_parse;
pub(crate) mod response;
pub(crate) use response::ServedModelHeaders;
pub(crate) use response::endpoint_url;
#[cfg(test)]
pub(crate) use response::models_response;
pub(crate) use response::send_503;
pub(crate) mod response_adapter;
mod response_quality;
mod routing_rank;
pub(crate) mod routing_scope;
pub(crate) mod runtime_events;
pub(crate) mod specialist_routing;
pub(crate) mod transport;
mod trust_policy;
pub(crate) mod virtual_model;

pub(crate) mod workload_routing;

#[cfg(test)]
mod channel_admission_tests;
