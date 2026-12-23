//! What `parent_exchange_id` and the `virtual_model` path add to the wire, and
//! what a plugin written before them still reads.

use super::*;

/// The channel message as a plugin built before `parent_exchange_id` reads it.
#[derive(serde::Deserialize)]
struct OlderEnvelope {
    exchange_id: String,
    dispatch_path: String,
    model: String,
    status: Option<u16>,
}

fn terminal(path: OpenAiExchangeDispatchPath) -> OpenAiExchangeEnvelope {
    OpenAiExchangeEnvelope::terminal("inner", path, "m", Some(200))
}

#[test]
fn an_older_plugin_reads_an_event_that_names_a_parent() {
    for path in [
        OpenAiExchangeDispatchPath::RawProxy,
        OpenAiExchangeDispatchPath::VirtualModel,
    ] {
        let event = terminal(path).with_parent_exchange_id(Some("outer"));
        let wire = serde_json::to_vec(&event).unwrap();
        let read: OlderEnvelope = serde_json::from_slice(&wire).unwrap();
        assert_eq!(read.exchange_id, "inner");
        assert_eq!(read.model, "m");
        assert_eq!(read.status, Some(200));
        assert!(["raw_proxy", "virtual_model"].contains(&read.dispatch_path.as_str()));
    }
}

#[test]
fn the_parent_is_the_only_key_it_adds_and_is_absent_without_one() {
    let path = OpenAiExchangeDispatchPath::RawProxy;
    let plain = serde_json::to_value(terminal(path)).unwrap();
    assert!(plain.get("parent_exchange_id").is_none());
    let none = serde_json::to_value(terminal(path).with_parent_exchange_id(None)).unwrap();
    assert_eq!(none, plain);

    let mut nested =
        serde_json::to_value(terminal(path).with_parent_exchange_id(Some("outer"))).unwrap();
    let added = nested.as_object_mut().unwrap().remove("parent_exchange_id");
    assert_eq!(added, Some("outer".into()));
    assert_eq!(nested, plain);
}

/// The channel name carries the contract version.
#[test]
fn the_contract_version_is_unchanged() {
    assert_eq!(OPENAI_EXCHANGE_CHANNEL, "openai.exchange.v1");
}
