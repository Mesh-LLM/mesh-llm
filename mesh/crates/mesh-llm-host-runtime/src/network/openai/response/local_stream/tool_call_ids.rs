use serde_json::Value;
use skippy_inference_api::{ChatCompletionChunk, ChatCompletionResponse};
use std::time::{SystemTime, UNIX_EPOCH};

fn synthetic_id_seed() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

fn synthetic_id_component(value: &str) -> String {
    let mut component = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            component.push(ch);
        } else if !component.ends_with('_') {
            component.push('_');
        }
    }
    component.trim_matches('_').to_string()
}

pub(super) struct TypedStreamToolCallNormalizer {
    seed: Option<String>,
    ids: Vec<(u64, String)>,
}

impl TypedStreamToolCallNormalizer {
    pub(super) fn new(stream_id: &str) -> Self {
        let component = synthetic_id_component(stream_id);
        Self {
            seed: (!component.is_empty()).then_some(component),
            ids: Vec::new(),
        }
    }

    fn seed(&mut self) -> &str {
        self.seed
            .get_or_insert_with(|| synthetic_id_seed().to_string())
            .as_str()
    }

    fn resolve_id(&mut self, index: u64, existing: Option<&str>) -> String {
        if let Some((_, stored)) = self.ids.iter().find(|(idx, _)| *idx == index) {
            return stored.clone();
        }
        let id = existing
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("call_mesh_{}_{}", self.seed(), index));
        self.ids.push((index, id.clone()));
        id
    }

    pub(super) fn normalize_chunk(&mut self, chunk: &mut ChatCompletionChunk) {
        for choice in &mut chunk.choices {
            let Some(Value::Array(tool_calls)) = choice.delta.tool_calls.as_mut() else {
                continue;
            };
            for (position, tool_call) in tool_calls.iter_mut().enumerate() {
                let Some(object) = tool_call.as_object_mut() else {
                    continue;
                };
                let index = object
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(position as u64);
                let existing = object.get("id").and_then(Value::as_str);
                let id = self.resolve_id(index, existing);
                object.insert("id".into(), Value::String(id));
            }
        }
    }
}

pub(super) fn normalize_unary_tool_call_ids(response: &mut ChatCompletionResponse) {
    let mut seed: Option<String> = None;
    for (choice_pos, choice) in response.choices.iter_mut().enumerate() {
        let Some(Value::Array(tool_calls)) = choice.message.tool_calls.as_mut() else {
            continue;
        };
        let seed_ref = seed.get_or_insert_with(|| {
            let component = synthetic_id_component(response.id.trim());
            if component.is_empty() {
                synthetic_id_seed().to_string()
            } else {
                component
            }
        });
        for (tool_pos, tool_call) in tool_calls.iter_mut().enumerate() {
            let Some(object) = tool_call.as_object_mut() else {
                continue;
            };
            let has_id = object
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|value| !value.is_empty());
            if !has_id {
                let id = format!("call_mesh_{seed_ref}_{choice_pos}_{tool_pos}");
                object.insert("id".into(), Value::String(id));
            }
        }
    }
}
