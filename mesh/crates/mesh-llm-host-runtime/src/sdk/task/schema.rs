//! The JSON Schema subset a typed decision request can express.
//!
//! A decision model answers one question at a time, so a decision schema is a
//! tree of leaves: a boolean predicate, a closed set of string (or numeric)
//! choices, or a bounded number. [`compile`] turns that tree into the leaf
//! questions a provider is asked; [`validate`] checks an answer against the
//! same schema before it reaches the caller.
//!
//! Every other schema keyword is either enforced by [`validate`] or ignored as
//! an annotation. A schema this subset cannot ask is rejected before any work
//! starts, naming the keyword that made it inexpressible.

use serde_json::{Map, Value};

/// The largest number of levels a bounded numeric answer may have.
const MAX_SCORE_LEVELS: i64 = 100;

/// The JSON type of a closed set of choice values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ChoiceValues {
    String,
    Number,
    Boolean,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LeafKind {
    Boolean,
    Choice {
        values: Vec<String>,
        value_type: ChoiceValues,
    },
    Number {
        min: Option<f64>,
        max: Option<f64>,
        integer: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Leaf {
    /// Dotted path from the schema root; empty for a root-level leaf.
    pub pointer: String,
    pub description: Option<String>,
    pub kind: LeafKind,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CompiledSchema {
    pub leaves: Vec<Leaf>,
}

/// Turn a decision schema into the leaves a provider is asked about.
pub(crate) fn compile(schema: &Value) -> Result<CompiledSchema, String> {
    let mut leaves = Vec::new();
    compile_node(schema, "", &mut leaves)?;
    if leaves.is_empty() {
        return Err("schema describes no answerable property".to_string());
    }
    Ok(CompiledSchema { leaves })
}

fn compile_node(schema: &Value, pointer: &str, leaves: &mut Vec<Leaf>) -> Result<(), String> {
    let Some(object) = schema.as_object() else {
        return Err("a schema node must be a JSON object".to_string());
    };
    if let Some(reference) = object.get("$ref") {
        return Err(format!(
            "$ref is not supported (found {reference}); inline the referenced schema"
        ));
    }
    let ty = schema_type(object)?;
    let is_object =
        ty.as_deref() == Some("object") || (ty.is_none() && object.contains_key("properties"));
    if is_object {
        let properties = object
            .get("properties")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("object schema {} has no properties", display(pointer)))?;
        if properties.is_empty() {
            return Err(format!(
                "object schema {} has no properties",
                display(pointer)
            ));
        }
        for (name, subschema) in properties {
            compile_node(subschema, &join(pointer, name), leaves)?;
        }
        return Ok(());
    }
    leaves.push(compile_leaf(object, pointer, ty)?);
    Ok(())
}

fn compile_leaf(
    object: &Map<String, Value>,
    pointer: &str,
    ty: Option<String>,
) -> Result<Leaf, String> {
    let description = object
        .get("description")
        .and_then(Value::as_str)
        .map(str::to_string);
    let type_name = ty.as_deref();
    let kind = if has_choices(object) {
        let (values, value_type) = choice_values(object, pointer, type_name)?;
        LeafKind::Choice { values, value_type }
    } else {
        match type_name {
            Some("boolean") => LeafKind::Boolean,
            Some("integer") | Some("number") => {
                let integer = type_name == Some("integer");
                let min = bound(object, "minimum")?;
                let max = bound(object, "maximum")?;
                let (Some(min), Some(max)) = (min, max) else {
                    return Err(format!(
                        "{} needs both `minimum` and `maximum` so it can be answered as levels",
                        display(pointer)
                    ));
                };
                if !integer {
                    return Err(format!(
                        "{} is a fractional number; a decision asks integer levels — use \"integer\" with bounds, or `enum`",
                        display(pointer)
                    ));
                }
                if min > max {
                    return Err(format!("{} has minimum above maximum", display(pointer)));
                }
                if max - min + 1.0 > MAX_SCORE_LEVELS as f64 {
                    return Err(format!(
                        "{} spans more than {MAX_SCORE_LEVELS} levels; enumerate its values with `enum`",
                        display(pointer)
                    ));
                }
                LeafKind::Number {
                    min: Some(min),
                    max: Some(max),
                    integer,
                }
            }
            Some("string") => {
                return Err(format!(
                    "{} is free text; a decision answers closed values only — add `enum` or `oneOf` with `const`",
                    display(pointer)
                ));
            }
            Some(other) => {
                return Err(format!("{} has unsupported type {other}", display(pointer)));
            }
            None => {
                return Err(format!(
                    "{} needs a `type` (or an `enum` of values)",
                    display(pointer)
                ));
            }
        }
    };
    Ok(Leaf {
        pointer: pointer.to_string(),
        description,
        kind,
    })
}

fn schema_type(object: &Map<String, Value>) -> Result<Option<String>, String> {
    match object.get("type") {
        None => Ok(None),
        Some(Value::String(ty)) => Ok(Some(ty.clone())),
        Some(Value::Array(types)) if types.len() == 1 => types
            .first()
            .and_then(Value::as_str)
            .map(|ty| Some(ty.to_string()))
            .ok_or_else(|| "type must contain a string".to_string()),
        Some(_) => Err("`type` must be a single type name".to_string()),
    }
}

fn has_choices(object: &Map<String, Value>) -> bool {
    object.contains_key("enum") || object.contains_key("oneOf") || object.contains_key("const")
}

/// The closed values a choice leaf accepts, stringified for the provider.
fn choice_values(
    object: &Map<String, Value>,
    pointer: &str,
    ty: Option<&str>,
) -> Result<(Vec<String>, ChoiceValues), String> {
    let mut values = Vec::new();
    if let Some(constant) = object.get("const") {
        values.push(constant.clone());
    }
    if let Some(list) = object.get("enum") {
        values.extend(
            list.as_array()
                .ok_or_else(|| format!("{} has a non-array enum", display(pointer)))?
                .iter()
                .cloned(),
        );
    }
    if let Some(list) = object.get("oneOf") {
        for alternative in list
            .as_array()
            .ok_or_else(|| format!("{} has a non-array oneOf", display(pointer)))?
        {
            let constant = alternative
                .get("const")
                .ok_or_else(|| {
                    format!(
                        "{} has a oneOf alternative without `const`; only constant alternatives can be asked",
                        display(pointer)
                    )
                })?
                .clone();
            values.push(constant);
        }
    }
    if values.is_empty() {
        return Err(format!("{} has no choice values", display(pointer)));
    }
    let inferred = match values.first() {
        Some(Value::String(_)) => ChoiceValues::String,
        Some(Value::Bool(_)) => ChoiceValues::Boolean,
        Some(Value::Number(_)) => ChoiceValues::Number,
        _ => {
            return Err(format!(
                "{} choices must be strings, numbers, or booleans",
                display(pointer)
            ));
        }
    };
    let expected = match ty {
        Some("string") => ChoiceValues::String,
        Some("boolean") => ChoiceValues::Boolean,
        Some("integer") | Some("number") => ChoiceValues::Number,
        Some(other) => {
            return Err(format!("{} has unsupported type {other}", display(pointer)));
        }
        None => inferred,
    };
    let mut rendered = Vec::with_capacity(values.len());
    for value in values {
        let literal = match (&value, expected) {
            (Value::String(text), ChoiceValues::String) => text.clone(),
            (Value::Number(number), ChoiceValues::Number) => number.to_string(),
            (Value::Bool(value), ChoiceValues::Boolean) => value.to_string(),
            _ => {
                return Err(format!(
                    "{} mixes value types with its `type`",
                    display(pointer)
                ));
            }
        };
        if rendered.contains(&literal) {
            return Err(format!(
                "{} repeats the choice value {literal:?}",
                display(pointer)
            ));
        }
        rendered.push(literal);
    }
    Ok((rendered, expected))
}

fn bound(object: &Map<String, Value>, key: &str) -> Result<Option<f64>, String> {
    match object.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a number")),
    }
}

fn join(pointer: &str, name: &str) -> String {
    if pointer.is_empty() {
        name.to_string()
    } else {
        format!("{pointer}.{name}")
    }
}

fn display(pointer: &str) -> String {
    if pointer.is_empty() {
        "the root schema".to_string()
    } else {
        format!("schema property {pointer:?}")
    }
}

/// Check one value against the schema, including the leaves `compile` asks.
pub(crate) fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    validate_at(schema, value, "")
}

fn validate_at(schema: &Value, value: &Value, pointer: &str) -> Result<(), String> {
    match schema {
        Value::Bool(true) => Ok(()),
        Value::Bool(false) => Err(format!("{} rejects every value", display(pointer))),
        Value::Object(object) => validate_object_schema(object, value, pointer),
        _ => Err(format!("{} is not a schema object", display(pointer))),
    }
}

fn validate_object_schema(
    schema: &Map<String, Value>,
    value: &Value,
    pointer: &str,
) -> Result<(), String> {
    if let Some(constant) = schema.get("const")
        && constant != value
    {
        return Err(format!("{} must equal {constant}", display(pointer)));
    }
    if let Some(list) = schema.get("enum")
        && !list.as_array().is_some_and(|list| list.contains(value))
    {
        return Err(format!(
            "{} is not one of the schema's enum values",
            display(pointer)
        ));
    }
    for keyword in ["allOf", "anyOf", "oneOf"] {
        if let Some(list) = schema.get(keyword) {
            let list = list
                .as_array()
                .ok_or_else(|| format!("`{keyword}` must be an array"))?;
            let matches = list
                .iter()
                .filter(|alternative| validate_at(alternative, value, pointer).is_ok())
                .count();
            let ok = match keyword {
                "allOf" => matches == list.len(),
                "anyOf" => matches >= 1,
                _ => matches == 1,
            };
            if !ok {
                return Err(format!("{} does not satisfy {keyword}", display(pointer)));
            }
        }
    }
    if let Some(ty) = schema.get("type") {
        let types: Vec<&str> = match ty {
            Value::String(ty) => vec![ty.as_str()],
            Value::Array(types) => types.iter().filter_map(Value::as_str).collect::<Vec<_>>(),
            _ => return Err(format!("`type` in {} is not a type name", display(pointer))),
        };
        if !types.iter().any(|ty| type_matches(ty, value)) {
            return Err(format!(
                "{} must be {}",
                display(pointer),
                types.join(" or ")
            ));
        }
    }
    match value {
        Value::Object(map) => validate_map(schema, map, pointer),
        Value::Array(items) => validate_items(schema, items, pointer),
        Value::String(text) => validate_string(schema, text, pointer),
        Value::Number(number) => validate_number(schema, number.as_f64(), pointer),
        _ => Ok(()),
    }
}

fn type_matches(ty: &str, value: &Value) -> bool {
    match ty {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        _ => false,
    }
}

fn validate_map(
    schema: &Map<String, Value>,
    map: &Map<String, Value>,
    pointer: &str,
) -> Result<(), String> {
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            if !map.contains_key(name) {
                return Err(format!(
                    "{} is missing the required property {name:?}",
                    display(pointer)
                ));
            }
        }
    }
    let properties = schema.get("properties").and_then(Value::as_object);
    for (name, value) in map {
        if let Some(subschema) = properties.and_then(|properties| properties.get(name)) {
            validate_at(subschema, value, &join(pointer, name))?;
            continue;
        }
        match schema.get("additionalProperties") {
            Some(Value::Bool(false)) => {
                return Err(format!(
                    "{} has the unexpected property {name:?}",
                    display(pointer)
                ));
            }
            Some(additional @ Value::Object(_)) => {
                validate_at(additional, value, &join(pointer, name))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_items(
    schema: &Map<String, Value>,
    items: &[Value],
    pointer: &str,
) -> Result<(), String> {
    if let Some(min) = schema.get("minItems").and_then(Value::as_u64)
        && (items.len() as u64) < min
    {
        return Err(format!("{} needs at least {min} items", display(pointer)));
    }
    if let Some(max) = schema.get("maxItems").and_then(Value::as_u64)
        && items.len() as u64 > max
    {
        return Err(format!("{} accepts at most {max} items", display(pointer)));
    }
    if let Some(items_schema) = schema.get("items") {
        for (index, item) in items.iter().enumerate() {
            validate_at(items_schema, item, &join(pointer, &index.to_string()))?;
        }
    }
    Ok(())
}

fn validate_string(schema: &Map<String, Value>, text: &str, pointer: &str) -> Result<(), String> {
    let length = text.chars().count() as u64;
    if let Some(min) = schema.get("minLength").and_then(Value::as_u64)
        && length < min
    {
        return Err(format!(
            "{} needs at least {min} characters",
            display(pointer)
        ));
    }
    if let Some(max) = schema.get("maxLength").and_then(Value::as_u64)
        && length > max
    {
        return Err(format!(
            "{} accepts at most {max} characters",
            display(pointer)
        ));
    }
    Ok(())
}

fn validate_number(
    schema: &Map<String, Value>,
    number: Option<f64>,
    pointer: &str,
) -> Result<(), String> {
    let Some(number) = number else {
        return Err(format!("{} must be a finite number", display(pointer)));
    };
    if let Some(minimum) = schema.get("minimum").and_then(Value::as_f64)
        && number < minimum
    {
        return Err(format!("{} must be at least {minimum}", display(pointer)));
    }
    if let Some(maximum) = schema.get("maximum").and_then(Value::as_f64)
        && number > maximum
    {
        return Err(format!("{} must be at most {maximum}", display(pointer)));
    }
    if let Some(minimum) = schema.get("exclusiveMinimum").and_then(Value::as_f64)
        && number <= minimum
    {
        return Err(format!(
            "{} must be greater than {minimum}",
            display(pointer)
        ));
    }
    if let Some(maximum) = schema.get("exclusiveMaximum").and_then(Value::as_f64)
        && number >= maximum
    {
        return Err(format!("{} must be less than {maximum}", display(pointer)));
    }
    if schema.get("type").and_then(Value::as_str) == Some("integer") && number.fract() != 0.0 {
        return Err(format!("{} must be an integer", display(pointer)));
    }
    Ok(())
}
