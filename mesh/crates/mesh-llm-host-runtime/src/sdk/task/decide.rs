//! Ask a decision model to answer a schema, and check that it did.
//!
//! A provider answers one question at a time, so each leaf becomes one
//! question: a boolean leaf is a predicate, a closed set of values is a
//! choice, and a bounded integer is a score. The answers are assembled back
//! into one JSON value, which must still conform to the caller's schema.

use super::schema::{self, ChoiceValues, Leaf, LeafKind};
use super::{TaskError, TaskResponse, schema_violation};
use anyhow::Result;
use serde_json::{Map, Number, Value};
use skippy_inference_api::{
    InferenceBackend, InferenceErrorKind, InferenceRequestContext, SystemOneAnswer, SystemOneJson,
    SystemOneQuestion, SystemOneRequest,
};
use std::collections::BTreeMap;

/// One decision request, before it is asked.
pub(crate) struct Decision<'a> {
    pub model: &'a str,
    pub input: &'a str,
    pub schema: &'a Value,
    pub steps: Option<u8>,
    pub samples: Option<u8>,
    pub think: Option<u32>,
}

impl Decision<'_> {
    pub(crate) async fn run(
        self,
        backend: &dyn InferenceBackend,
        context: InferenceRequestContext,
    ) -> Result<TaskResponse> {
        let compiled = schema::compile(self.schema).map_err(|error| {
            TaskError::invalid_request(format!("decide schema: {error}")).for_model(self.model)
        })?;
        let (questions, levels) = questions(&compiled.leaves);
        let request = SystemOneRequest {
            state: SystemOneJson::from(self.input),
            model: self.model.to_string(),
            questions,
            images: None,
            steps: self.steps,
            samples: self.samples,
            think: self.think,
            sequential: None,
        };
        if context.is_cancelled() {
            return Err(TaskError::cancelled().for_model(self.model).into());
        }
        let response = backend
            .system_one_with_context(request, context.clone())
            .await;
        if context.is_cancelled() {
            return Err(TaskError::cancelled().for_model(self.model).into());
        }
        let response = response.map_err(|error| {
            let failure = match error.kind() {
                InferenceErrorKind::Cancelled => TaskError::cancelled(),
                _ => TaskError::backend(error.to_string()),
            };
            failure.for_model(self.model)
        })?;
        let answer = Answers::collect(&compiled.leaves, &levels, &response)
            .map_err(|error| TaskError::from_anyhow(error).for_model(self.model))?;
        schema::validate(self.schema, &answer.value).map_err(|error| {
            TaskError::from_anyhow(schema_violation(format!(
                "decision model answered outside the request's schema: {error}"
            )))
            .for_model(self.model)
        })?;
        Ok(TaskResponse::Decide {
            value: answer.value,
            confidence: answer.confidence,
            probabilities: answer.probabilities,
        })
    }
}

/// One answer per leaf, assembled into the schema's shape.
struct Answers {
    value: Value,
    confidence: Option<f32>,
    probabilities: BTreeMap<String, f32>,
}

impl Answers {
    fn collect(
        leaves: &[Leaf],
        levels: &[Vec<String>],
        response: &skippy_inference_api::SystemOneResponse,
    ) -> Result<Self> {
        let mut root = Map::new();
        let mut scalar = None;
        let mut confidence: Option<f32> = None;
        let mut probabilities = BTreeMap::new();
        for (index, leaf) in leaves.iter().enumerate() {
            let key = format!("question_{index}");
            let answer = response.answers.get(&key).ok_or_else(|| {
                TaskError::backend(format!("decision backend omitted answer {key:?}"))
            })?;
            let leaf_levels = levels.get(index).map(Vec::as_slice).unwrap_or_default();
            let (value, probability, leaf_confidence) =
                resolve(&key, &leaf.kind, leaf_levels, answer)?;
            confidence = Some(match confidence {
                Some(current) => current.min(leaf_confidence),
                None => leaf_confidence,
            });
            if leaf.pointer.is_empty() {
                scalar = Some(value);
                continue;
            }
            set_pointer(&mut root, &leaf.pointer, value).map_err(|error| {
                TaskError::backend(format!("assemble decision answer: {error}"))
            })?;
            probabilities.insert(leaf.pointer.clone(), probability);
        }
        Ok(Self {
            value: scalar.unwrap_or(Value::Object(root)),
            confidence,
            probabilities,
        })
    }
}

/// The chosen value, its probability, and how certain the provider is.
fn resolve(
    key: &str,
    kind: &LeafKind,
    levels: &[String],
    answer: &SystemOneAnswer,
) -> Result<(Value, f32, f32)> {
    match (kind, answer) {
        (LeafKind::Boolean, SystemOneAnswer::Noul { noul }) => {
            if !noul.is_finite() || !(0.0..=1.0).contains(noul) {
                return Err(TaskError::backend(format!(
                    "decision backend answered {key:?} with probability {noul}"
                ))
                .into());
            }
            let value = *noul >= 0.5;
            let probability = if value { *noul } else { 1.0 - *noul };
            Ok((Value::Bool(value), probability, probability))
        }
        (
            LeafKind::Choice { values, value_type },
            SystemOneAnswer::Choice {
                choice,
                probabilities,
                confidence,
            },
        ) => {
            if !values.iter().any(|value| value == choice) {
                return Err(TaskError::backend(format!(
                    "decision backend returned {choice:?} for {key:?}, which is not one of {values:?}"
                ))
                .into());
            }
            let value = choice_value(choice, *value_type).ok_or_else(|| {
                TaskError::backend(format!(
                    "decision backend returned {choice:?} for {key:?}, which is not a {}",
                    match value_type {
                        ChoiceValues::String => "string",
                        ChoiceValues::Number => "number",
                        ChoiceValues::Boolean => "boolean",
                    }
                ))
            })?;
            // A provider that names the value and how certain it is but omits
            // the per-value map still answered; its confidence is then the best
            // available number, as it is for a score that omits its map.
            let probability = probabilities.get(choice).copied().unwrap_or(*confidence);
            Ok((value, probability, *confidence))
        }
        (
            LeafKind::Number {
                min, max, integer, ..
            },
            SystemOneAnswer::Score {
                score,
                legend,
                probabilities,
                confidence,
            },
        ) => {
            let level = resolve_score(*score, legend, levels).ok_or_else(|| {
                TaskError::backend(format!(
                    "decision backend answered {key:?} with level {score}, outside its {levels:?}"
                ))
            })?;
            let number = level.parse::<f64>().map_err(|_| {
                TaskError::backend(format!(
                    "decision backend answered {key:?} with a non-numeric level {level:?}"
                ))
            })?;
            let value = if *integer {
                if number.fract() != 0.0 {
                    return Err(TaskError::backend(format!(
                        "decision backend answered {key:?} with the fractional level {number}"
                    ))
                    .into());
                }
                Value::Number(Number::from(number as i64))
            } else {
                Value::Number(Number::from_f64(number).ok_or_else(|| {
                    TaskError::backend(format!(
                        "decision backend answered {key:?} with the non-finite level {number}"
                    ))
                })?)
            };
            let within = min.is_none_or(|min| number >= min) && max.is_none_or(|max| number <= max);
            if !within {
                return Err(TaskError::backend(format!(
                    "decision backend answered {key:?} with {number}, outside {min:?}..={max:?}"
                ))
                .into());
            }
            let probability = probabilities
                .get(&(*score).round().to_string())
                .copied()
                .unwrap_or(*confidence);
            Ok((value, probability, probability))
        }
        _ => Err(TaskError::backend(format!(
            "decision backend returned the wrong answer type for {key:?}"
        ))
        .into()),
    }
}

fn choice_value(choice: &str, value_type: ChoiceValues) -> Option<Value> {
    match value_type {
        ChoiceValues::String => Some(Value::String(choice.to_string())),
        ChoiceValues::Number => choice
            .parse::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .map(Value::Number),
        ChoiceValues::Boolean => match choice {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
    }
}

/// A score is the index of the level the provider chose; its legend names the
/// level, and a backend that omits the legend still answered by index.
fn resolve_score(
    score: f32,
    legend: &BTreeMap<String, Value>,
    levels: &[String],
) -> Option<String> {
    if !score.is_finite() {
        return None;
    }
    let index = score.round();
    if index < 0.0 {
        return None;
    }
    let index = index as usize;
    match legend.get(&index.to_string()) {
        Some(Value::String(label)) => Some(label.clone()),
        Some(other) => Some(other.to_string()),
        None => levels.get(index).cloned(),
    }
}

/// One provider question per leaf, plus the levels a score answer may name.
fn questions(leaves: &[Leaf]) -> (BTreeMap<String, SystemOneQuestion>, Vec<Vec<String>>) {
    let mut questions = BTreeMap::new();
    let mut levels = Vec::with_capacity(leaves.len());
    for (index, leaf) in leaves.iter().enumerate() {
        let instructions = Some(SystemOneJson::from(instructions(leaf).as_str()));
        let question = match &leaf.kind {
            LeafKind::Boolean => SystemOneQuestion::Noul {
                instructions,
                criteria: None,
            },
            LeafKind::Choice { values, .. } => SystemOneQuestion::Choice {
                instructions,
                criteria: choice_criteria(values),
            },
            LeafKind::Number { min, max, .. } => {
                let values = numeric_levels(min.unwrap_or_default(), max.unwrap_or_default());
                let criteria = values
                    .iter()
                    .map(|value| SystemOneJson::from(value.as_str()))
                    .collect();
                let question = SystemOneQuestion::Score {
                    instructions,
                    criteria,
                };
                levels.push(values);
                questions.insert(format!("question_{index}"), question);
                continue;
            }
        };
        levels.push(Vec::new());
        questions.insert(format!("question_{index}"), question);
    }
    (questions, levels)
}

/// The choice options in request order. `SystemOneJsonObject` has no public
/// constructor, so the object is built from a JSON map.
fn choice_criteria(values: &[String]) -> skippy_inference_api::SystemOneJsonObject {
    let map = values
        .iter()
        .map(|value| (value.clone(), Value::String(value.clone())))
        .collect::<Map<String, Value>>();
    match SystemOneJson::from(Value::Object(map)) {
        SystemOneJson::Object(object) => object,
        _ => unreachable!("a JSON object converts to a System One object"),
    }
}

fn numeric_levels(min: f64, max: f64) -> Vec<String> {
    (min as i64..=max as i64)
        .map(|level| level.to_string())
        .collect()
}

fn instructions(leaf: &Leaf) -> String {
    let mut text = if leaf.pointer.is_empty() {
        "Answer the decision.".to_string()
    } else {
        format!("Answer the decision field {:?}.", leaf.pointer)
    };
    if let Some(description) = &leaf.description {
        text.push(' ');
        text.push_str(description);
    }
    if let LeafKind::Choice { values, .. } = &leaf.kind {
        text.push_str(" Allowed values: ");
        text.push_str(&values.join(", "));
        text.push('.');
    }
    text
}

/// Place one leaf answer in the assembled object.
fn set_pointer(root: &mut Map<String, Value>, pointer: &str, value: Value) -> Result<()> {
    let mut parts = pointer.split('.').peekable();
    let mut current = root;
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            current.insert(part.to_string(), value);
            return Ok(());
        }
        let entry = current
            .entry(part.to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        current = entry
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("{part:?} is not an object"))?;
    }
    Ok(())
}
