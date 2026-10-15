fn arguments<'a>(source: &'a str, entry: &str) -> &'a str {
    let marker = format!("fn {entry}(");
    source
        .split_once(&marker)
        .unwrap()
        .1
        .split_once(')')
        .unwrap()
        .0
}

fn compact(source: &str) -> String {
    source.split_whitespace().collect()
}

#[test]
fn append_preserves_argument_order_and_types_when_entry_is_replaced() {
    let control = include_str!("../../kernels/nvptx/causal_attention.rs");
    let candidate = include_str!("../../kernels/nvptx/attention_v_fp16.rs");

    let actual = compact(arguments(candidate, "attention_kv_append_v_fp16"));

    assert_eq!(actual, compact(arguments(control, "attention_kv_append")));
}

#[test]
fn prompt_preserves_argument_order_and_types_when_entry_is_replaced() {
    let control = include_str!("../../kernels/nvptx/attention_prompt.rs");
    let candidate = include_str!("../../kernels/nvptx/attention_v_fp16/prompt.rs");

    let actual = compact(arguments(candidate, "attention_prompt_v_fp16"));

    assert_eq!(actual, compact(arguments(control, "attention_prompt_bf16")));
}
