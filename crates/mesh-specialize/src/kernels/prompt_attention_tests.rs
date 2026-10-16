#[expect(
    dead_code,
    reason = "Host-only selector tests do not initialize process schedules"
)]
#[path = "cuda/stream_forward/prompt_attention_schedule.rs"]
mod prompt_attention_schedule;
#[expect(
    dead_code,
    reason = "Host-only selector tests do not initialize process schedules"
)]
#[path = "cuda/stream_forward/prompt_attention_tiled_schedule.rs"]
mod prompt_attention_tiled_schedule;
