//! The two arms of `kv-v-fp16-exact-check` and their launches (stream ABIs and geometry).
use super::super::{
    driver::{Buffer, Context, Function, Module},
    stream_forward::prompt_attention as prompt,
};
use super::{
    QUERY_ROW, ROW, TAIL, allocate, data::Inputs, download, fp16_image, launch, mismatches,
};
use crate::kernels::{
    candidate_checks::attention_split_reduce::V2 as REDUCE, kv_v_format::stream_fp16,
    verify_attention_mma as mma,
};
use anyhow::Result;
use serde_json::{Value, json};

const POISON: u8 = 0xa5;
const POISON_ALT: u8 = 0x5a;
const SCALE: f32 = 0.0625;
const RECORD: usize = 258;

/// The whole BF16 K/V/Q source on device, shared by both arms.
pub(super) struct Source<'c> {
    k: Buffer<'c>,
    v: Buffer<'c>,
}

impl<'c> Source<'c> {
    pub(super) fn new(ctx: &'c Context, inputs: &Inputs) -> Result<Self> {
        Ok(Self {
            k: allocate(ctx, &Inputs::bytes(&inputs.k))?,
            v: allocate(ctx, &Inputs::bytes(&inputs.v))?,
        })
    }

    fn rows(&self, start: usize) -> [u64; 2] {
        let offset = (start * ROW * 2) as u64;
        [self.k.pointer() + offset, self.v.pointer() + offset]
    }
}

/// One arm's BF16 output and FP32 raw plane.
pub(super) struct Output {
    pub(super) bf16: Vec<u8>,
    pub(super) raw: Vec<u8>,
}

pub(super) fn compare_outputs(a: &Output, b: &Output, mut label: Value) -> Value {
    let bf16 = mismatches(&a.bf16, &b.bf16, 2);
    let raw = mismatches(&a.raw, &b.raw, 4);
    label["bf16_mismatches"] = json!(bf16);
    label["raw_mismatches"] = json!(raw);
    label["passed"] = json!(bf16 == 0 && raw == 0);
    label
}

/// One arm (`vf16` = `MESH_SPECIALIZE_KV_V_FP16=on`): caches, guard counter, entries.
pub(super) struct Arm<'m, 'c> {
    vf16: bool,
    capacity: usize,
    cache: [Buffer<'c>; 2],
    inexact: Buffer<'c>,
    append: [Function<'m, 'c>; 2],
    prompt: Function<'m, 'c>,
    split: [Function<'m, 'c>; 2],
    mma: [Function<'m, 'c>; 2],
}

impl<'m, 'c> Arm<'m, 'c> {
    pub(super) fn new(
        ctx: &'c Context,
        module: &'m Module<'c>,
        capacity: usize,
        vf16: bool,
    ) -> Result<Self> {
        let pick = |off: &str, on: &str| module.function(if vf16 { on } else { off });
        let prompt_entry = pick("attention_prompt_bf16_tiled", stream_fp16::PROMPT)?;
        prompt_entry.set_max_dynamic_shared(prompt::SHARED_BYTES)?;
        let bytes = capacity * ROW * 2;
        Ok(Self {
            vf16,
            capacity,
            cache: [
                allocate(ctx, &vec![POISON; bytes])?,
                allocate(ctx, &vec![POISON; bytes])?,
            ],
            inexact: allocate(ctx, &[0; 12])?,
            append: [
                pick("attention_kv_append", stream_fp16::APPEND[0])?,
                pick("attention_kv_append_position", stream_fp16::APPEND[1])?,
            ],
            prompt: prompt_entry,
            split: [
                pick("attention_split_fine_bf16_v2", stream_fp16::SPLIT[0])?,
                pick(
                    "attention_split_fine_bf16_v2_position",
                    stream_fp16::SPLIT[1],
                )?,
            ],
            mma: [
                pick(mma::KERNELS[0], stream_fp16::MMA[0])?,
                pick(mma::KERNELS[1], stream_fp16::MMA[1])?,
            ],
        })
    }

    pub(super) fn plane_bytes(&self) -> usize {
        self.cache[0].len()
    }

    pub(super) fn inexact(&self) -> Result<u32> {
        Ok(self.counts()?.into_iter().sum())
    }

    pub(super) fn counts(&self) -> Result<[u32; 3]> {
        let bytes = download(&self.inexact)?;
        Ok(std::array::from_fn(|i| {
            let start = i * 4;
            u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ])
        }))
    }

    /// `attention_kv_append[_position]` ABI; the `on` entries add the counter pointer.
    pub(super) fn append(
        &self,
        source: &Source<'_>,
        [start, rows]: [usize; 2],
        position: Option<u64>,
    ) -> Result<()> {
        let [k, v] = source.rows(start);
        let mut slots = vec![
            k,
            v,
            self.cache[0].pointer(),
            self.cache[1].pointer(),
            rows as u64,
            4,
            256,
        ];
        slots.push(position.unwrap_or(start as u64));
        slots.push(self.capacity as u64);
        if self.vf16 {
            slots.push(self.inexact.pointer());
        }
        let grid = [u32::try_from((rows * ROW).div_ceil(256))?, 1, 1];
        launch(
            &self.append[usize::from(position.is_some())],
            [grid, [256, 1, 1]],
            0,
            &slots,
        )
    }

    /// Append one 2,048-row (or shorter) chunk and run its prompt attention.
    pub(super) fn prefill(
        &self,
        ctx: &Context,
        source: &Source<'_>,
        q: u64,
        [start, rows]: [usize; 2],
    ) -> Result<Output> {
        self.append(source, [start, rows], None)?;
        let output = allocate(ctx, &vec![POISON; rows * QUERY_ROW * 2])?;
        let raw = allocate(ctx, &vec![POISON; rows * QUERY_ROW * 4])?;
        let slots = [
            q,
            self.cache[0].pointer(),
            self.cache[1].pointer(),
            output.pointer(),
            raw.pointer(),
            rows as u64,
            start as u64,
            self.capacity as u64,
            u64::from(SCALE.to_bits()),
        ];
        launch(
            &self.prompt,
            [prompt::grid(rows)?, prompt::BLOCK],
            prompt::SHARED_BYTES,
            &slots,
        )?;
        ctx.synchronize()?;
        Ok(Output {
            bf16: download(&output)?,
            raw: download(&raw)?,
        })
    }

    /// K bytes equal; V bytes equal (`off`) or the RNE FP16 image of `off`'s V (`on`).
    pub(super) fn compare_caches(&self, on: &Arm<'_, '_>, tokens: usize) -> Result<Value> {
        let live = tokens * ROW * 2;
        let (k_off, k_on) = (download(&self.cache[0])?, download(&on.cache[0])?);
        let (v_off, v_on) = (download(&self.cache[1])?, download(&on.cache[1])?);
        let k = mismatches(&k_off[..live], &k_on[..live], 2);
        let expected = fp16_image(&v_off[..live]);
        let v = expected
            .as_chunks::<2>()
            .0
            .iter()
            .zip(v_on[..live].as_chunks::<2>().0)
            .filter(|(a, b)| {
                let (a, b) = (u16::from_le_bytes(**a), u16::from_le_bytes(**b));
                let nan = |w: u16| w & 0x7c00 == 0x7c00 && w & 0x03ff != 0;
                a != b && !(nan(a) && nan(b))
            })
            .count();
        let unwritten = v_off[..live]
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|w| **w == [POISON; 2])
            .count();
        Ok(
            json!({"tokens":tokens,"k_byte_word_mismatches":k,"v_not_fp16_image":v,
            "bytes_equal":self.plane_bytes() == on.plane_bytes(),
            "passed":k == 0 && v == 0 && self.plane_bytes() == on.plane_bytes(),
            "v_words_equal_to_poison_note":unwritten}),
        )
    }
}

/// Split partial + merge of one decode/verify step on one arm, by value or device position.
fn split_step(
    ctx: &Context,
    module: &Module<'_>,
    arm: &Arm<'_, '_>,
    (q, past, rows): (u64, usize, usize),
    (grouped, position, poison): (bool, bool, u8),
) -> Result<Output> {
    let slots = if grouped {
        mma::slots(arm.capacity)
    } else {
        arm.capacity.div_ceil(16).min(85)
    };
    let partial = allocate(ctx, &vec![poison; rows * 24 * slots * RECORD * 4])?;
    let device_past = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
    let mut args = vec![
        q,
        arm.cache[0].pointer(),
        arm.cache[1].pointer(),
        partial.pointer(),
    ];
    if position {
        args.push(device_past.pointer());
    }
    args.extend([rows as u64, 24, 4, 256]);
    if !position {
        args.push(past as u64);
    }
    args.extend([
        arm.capacity as u64,
        slots as u64,
        u64::from(SCALE.to_bits()),
    ]);
    let (entry, threads) = if grouped {
        (&arm.mma, mma::THREADS)
    } else {
        (&arm.split, 192)
    };
    let index = usize::from(position);
    launch(
        &entry[index],
        [[4, u32::try_from(slots)?, 1], [threads, 1, 1]],
        0,
        &args,
    )?;
    let output = allocate(ctx, &vec![poison; rows * QUERY_ROW * 2])?;
    let raw = allocate(ctx, &vec![poison; rows * QUERY_ROW * 4])?;
    let merge = module.function(if grouped { mma::MERGE } else { REDUCE })?;
    let merge_args = [
        partial.pointer(),
        output.pointer(),
        raw.pointer(),
        rows as u64,
        slots as u64,
    ];
    launch(
        &merge,
        [[u32::try_from(rows * 24)?, 1, 1], [256, 1, 1]],
        0,
        &merge_args,
    )?;
    ctx.synchronize()?;
    Ok(Output {
        bf16: download(&output)?,
        raw: download(&raw)?,
    })
}

/// The tail after a `context`-token prompt: 1 decode row, then a 5-row verify, each through
/// every split path (v2 by value/position at every row count; MMA at rows 2..=5).
pub(super) fn tail(
    ctx: &Context,
    module: &Module<'_>,
    arms: [&Arm<'_, '_>; 2],
    (inputs, source): (&Inputs, &Source<'_>),
    context: usize,
) -> Result<Vec<Value>> {
    let mut steps = Vec::new();
    for (past, rows) in [(context, 1), (context + 1, TAIL - 1)] {
        let q = allocate(ctx, &Inputs::bytes(&inputs.query(past, rows)))?;
        for (index, arm) in arms.iter().enumerate() {
            // Graph replays append through the position entry; alternate to cover both.
            let device = allocate(ctx, &u32::try_from(past)?.to_le_bytes())?;
            let position = (index == 1 && rows > 1).then(|| device.pointer());
            arm.append(source, [past, rows], position)?;
        }
        ctx.synchronize()?;
        let expected = crate::attention_v2_reference::run(
            &inputs.query(past, rows),
            &inputs.k[..arms[0].capacity * ROW],
            &inputs.v[..arms[0].capacity * ROW],
            rows,
            past,
            arms[0].capacity,
        )?;
        let groupings: &[bool] = if (mma::MIN_ROWS..=mma::MAX_ROWS).contains(&rows) {
            &[false, true]
        } else {
            &[false]
        };
        for &grouped in groupings {
            for position in [false, true] {
                let run = |arm, poison| {
                    split_step(
                        ctx,
                        module,
                        arm,
                        (q.pointer(), past, rows),
                        (grouped, position, poison),
                    )
                };
                let (a, b) = (run(arms[0], POISON)?, run(arms[1], POISON)?);
                let again = run(arms[0], POISON_ALT)?;
                let unwritten = a
                    .bf16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(again.bf16.as_chunks::<2>().0.iter())
                    .filter(|(x, y)| **x == [POISON; 2] && **y == [POISON_ALT; 2])
                    .count();
                let words: Vec<u16> = a
                    .bf16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|w| u16::from_le_bytes(*w))
                    .collect();
                let raw: Vec<f32> = a
                    .raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();
                let oracle = crate::attention_v2_reference::compare(&raw, &words, &expected)?;
                let mut step = compare_outputs(
                    &a,
                    &b,
                    json!({"past":past,"rows":rows,
                    "partial":if grouped {"mma"} else {"v2"},"position":position}),
                );
                let passed =
                    step["passed"] == true && unwritten == 0 && oracle["all_passed"] == true;
                step["reference_unwritten"] = json!(unwritten);
                step["off_vs_fp64"] = oracle;
                step["all_passed"] = json!(passed);
                steps.push(step);
            }
        }
    }
    Ok(steps)
}
