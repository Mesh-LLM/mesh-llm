//! Synthetic standalone operator checks. No production routing or model claims.
use super::driver::{Buffer, Context, Event, Function, Module};
use crate::entry_reference::bf16_to_f32;
use crate::kernels::canonical_nvfp4_rows::{
    self as candidate, Operator,
    reference::{Fixture, Pattern},
};
use crate::nvfp4_linear_reference::swizzle_weight_scales;
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const GUARD: usize = 256;
const ROWS: usize = 6;
mod rejected;
pub(crate) fn check_rejected(ptx: &str, device: i32) -> Result<Value> {
    rejected::run(ptx, device)
}

pub(crate) fn run_shared(ptx: &str, device: i32, op: Operator) -> Result<Value> {
    run_shared_symbols(ptx, device, op, false)
}

/// CHANGED-arithmetic down candidate (`nvfp4_down_simt1_*`): bit identity with
/// the ordinary control is reported but not required; the FP64 oracle limits,
/// guards, finiteness, residual alias and permutation checks still gate.
pub(crate) fn run_down_simt1(ptx: &str, device: i32) -> Result<Value> {
    run_shared_symbols(ptx, device, Operator::DownAdd, true)
}

fn run_shared_symbols(ptx: &str, device: i32, op: Operator, changed: bool) -> Result<Value> {
    let ctx = Context::new(device)?;
    let module = Module::load(&ctx, ptx)?;
    let [control, lifted] = op.symbols();
    let ordinary = module.function(control)?;
    let token_row = module.function(lifted)?;
    let mut cases = Vec::new();
    let mut resources = Vec::new();
    let mut timings = Vec::new();
    let mut rejected_cases = Vec::new();
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    let (symbols, real, kind) = match op {
        Operator::DownAdd if changed => (candidate::SIMT1_DOWN, 5120, "nvfp4-down-simt1-check"),
        Operator::DownAdd => (candidate::SHARED_DOWN, 5120, "nvfp4-down-shared-check"),
        Operator::SwiGlu => (candidate::SHARED_SWIGLU, 17408, "nvfp4-swiglu-shared-check"),
    };
    let small = op.channels_per_cta();
    for capacity in 1..=5 {
        let name = symbols[capacity - 1];
        let function = module.function(name)?;
        resources.push(json!({"symbol":name,"resources":function.resources()?}));
        rejected_cases.push(rejected::check(&ctx, &function, op, capacity)?);
        for tokens in 1..=capacity {
            for (n, pattern) in [
                (small, Pattern::Random),
                (small, Pattern::Cancellation),
                (small, Pattern::Boundary),
                (128 + small, Pattern::Random),
                (real, Pattern::Random),
            ] {
                if safety && n != small {
                    continue;
                }
                let mut fixture = Fixture::new(op, n, tokens, pattern);
                if op == Operator::SwiGlu && matches!(pattern, Pattern::Random) {
                    fixture.up.divisor = 32.0;
                }
                cases.push(case(
                    &ctx,
                    [&ordinary, &function],
                    &mut fixture,
                    pattern,
                    true,
                    changed,
                )?);
                if !safety && tokens == capacity && n == real {
                    let verify = (op == Operator::DownAdd && tokens >= 2)
                        .then(|| module.function("nvfp4_verify_down_add_v2"))
                        .transpose()?;
                    timings.push(timing(
                        &ctx,
                        [&ordinary, &function],
                        verify.as_ref(),
                        &fixture,
                        true,
                        Some(&token_row),
                    )?);
                }
            }
        }
    }
    Ok(
        json!({"kind":kind,"all_passed":cases.iter().chain(&rejected_cases).all(|c|c["all_passed"]==true),
        "case_count":cases.len(),"cases":cases,"resources":resources,"timings":timings,
        "rejected_launches":rejected_cases,
        "scope":if safety {"bounded shared-token sanitizer cases; all capacities/active-prefixes/patterns, one channel CTA, no timings"}
            else {"inactive shared-token complete standalone exact operator; no model performance or safety qualification"}}),
    )
}

pub(crate) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires pinned SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let mut cases = Vec::new();
    let mut resources = Vec::new();
    let mut timings = Vec::new();
    let safety = crate::kernels::canonical_operator_scope::safety()?;
    for op in [Operator::SwiGlu, Operator::DownAdd] {
        let names = op.symbols();
        let ordinary = module.function(names[0])?;
        let lifted = module.function(names[1])?;
        let functions = [&ordinary, &lifted];
        resources.push(
            json!({"operator":format!("{op:?}"),"ordinary":ordinary.resources()?,
            "candidate":lifted.resources()?,"symbols":names}),
        );
        let small = op.channels_per_cta();
        let real = match op {
            Operator::SwiGlu => 17408,
            Operator::DownAdd => 5120,
        };
        // 50 base cases total. Full-channel bit checks; <=17 sampled FP64 channels.
        for tokens in 1..=5 {
            if safety && !matches!(tokens, 2 | 5) {
                continue;
            }
            for (n, pattern) in [
                (small, Pattern::Random),
                (small, Pattern::Cancellation),
                (small, Pattern::Boundary),
                (128 + small, Pattern::Random),
                (real, Pattern::Random),
            ] {
                if safety && n != small {
                    continue;
                }
                let mut fixture = Fixture::new(op, n, tokens, pattern);
                cases.push(case(&ctx, functions, &mut fixture, pattern, false, false)?);
                if n == real {
                    let verify = if op == Operator::DownAdd && tokens >= 2 {
                        Some(module.function("nvfp4_verify_down_add_v2")?)
                    } else {
                        None
                    };
                    timings.push(timing(
                        &ctx,
                        functions,
                        verify.as_ref(),
                        &fixture,
                        false,
                        None,
                    )?);
                }
            }
        }
    }
    Ok(
        json!({"kind":"canonical-nvfp4-rows-check","inactive_default":true,
        "device":ctx.info(),"jit_log":module.jit_log(),"resources":resources,
        "case_count":cases.len(),"cases":cases,
        "all_passed":cases.iter().all(|c|c["all_passed"]==true),
        "timings":timings,"block":[256,1,1],"dynamic_shared_bytes":0,
        "raw_planes":"neither selected ordinary entry exports raw outputs; no raw equality claim",
        "scope":if safety {"bounded sanitizer cases; not full operator coverage"}else{"synthetic operators only; no model identity or performance qualification"}}),
    )
}

struct Guarded<'a> {
    buffer: Buffer<'a>,
    original: Vec<u8>,
}

impl<'a> Guarded<'a> {
    fn new(ctx: &'a Context, payload: &[u8], poison: u8) -> Result<Self> {
        let mut original = vec![poison; payload.len() + 2 * GUARD];
        original[GUARD..GUARD + payload.len()].copy_from_slice(payload);
        let buffer = Buffer::new(ctx, original.len())?;
        buffer.upload(&original)?;
        Ok(Self { buffer, original })
    }
    fn pointer(&self) -> u64 {
        self.buffer.pointer() + GUARD as u64
    }
    fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.original.len()];
        self.buffer.download(&mut bytes)?;
        Ok(bytes)
    }
    fn outside(&self, bytes: &[u8], active: usize) -> bool {
        bytes[..GUARD] == self.original[..GUARD]
            && bytes[GUARD + active..] == self.original[GUARD + active..]
    }
    fn unchanged(&self) -> Result<bool> {
        Ok(self.read()? == self.original)
    }
}

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Device<'a> {
    input: Guarded<'a>,
    weights: [Guarded<'a>; 4],
    residual: Guarded<'a>,
    output: Guarded<'a>,
}

impl<'a> Device<'a> {
    fn new(ctx: &'a Context, f: &Fixture, poison: u8) -> Result<Self> {
        let k = f.op.width();
        let mut input = vec![poison; ROWS * k * 2];
        input[..f.input.len() * 2].copy_from_slice(&words(&f.input));
        let mut residual = vec![poison; ROWS * f.n * 2];
        residual[..f.residual.len() * 2].copy_from_slice(&words(&f.residual));
        Ok(Self {
            input: Guarded::new(ctx, &input, poison)?,
            weights: [
                Guarded::new(ctx, &f.gate.codes, poison)?,
                Guarded::new(ctx, &swizzle_weight_scales(f.n, k, &f.gate.scales)?, poison)?,
                Guarded::new(ctx, &f.up.codes, poison)?,
                Guarded::new(ctx, &swizzle_weight_scales(f.n, k, &f.up.scales)?, poison)?,
            ],
            residual: Guarded::new(ctx, &residual, poison)?,
            output: Guarded::new(ctx, &vec![poison; ROWS * f.n * 2], poison)?,
        })
    }

    fn enqueue_mode(
        &self,
        function: &Function<'_, '_>,
        f: &Fixture,
        lifted: bool,
        alias: bool,
        extra: bool,
        shared: bool,
    ) -> Result<()> {
        let grid = candidate::geometry(f.op, f.n, f.tokens)?;
        for token in 0..if lifted { 1 } else { f.tokens } {
            let offset = u64::try_from(token * f.n * 2)?;
            let out = if alias {
                self.residual.pointer()
            } else {
                self.output.pointer()
            } + offset;
            let mut pointers = match f.op {
                Operator::SwiGlu => vec![
                    self.input.pointer() + u64::try_from(token * f.op.width() * 2)?,
                    self.weights[0].pointer(),
                    self.weights[1].pointer(),
                    self.weights[2].pointer(),
                    self.weights[3].pointer(),
                    out,
                ],
                Operator::DownAdd => vec![
                    self.input.pointer() + u64::try_from(token * f.op.width() * 2)?,
                    self.weights[0].pointer(),
                    self.weights[1].pointer(),
                    self.residual.pointer() + offset,
                    out,
                ],
            };
            let mut dimensions = vec![u32::try_from(f.n)?];
            match (f.op, lifted) {
                (Operator::SwiGlu, false) => dimensions.push(5120),
                (_, true) => dimensions.push(u32::try_from(f.tokens)?),
                (Operator::DownAdd, false) => {}
            }
            let mut inverses = [1.0 / f.gate.divisor, 1.0 / f.up.divisor];
            let mut args = pointers
                .iter_mut()
                .map(|p| std::ptr::from_mut(p).cast::<c_void>())
                .chain(
                    dimensions
                        .iter_mut()
                        .map(|d| std::ptr::from_mut(d).cast::<c_void>()),
                )
                .chain(
                    inverses[..if f.op == Operator::SwiGlu { 2 } else { 1 }]
                        .iter_mut()
                        .map(|v| std::ptr::from_mut(v).cast::<c_void>()),
                )
                .collect::<Vec<_>>();
            // SAFETY: Dense guarded planes cover the published ordinary/candidate ABI.
            // Aligned token strides preserve vector loads. Only exact residual alias
            // is permitted. Extra CTAs hit uniform channel/token guards before access.
            unsafe {
                function.launch(
                    [
                        grid[0] + u32::from(extra),
                        if shared {
                            1 + u32::from(extra)
                        } else if lifted {
                            grid[1] + u32::from(extra)
                        } else {
                            1
                        },
                        1 + u32::from(extra && shared),
                    ],
                    [candidate::THREADS, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    fn result(&self, f: &Fixture, alias: bool) -> Result<Output> {
        let target = if alias { &self.residual } else { &self.output };
        let bytes = target.read()?;
        let active = f.n * f.tokens * 2;
        let mut immutable = self.input.unchanged()?;
        for w in &self.weights {
            immutable &= w.unchanged()?;
        }
        if !alias {
            immutable &= self.residual.unchanged()?;
        }
        let guards = target.outside(&bytes, active)
            && if alias {
                self.output.unchanged()?
            } else {
                true
            };
        Ok(Output {
            bits: bytes[GUARD..GUARD + active]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect(),
            guards,
            immutable,
        })
    }
}

struct Output {
    bits: Vec<u16>,
    guards: bool,
    immutable: bool,
}

fn execute(
    ctx: &Context,
    function: &Function<'_, '_>,
    f: &Fixture,
    lifted: bool,
    alias: bool,
    poison: u8,
    shared: bool,
) -> Result<Output> {
    let device = Device::new(ctx, f, poison)?;
    device.enqueue_mode(function, f, lifted, alias, true, shared)?;
    ctx.synchronize()?;
    device.result(f, alias)
}

fn case(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    f: &mut Fixture,
    pattern: Pattern,
    shared: bool,
    changed: bool,
) -> Result<Value> {
    let mut variants = Vec::new();
    let mut previous: Option<Vec<u16>> = None;
    for (reverse, poison) in [(false, 0xff), (true, 0xa5)] {
        if reverse {
            f.reverse();
        }
        let mut rows = Vec::new();
        let control = execute(ctx, functions[0], f, false, false, poison, false)?;
        let actual = execute(ctx, functions[1], f, true, false, poison, shared)?;
        let mut oracle_failures = 0;
        for token in 0..f.tokens {
            let range = token * f.n..(token + 1) * f.n;
            let mismatches = range
                .clone()
                .filter(|&i| actual.bits[i] != control.bits[i])
                .count();
            let permuted = previous.as_ref().is_none_or(|p| {
                actual.bits[range.clone()]
                    == p[(f.tokens - 1 - token) * f.n..(f.tokens - token) * f.n]
            });
            let mut sampled = Vec::new();
            for channel in f.channels() {
                let expected = f.expected(token, channel)?;
                let value = f64::from(bf16_to_f32(actual.bits[token * f.n + channel]));
                let error = (value - expected.value).abs();
                let passed = value.is_finite() && error <= expected.limit;
                oracle_failures += usize::from(!passed);
                sampled.push(
                    json!({"channel":channel,"fp64":expected.value,"absolute_error":error,
                    "limit":expected.limit,"passed":passed}),
                );
            }
            rows.push(json!({"token":token,"bf16_mismatches":mismatches,
                "permutation_exact":permuted,"oracle_samples":sampled,
                "passed":(changed || mismatches==0) && permuted}));
        }
        let finite = actual
            .bits
            .iter()
            .chain(&control.bits)
            .all(|&b| bf16_to_f32(b).is_finite());
        let unwritten = actual
            .bits
            .iter()
            .chain(&control.bits)
            .filter(|&&b| b == u16::from_le_bytes([poison; 2]))
            .count();
        let mut alias_passed = true;
        if f.op == Operator::DownAdd {
            // Fresh allocations for each alias run; never accumulate into a reused residual.
            let ac = execute(ctx, functions[0], f, false, true, poison, false)?;
            let al = execute(ctx, functions[1], f, true, true, poison, shared)?;
            alias_passed = ac.bits == control.bits
                && al.bits == actual.bits
                && ac.guards
                && al.guards
                && ac.immutable
                && al.immutable;
        }
        let passed = actual.guards
            && control.guards
            && actual.immutable
            && control.immutable
            && finite
            && unwritten == 0
            && oracle_failures == 0
            && alias_passed
            && rows.iter().all(|r| r["passed"] == true);
        variants.push(
            json!({"reversed_tokens":reverse,"poison_byte":poison,"rows":rows,
            "guards_and_unused_rows_intact":actual.guards&&control.guards,
            "inputs_unchanged":actual.immutable&&control.immutable,"finite":finite,
            "unwritten_words":unwritten,"oracle_failures":oracle_failures,
            "residual_alias_passed":alias_passed,"all_passed":passed}),
        );
        previous = Some(actual.bits);
    }
    Ok(
        json!({"operator":format!("{:?}",f.op),"n":f.n,"k":f.op.width(),"tokens":f.tokens,
        "pattern":format!("{pattern:?}"),"all_passed":variants.iter().all(|v|v["all_passed"]==true),
        "variants":variants}),
    )
}

fn timing(
    ctx: &Context,
    functions: [&Function<'_, '_>; 2],
    verify: Option<&Function<'_, '_>>,
    f: &Fixture,
    shared: bool,
    token_row: Option<&Function<'_, '_>>,
) -> Result<Value> {
    let device = Device::new(ctx, f, 0xa5)?;
    for (kind, function) in functions.iter().enumerate() {
        device.enqueue_mode(function, f, kind == 1, false, false, shared && kind == 1)?;
    }
    if let Some(function) = verify {
        enqueue_verify(&device, function, f)?;
    }
    if let Some(function) = token_row {
        device.enqueue_mode(function, f, true, false, false, false)?;
    }
    ctx.synchronize()?;
    let start = Event::new(ctx)?;
    let end = Event::new(ctx)?;
    let mut samples = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for pair in 0..7 {
        for kind in if pair % 2 == 0 {
            [0, 1, 2, 3]
        } else {
            [3, 2, 1, 0]
        } {
            if (kind == 2 && verify.is_none()) || (kind == 3 && token_row.is_none()) {
                continue;
            }
            start.record()?;
            for _ in 0..32 {
                match kind {
                    2 => {
                        enqueue_verify(&device, verify.context("missing verify timing handle")?, f)?
                    }
                    3 => device.enqueue_mode(
                        token_row.context("missing token-row timing handle")?,
                        f,
                        true,
                        false,
                        false,
                        false,
                    )?,
                    _ => device.enqueue_mode(
                        functions[kind],
                        f,
                        kind == 1,
                        false,
                        false,
                        shared && kind == 1,
                    )?,
                }
            }
            end.record()?;
            end.synchronize()?;
            samples[kind].push(f64::from(end.elapsed_since(&start)?) * 1000.0 / 32.0);
        }
    }
    let median = |s: &[f64]| {
        let mut sorted = s.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[3]
    };
    Ok(
        json!({"operator":format!("{:?}",f.op),"n":f.n,"k":f.op.width(),"tokens":f.tokens,
        "ordinary_launches":f.tokens,"candidate_launches":1,"event_us":samples,
        "ordinary_us":median(&samples[0]),"candidate_us":median(&samples[1]),
        "candidate_over_ordinary":median(&samples[1])/median(&samples[0]),
        "verify_us":verify.map(|_|median(&samples[2])),
        "verify_resources":verify.map(Function::resources).transpose()?,
        "canonical_token_row_us":token_row.map(|_|median(&samples[3])),
        "candidate_over_canonical_token_row":token_row.map(|_|median(&samples[1])/median(&samples[3])),
        "canonical_token_row_resources":token_row.map(Function::resources).transpose()?,
        "event_repetitions":32,"pairs":7,"order":"AB/BA",
        "scope":"synthetic kernel-only events, not model throughput",
        "current_verify":"nvfp4_verify_down_add_v2 for real down T2..5 only; different arithmetic, timing comparator only; SwiGLU MMA not included"}),
    )
}

fn enqueue_verify(device: &Device<'_>, function: &Function<'_, '_>, f: &Fixture) -> Result<()> {
    let mut pointers = [
        device.input.pointer(),
        device.weights[0].pointer(),
        device.weights[1].pointer(),
        device.residual.pointer(),
        device.output.pointer(),
    ];
    let mut dims = [u32::try_from(f.n)?, u32::try_from(f.tokens)?];
    let mut alpha = 1.0 / f.gate.divisor;
    let mut args = pointers
        .iter_mut()
        .map(|p| std::ptr::from_mut(p).cast::<c_void>())
        .chain(
            dims.iter_mut()
                .map(|d| std::ptr::from_mut(d).cast::<c_void>()),
        )
        .collect::<Vec<_>>();
    args.push(std::ptr::from_mut(&mut alpha).cast());
    // SAFETY: Real down shape N5120, K17408, T2..5; native scales and dense BF16
    // planes match this verify ABI. This comparator never participates in identity.
    unsafe { function.launch([u32::try_from(f.n / 8)?, 1, 1], [128, 1, 1], 0, &mut args) }
}
