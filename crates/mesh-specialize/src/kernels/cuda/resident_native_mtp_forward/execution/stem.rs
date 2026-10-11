use super::super::{HIDDEN, Model};
use crate::kernels::cuda::native_mtp_q8_fc_operator::launch::{
    self as fc_launch, DeviceInputRequest as FcDeviceInput,
};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_norm::Normalized,
};
use anyhow::Result;

pub(in crate::kernels::cuda::resident_native_mtp_forward) struct Output<'ctx> {
    pub embedding: Normalized<'ctx>,
    pub hidden: Buffer<'ctx>,
    pub concatenated: Buffer<'ctx>,
    pub fc: Buffer<'ctx>,
    pub input_normalized: Buffer<'ctx>,
}

pub(in crate::kernels::cuda::resident_native_mtp_forward) fn run<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
) -> Result<Output<'a>> {
    let rows = tokens.len();
    anyhow::ensure!(matches!(rows, 1 | 5), "native stem requires T1 or T5");
    let embedding = model.embedding.run(context, module, tokens)?;
    let hidden = model
        .hidden_norm
        .run(context, module, target_hidden, rows)?;
    let fc_input = super::super::activation::concat_rows(
        context,
        module,
        &embedding.normalized,
        &hidden,
        rows,
        HIDDEN,
    )?;
    let fc = fc_launch::run_device_input(FcDeviceInput {
        context,
        module,
        resident: model.native,
        view: &model.native.views().fc,
        input: &fc_input,
        tokens: rows,
    })?;
    let input_normalized = model.input_norm.run(context, module, &fc, rows)?;
    Ok(Output {
        embedding,
        hidden,
        concatenated: fc_input,
        fc,
        input_normalized,
    })
}
