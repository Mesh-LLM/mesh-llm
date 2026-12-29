//! One ordered bidirectional stream per (loaded stage, attempt). Only the
//! opening message names the binding. No credentials or model inputs travel here.
use anyhow::{Result, ensure};
use iroh::endpoint::{RecvStream, SendStream};
use mesh_llm_plugin::stage_session::{StageOutcome, StageUsage};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::Binding;

const MAX_FRAME: usize = 4096;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Open {
    pub binding: Binding,
    pub request_id: u64,
    pub session_id: u64,
    pub work_limit: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Update {
    Extend { work_limit: u64 },
    Finish { outcome: StageOutcome },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Reply {
    Granted {
        work_limit: u64,
    },
    Finished {
        usage: StageUsage,
        outcome: StageOutcome,
    },
}

pub(super) async fn send(stream: &mut SendStream, message: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec(message)?;
    ensure!(bytes.len() <= MAX_FRAME, "oversized stage session frame");
    stream
        .write_all(&u16::try_from(bytes.len())?.to_be_bytes())
        .await?;
    stream.write_all(&bytes).await?;
    Ok(())
}

pub(super) async fn read<T: DeserializeOwned>(stream: &mut RecvStream) -> Result<T> {
    let mut header = [0; 2];
    stream.read_exact(&mut header).await?;
    let len = usize::from(u16::from_be_bytes(header));
    ensure!(
        (1..=MAX_FRAME).contains(&len),
        "invalid stage session frame length"
    );
    let mut bytes = vec![0; len];
    stream.read_exact(&mut bytes).await?;
    Ok(serde_json::from_slice(&bytes)?)
}
