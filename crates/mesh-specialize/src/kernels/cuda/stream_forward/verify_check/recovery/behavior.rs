use anyhow::Result;
use std::{error::Error, fmt};

#[derive(Debug)]
pub(crate) struct ObservedFailure(anyhow::Error);

impl fmt::Display for ObservedFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Error for ObservedFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.0.as_ref())
    }
}

pub(crate) fn failed(error: anyhow::Error) -> anyhow::Error {
    ObservedFailure(error).into()
}

pub(crate) fn observed(condition: bool, message: &str) -> Result<()> {
    match condition {
        true => Ok(()),
        false => Err(failed(anyhow::anyhow!(message.to_owned()))),
    }
}
