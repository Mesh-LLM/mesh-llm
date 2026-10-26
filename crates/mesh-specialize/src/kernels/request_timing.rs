//! Injected monotonic clocks for raw-ID public-call timing, not GPU event timing.
//!
//! The caller stamps entry before request preparation and result return after typed
//! result construction, before JSON or memory reporting. Publication observations
//! and physical lifetime diagnostics do not assert cross-engine GPU equivalence.

use serde::Serialize;
use std::{error::Error, fmt, str::FromStr, sync::OnceLock, time::Instant};

#[cfg(test)]
mod tests;

/// One origin per process, shared by warmup and measured request receipts.
pub fn monotonic_now_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    u64::try_from(ORIGIN.get_or_init(Instant::now).elapsed().as_nanos())
        .expect("benchmark process lifetime exceeds the nanosecond clock range")
}

/// Process selector. Resolve once in the parent; an absent value means legacy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum BenchmarkTiming {
    #[default]
    #[serde(rename = "legacy")]
    Legacy,
    #[serde(rename = "raw-ids-v2")]
    RawIdsV2,
}

impl BenchmarkTiming {
    pub fn parse(value: Option<&str>) -> Result<Self, TimingError> {
        value.map_or(Ok(Self::Legacy), str::parse)
    }
}

impl FromStr for BenchmarkTiming {
    type Err = TimingError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "legacy" => Ok(Self::Legacy),
            "raw-ids-v2" => Ok(Self::RawIdsV2),
            _ => Err(TimingError::UnknownSelector),
        }
    }
}

/// The only contract implemented by this state machine; legacy stays untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum TimingContract {
    #[serde(rename = "raw-ids-call-return-v2")]
    RawIdsCallReturnV2,
}

/// Caller-supplied witness for this publication, not a synchronization operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompletionPolicy {
    /// Accepted IDs are host-visible; queued device maintenance may remain.
    HostObserved,
    /// Caller observed all device readers for this group complete before stamping.
    ReadersSynchronized,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CompletedGroup {
    /// Contiguous, zero-based publication ordinal, not a token ID.
    pub ordinal: usize,
    /// Total retained IDs, including this group and any retained EOS.
    pub cumulative_retained_outputs: usize,
    /// EOS or output budget ends publication. Empty terminal groups are legal.
    pub terminal: bool,
    pub completion_policy: CompletionPolicy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct TimedGroup {
    #[serde(flatten)]
    pub receipt: CompletedGroup,
    pub at_ns: u64,
}

/// All timestamps share one caller-owned monotonic origin and nanosecond unit.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct RequestTimingReport {
    pub contract: TimingContract,
    pub request_enter_ns: u64,
    pub result_return_ns: u64,
    pub request_wall_ns: u64,
    pub first_accepted_output_ns: Option<u64>,
    pub last_accepted_output_ns: Option<u64>,
    /// Engine-local attribution only, including grouped publication effects.
    pub accepted_output_wall_ns: Option<u64>,
    pub retained_outputs: usize,
    pub groups: Vec<TimedGroup>,
    pub readers_complete_ns: Option<u64>,
    pub owners_released_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimingError {
    UnknownSelector,
    NonmonotonicTimestamp { previous_ns: u64, at_ns: u64 },
    PublicationClosed,
    WrongOrdinal { expected: usize, actual: usize },
    RetainedCountDecreased,
    EmptyNonterminalGroup,
    DuplicateResultReturn,
    MissingTerminal,
    MissingResultReturn,
    DuplicateReadersComplete,
    MissingReadersComplete,
    DuplicateOwnersReleased,
}

impl fmt::Display for TimingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSelector => f.write_str("timing selector must be legacy or raw-ids-v2"),
            Self::NonmonotonicTimestamp { previous_ns, at_ns } => {
                write!(f, "timing timestamp {at_ns} precedes {previous_ns}")
            }
            Self::PublicationClosed => f.write_str("output publication is already closed"),
            Self::WrongOrdinal { expected, actual } => {
                write!(f, "expected publication ordinal {expected}, got {actual}")
            }
            Self::RetainedCountDecreased => f.write_str("retained output count decreased"),
            Self::EmptyNonterminalGroup => {
                f.write_str("nonterminal publication retained no output")
            }
            Self::DuplicateResultReturn => f.write_str("result return already recorded"),
            Self::MissingTerminal => f.write_str("result return requires terminal publication"),
            Self::MissingResultReturn => f.write_str("request has no result-return timestamp"),
            Self::DuplicateReadersComplete => f.write_str("reader completion already recorded"),
            Self::MissingReadersComplete => f.write_str("owner release requires reader completion"),
            Self::DuplicateOwnersReleased => f.write_str("owner release already recorded"),
        }
    }
}

impl Error for TimingError {}

/// Validates an event stream. Rejected events leave the state unchanged.
pub struct RequestTiming {
    contract: TimingContract,
    request_enter_ns: u64,
    last_event_ns: u64,
    groups: Vec<TimedGroup>,
    retained_outputs: usize,
    terminal: bool,
    first_accepted_output_ns: Option<u64>,
    last_accepted_output_ns: Option<u64>,
    result_return_ns: Option<u64>,
    readers_complete_ns: Option<u64>,
    owners_released_ns: Option<u64>,
}

impl RequestTiming {
    pub const fn new(contract: TimingContract, start_ns: u64) -> Self {
        Self {
            contract,
            request_enter_ns: start_ns,
            last_event_ns: start_ns,
            groups: Vec::new(),
            retained_outputs: 0,
            terminal: false,
            first_accepted_output_ns: None,
            last_accepted_output_ns: None,
            result_return_ns: None,
            readers_complete_ns: None,
            owners_released_ns: None,
        }
    }

    pub fn record_ready_group(
        &mut self,
        receipt: CompletedGroup,
        at_ns: u64,
    ) -> Result<(), TimingError> {
        self.check_time(at_ns)?;
        if self.terminal || self.result_return_ns.is_some() || self.readers_complete_ns.is_some() {
            return Err(TimingError::PublicationClosed);
        }
        if receipt.ordinal != self.groups.len() {
            return Err(TimingError::WrongOrdinal {
                expected: self.groups.len(),
                actual: receipt.ordinal,
            });
        }
        if receipt.cumulative_retained_outputs < self.retained_outputs {
            return Err(TimingError::RetainedCountDecreased);
        }
        let has_output = receipt.cumulative_retained_outputs > self.retained_outputs;
        if !has_output && !receipt.terminal {
            return Err(TimingError::EmptyNonterminalGroup);
        }
        if has_output {
            self.first_accepted_output_ns.get_or_insert(at_ns);
            self.last_accepted_output_ns = Some(at_ns);
        }
        self.groups.push(TimedGroup { receipt, at_ns });
        self.retained_outputs = receipt.cumulative_retained_outputs;
        self.terminal = receipt.terminal;
        self.last_event_ns = at_ns;
        Ok(())
    }

    pub fn record_result_return(&mut self, at_ns: u64) -> Result<(), TimingError> {
        self.check_time(at_ns)?;
        if self.result_return_ns.is_some() {
            return Err(TimingError::DuplicateResultReturn);
        }
        if !self.terminal {
            return Err(TimingError::MissingTerminal);
        }
        self.result_return_ns = Some(at_ns);
        self.last_event_ns = at_ns;
        Ok(())
    }

    /// May be recorded on an error path without a terminal group or returned result.
    pub fn record_readers_complete(&mut self, at_ns: u64) -> Result<(), TimingError> {
        self.check_time(at_ns)?;
        if self.readers_complete_ns.is_some() {
            return Err(TimingError::DuplicateReadersComplete);
        }
        self.readers_complete_ns = Some(at_ns);
        self.last_event_ns = at_ns;
        Ok(())
    }

    /// Records request-owner release only, never persistent cache/pool destruction.
    pub fn record_owners_released(&mut self, at_ns: u64) -> Result<(), TimingError> {
        self.check_time(at_ns)?;
        if self.owners_released_ns.is_some() {
            return Err(TimingError::DuplicateOwnersReleased);
        }
        if self.readers_complete_ns.is_none() {
            return Err(TimingError::MissingReadersComplete);
        }
        self.owners_released_ns = Some(at_ns);
        self.last_event_ns = at_ns;
        Ok(())
    }

    pub fn finish(self) -> Result<RequestTimingReport, TimingError> {
        let result_return_ns = self
            .result_return_ns
            .ok_or(TimingError::MissingResultReturn)?;
        Ok(RequestTimingReport {
            contract: self.contract,
            request_enter_ns: self.request_enter_ns,
            result_return_ns,
            request_wall_ns: result_return_ns - self.request_enter_ns,
            first_accepted_output_ns: self.first_accepted_output_ns,
            last_accepted_output_ns: self.last_accepted_output_ns,
            accepted_output_wall_ns: self
                .first_accepted_output_ns
                .zip(self.last_accepted_output_ns)
                .map(|(first, last)| last - first),
            retained_outputs: self.retained_outputs,
            groups: self.groups,
            readers_complete_ns: self.readers_complete_ns,
            owners_released_ns: self.owners_released_ns,
        })
    }

    fn check_time(&self, at_ns: u64) -> Result<(), TimingError> {
        if at_ns < self.last_event_ns {
            return Err(TimingError::NonmonotonicTimestamp {
                previous_ns: self.last_event_ns,
                at_ns,
            });
        }
        Ok(())
    }
}
