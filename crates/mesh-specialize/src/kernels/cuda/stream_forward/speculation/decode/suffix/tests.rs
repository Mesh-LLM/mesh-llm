use super::{SuffixDraft, enqueue_suffix, propose};
use anyhow::{Result, bail};

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Start(u32),
    Recurse,
    Read(usize),
}

#[derive(Default)]
struct Draft {
    events: Vec<Event>,
    proposals: Vec<u32>,
    fail_at: Option<usize>,
}

impl Draft {
    fn record(&mut self, event: Event) -> Result<()> {
        self.events.push(event);
        if self.fail_at == Some(self.events.len()) {
            bail!("draft operation failed");
        }
        Ok(())
    }
}

impl SuffixDraft for Draft {
    fn start(&mut self, seed: u32) -> Result<()> {
        self.record(Event::Start(seed))
    }

    fn recurse(&mut self) -> Result<()> {
        self.record(Event::Recurse)
    }

    fn read(&mut self, count: usize) -> Result<Vec<u32>> {
        self.record(Event::Read(count))?;
        Ok(self.proposals.clone())
    }
}

#[test]
fn count_one_returns_actual_seed_without_launch_or_read() {
    let mut draft = Draft::default();

    let proposals = propose(87, 1, &mut draft).unwrap();

    assert_eq!(proposals, [87]);
    assert!(draft.events.is_empty());
}

#[test]
fn first_forward_embeds_host_seed_and_reads_only_the_device_suffix() {
    for count in 2..=4 {
        let mut draft = Draft {
            proposals: vec![5; count - 1],
            ..Draft::default()
        };

        let proposals = propose(87, count, &mut draft).unwrap();

        assert_eq!(proposals[0], 87);
        assert_eq!(&proposals[1..], vec![5; count - 1]);
        let mut events = vec![Event::Start(87)];
        events.extend((2..count).map(|_| Event::Recurse));
        events.push(Event::Read(count - 1));
        assert_eq!(draft.events, events);
    }
}

#[test]
fn invalid_count_fails_before_any_draft_operation() {
    for count in [0, 5, usize::MAX] {
        let mut draft = Draft::default();

        let result = propose(87, count, &mut draft);

        assert!(result.is_err());
        assert!(draft.events.is_empty());
    }
}

#[test]
fn errors_stop_before_reading_or_publishing_a_partial_suffix() {
    for fail_at in 1..=4 {
        let mut draft = Draft {
            proposals: vec![5; 3],
            fail_at: Some(fail_at),
            ..Draft::default()
        };

        let result = propose(87, 4, &mut draft);

        assert!(result.is_err());
        assert_eq!(draft.events.len(), fail_at);
    }
}

#[test]
fn wrong_suffix_extent_never_produces_a_proposal_batch() {
    for returned in [0, 1, 2, 4] {
        let mut draft = Draft {
            proposals: vec![5; returned],
            ..Draft::default()
        };

        let result = propose(87, 4, &mut draft);

        assert!(result.is_err());
    }
}

#[test]
fn bulk_recursion_receives_the_entire_suffix_once() {
    struct BulkDraft {
        steps: Vec<usize>,
    }
    impl SuffixDraft for BulkDraft {
        fn start(&mut self, _seed: u32) -> Result<()> {
            Ok(())
        }
        fn recurse(&mut self) -> Result<()> {
            bail!("bulk path must not recurse individually")
        }
        fn recurse_steps(&mut self, count: usize) -> Result<()> {
            self.steps.push(count);
            Ok(())
        }
        fn read(&mut self, count: usize) -> Result<Vec<u32>> {
            Ok(vec![5; count])
        }
    }
    for count in 2..=4 {
        let mut draft = BulkDraft { steps: Vec::new() };

        let proposals = propose(87, count, &mut draft).unwrap();

        assert_eq!(draft.steps, [count - 2]);
        assert_eq!(proposals, [vec![87], vec![5; count - 1]].concat());
    }
}

#[test]
fn deferred_suffix_enqueues_every_step_and_never_reads() {
    for count in 2..=4 {
        let mut draft = Draft::default();

        enqueue_suffix(87, count, &mut draft).unwrap();

        let mut events = vec![Event::Start(87)];
        events.extend((2..count).map(|_| Event::Recurse));
        assert_eq!(draft.events, events);
    }
}

#[test]
fn deferred_suffix_rejects_counts_without_a_device_suffix() {
    for count in [0, 1, 5] {
        let mut draft = Draft::default();

        assert!(enqueue_suffix(87, count, &mut draft).is_err());
        assert!(draft.events.is_empty());
    }
}
