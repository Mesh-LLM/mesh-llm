use super::*;
use crate::engine::{executor::Decision, prefix_cache::PrefixCache};
use std::{cell::RefCell, rc::Rc};

struct CpuCache {
    cache: PrefixCache<()>,
    identity: PrefixIdentity,
    submitted: Rc<RefCell<Vec<Vec<u32>>>>,
}

impl SerialBackend for CpuCache {
    type Work = Work;
    type Handle = (usize, bool);
    type Output = Value;
    type Receipt = ();
    type Error = anyhow::Error;

    fn submit(&mut self, work: &mut Work) -> Result<Self::Handle> {
        self.submitted.borrow_mut().push(work.tokens.clone());
        let reused = self
            .cache
            .lookup(&self.identity, &work.tokens)
            .map_or(0, |entry| entry.prefix_len);
        Ok((reused, false))
    }

    fn poll(&mut self, work: &mut Work, handle: &mut Self::Handle) -> Result<Poll<Value>> {
        if work.retire_while_pending && !handle.1 {
            ensure!(
                self.submitted.borrow().len() == 1,
                "B submitted before retirement"
            );
            self.cache.retire(&self.identity, &work.tokens)?;
            handle.1 = true;
            return Ok(Poll::Pending);
        }
        let ids = vec![work.tokens.iter().sum::<u32>(); work.outputs];
        let retirement = work.retire_while_pending.then(
            || json!({"retired_prefix_tokens":handle.0,"payload_bytes_after":self.cache.bytes()}),
        );
        Ok(Poll::Ready(json!({"prompt_token_ids":work.tokens,
            "generated_token_ids":ids,"reused_prompt_tokens":handle.0,
            "computed_prefill_tokens":work.tokens.len()-handle.0,
            "readers_after_retire":0,"retirement":retirement})))
    }

    fn finish(
        &mut self,
        _: &mut Work,
        _: &mut Self::Handle,
        _: &mut Value,
        _: Decision,
    ) -> Result<()> {
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        Ok(())
    }
}

fn request() -> RequestSequence {
    RequestSequence {
        prompts: vec![vec![1, 2, 3], vec![1, 2, 3, 4]],
        output_tokens: 2,
        capacity: 6,
        cache_entries: 1,
        cache_bytes: 1024,
        in_flight_retirement: false,
        queued_prefix_retirement: true,
    }
}

#[test]
fn queued_waiter_looks_up_cache_only_after_keeper_releases_capacity() {
    // CPU policy evidence only: no device state or model arithmetic is simulated.
    let request = request();
    let mut rows = Vec::new();
    for retire in [false, true] {
        let identity = PrefixIdentity::new("weights", "arithmetic", "bf16", "geometry").unwrap();
        let mut cache = PrefixCache::new(1, 1024).unwrap();
        cache
            .insert(identity.clone(), request.prompts[0].clone(), 16, ())
            .unwrap();
        let submitted = Rc::new(RefCell::new(Vec::new()));
        let mut executor = SerialExecutor::new(CpuCache {
            cache,
            identity,
            submitted: Rc::clone(&submitted),
        });
        let mut scheduler = Scheduler::new(nz(1).unwrap(), nz(1).unwrap(), nz(1).unwrap());

        let report = queued(&mut scheduler, &mut executor, &request, retire).unwrap();

        assert_eq!(*submitted.borrow(), request.prompts);
        assert_eq!(report["queued_waiter_id"], report["admitted_waiter_id"]);
        assert_eq!(scheduler.charged_capacity(), 0);
        assert!(!executor.has_pending_work());
        executor.drain().unwrap();
        assert!(executor.is_closed());
        rows.push(report["waiter"].clone());
    }
    assert_eq!(compare(&rows[0], &rows[1], &request).unwrap(), 0);
}

#[test]
fn comparison_rejects_missing_restore_warm_retired_path_and_bad_ids() {
    let request = request();
    let control = json!({"reused_prompt_tokens":3,"computed_prefill_tokens":1,
        "generated_token_ids":[7,8]});
    let retired = json!({"reused_prompt_tokens":0,"computed_prefill_tokens":4,
        "generated_token_ids":[7,8]});
    assert_eq!(compare(&control, &retired, &request).unwrap(), 0);
    let mut cold_control = control.clone();
    cold_control["reused_prompt_tokens"] = json!(0);
    assert!(compare(&cold_control, &retired, &request).is_err());
    for (key, value) in [
        ("reused_prompt_tokens", json!(3)),
        ("computed_prefill_tokens", json!(1)),
        ("generated_token_ids", json!([7])),
        ("generated_token_ids", json!([7, 9])),
    ] {
        let mut invalid = retired.clone();
        invalid[key] = value;
        assert!(compare(&control, &invalid, &request).is_err(), "{key}");
    }
}
