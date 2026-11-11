//! `CurrentContextGuard` plus a thread-local mirror of the context pushes it made.
//!
//! Every driver wrapper enters its context around each call. When the context a
//! new guard wants is already on top of this thread's stack because an enclosing
//! guard pushed it (a whole-forward scope, an `ActiveStream`, or `launch` around
//! its profiling events), the new guard joins that push instead of pushing and
//! popping again. A mirrored frame is popped when its last holder drops, in any
//! drop order among its holders, so a joining guard keeps the context current for
//! its whole lifetime exactly like the guard that pushed it.
//!
//! The mirror is exact while every change to this thread's context stack goes
//! through these guards, LIFO across distinct contexts (the contract `pop`
//! already checks). Any anomaly (a failed or mismatched pop, or the last holder
//! of a frame that is not on top) poisons the mirror: new guards then push and
//! pop unconditionally until every mirrored frame is gone.

use super::{Api, CUDA_SUCCESS, CuContext, CuResult, check_cuda, report_cleanup_error};
use crate::kernels::driver_lifecycle::Ownership;
use anyhow::{Result, bail};
use std::{cell::RefCell, marker::PhantomData, mem, ptr, rc::Rc};

struct Frame {
    context: CuContext,
    holders: usize,
}

/// Contexts this thread's guards pushed, bottom first. Frames leave only from the
/// top and only once they have no holders, so a live guard's index stays valid.
#[derive(Default)]
struct Mirror {
    frames: Vec<Frame>,
    poisoned: bool,
}

impl Mirror {
    /// Join the top frame when it holds `context`; `None` means the caller must push.
    fn join(&mut self, context: CuContext) -> Option<usize> {
        if self.poisoned {
            return None;
        }
        let index = self.frames.len().checked_sub(1)?;
        let top = &mut self.frames[index];
        if top.context != context || top.holders == 0 {
            return None;
        }
        top.holders += 1;
        Some(index)
    }

    /// Mirror a successful driver push; `None` while poisoned leaves it unmirrored.
    fn pushed(&mut self, context: CuContext) -> Option<usize> {
        if self.poisoned {
            return None;
        }
        self.frames.push(Frame {
            context,
            holders: 1,
        });
        Some(self.frames.len() - 1)
    }

    /// Release one holder of frame `index`; `true` when the caller must pop.
    fn leave(&mut self, index: usize) -> bool {
        match self.frames.get_mut(index) {
            Some(frame) if frame.holders > 0 => {
                frame.holders -= 1;
                frame.holders == 0
            }
            _ => {
                self.poisoned = true;
                true
            }
        }
    }

    /// Record the driver pop for frame `index`; `clean` means it popped that context.
    fn popped(&mut self, index: usize, clean: bool) {
        if !clean || index + 1 != self.frames.len() {
            self.poisoned = true;
        }
        self.trim();
    }

    fn poison(&mut self) {
        self.poisoned = true;
        self.trim();
    }

    /// Drop dead top frames; an empty mirror is exact again, whatever sits below it.
    fn trim(&mut self) {
        while self.frames.last().is_some_and(|frame| frame.holders == 0) {
            self.frames.pop();
        }
        if self.frames.is_empty() {
            self.poisoned = false;
        }
    }
}

thread_local! {
    static MIRROR: RefCell<Mirror> = const {
        RefCell::new(Mirror {
            frames: Vec::new(),
            poisoned: false,
        })
    };
}

/// Run `f` on this thread's mirror, or `None` during thread-local teardown.
fn with_mirror<T>(f: impl FnOnce(&mut Mirror) -> T) -> Option<T> {
    MIRROR
        .try_with(|mirror| {
            mirror
                .try_borrow_mut()
                .ok()
                .map(|mut mirror| f(&mut mirror))
        })
        .ok()
        .flatten()
}

/// How a live guard holds its context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hold {
    Released,
    /// One holder of a mirrored frame; the last holder to leave pops it.
    Frame(usize),
    /// An unmirrored push (or adopted current context) this guard alone pops.
    Owned,
}

/// Join a mirrored push of `context`, or push it with `push`.
fn enter(context: CuContext, push: impl FnOnce() -> CuResult) -> Result<Hold> {
    if let Some(Some(index)) = with_mirror(|mirror| mirror.join(context)) {
        return Ok(Hold::Frame(index));
    }
    check_cuda(push(), "cuCtxPushCurrent_v2")?;
    Ok(match with_mirror(|mirror| mirror.pushed(context)) {
        Some(Some(index)) => Hold::Frame(index),
        _ => Hold::Owned,
    })
}

/// Release `hold`, popping with `pop` when it was the last holder of `context`.
fn leave(
    context: CuContext,
    hold: Hold,
    pop: impl FnOnce(&mut CuContext) -> CuResult,
    restore: impl FnOnce(CuContext) -> CuResult,
) -> Result<()> {
    let frame = match hold {
        Hold::Released => return Ok(()),
        Hold::Owned => None,
        Hold::Frame(index) => {
            // Without the mirror (thread teardown) behave as the pushing owner.
            if with_mirror(|mirror| mirror.leave(index)) == Some(false) {
                return Ok(());
            }
            Some(index)
        }
    };
    let mut popped = ptr::null_mut();
    let result = pop(&mut popped);
    let clean = result == CUDA_SUCCESS && popped == context;
    match frame {
        Some(index) => with_mirror(|mirror| mirror.popped(index, clean)),
        None if !clean => with_mirror(Mirror::poison),
        None => None,
    };
    check_cuda(result, "cuCtxPopCurrent_v2")?;
    if popped != context {
        if !popped.is_null() {
            // Preserve the caller's prior stack entry while reporting that our own
            // context was not on top.
            report_cleanup_error("cuCtxPushCurrent_v2 after unexpected pop", restore(popped));
        }
        bail!("cuCtxPopCurrent_v2 returned context {popped:p}, expected {context:p}");
    }
    Ok(())
}

/// Temporarily make one context current and restore the prior context on drop.
pub(in super::super) struct CurrentContextGuard<'api> {
    api: &'api Api,
    context: CuContext,
    hold: Hold,
    ownership: Option<&'api Ownership>,
    _thread_bound: PhantomData<Rc<()>>,
}

impl<'api> CurrentContextGuard<'api> {
    pub(super) fn push(
        api: &'api Api,
        context: CuContext,
        ownership: Option<&'api Ownership>,
    ) -> Result<Self> {
        let hold = enter(context, || {
            // SAFETY: The context is live for the guard's lifetime (`api` is borrowed from
            // its owning `Context`) and CUDA pushes it on this thread's stack.
            unsafe { (api.cu_ctx_push_current_v2)(context) }
        })?;
        Ok(Self {
            api,
            context,
            hold,
            ownership,
            _thread_bound: PhantomData,
        })
    }

    pub(super) fn adopt_current(api: &'api Api, context: CuContext) -> Self {
        Self {
            api,
            context,
            hold: Hold::Owned,
            ownership: None,
            _thread_bound: PhantomData,
        }
    }

    pub(super) fn pop(mut self) -> Result<()> {
        self.pop_inner()
    }

    fn pop_inner(&mut self) -> Result<()> {
        let hold = mem::replace(&mut self.hold, Hold::Released);
        let api = self.api;
        leave(
            self.context,
            hold,
            |popped| {
                // SAFETY: `popped` is writable; this guard is the last holder of its mirrored
                // push (or owns its unmirrored push), so that push is the most recent entry.
                unsafe { (api.cu_ctx_pop_current_v2)(popped) }
            },
            |popped| {
                // SAFETY: `popped` is the live context CUDA just removed from this thread's
                // stack; pushing it back restores the stack the caller observed.
                unsafe { (api.cu_ctx_push_current_v2)(popped) }
            },
        )
    }
}

impl Drop for CurrentContextGuard<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.pop_inner() {
            if let Some(ownership) = self.ownership {
                ownership.error("restore prior CUDA context", &error);
            }
            tracing::warn!(error = %error, "failed to restore prior CUDA context");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CUDA_SUCCESS, CuContext, CuResult, Hold, Mirror, enter, leave, with_mirror};
    use std::cell::{Cell, RefCell};

    const ERROR: CuResult = 201;

    fn context(id: usize) -> CuContext {
        std::ptr::without_provenance_mut(id)
    }

    /// Run `test` on a fresh thread so its thread-local mirror starts empty.
    fn isolated(test: impl FnOnce() + Send + 'static) {
        std::thread::spawn(test).join().unwrap();
    }

    /// A fake per-thread driver context stack counting push and pop calls.
    #[derive(Default)]
    struct Driver {
        stack: RefCell<Vec<CuContext>>,
        pushes: Cell<usize>,
        pops: Cell<usize>,
        fail_pop: Cell<bool>,
    }

    impl Driver {
        fn enter(&self, ctx: CuContext) -> Hold {
            enter(ctx, || {
                self.pushes.set(self.pushes.get() + 1);
                self.stack.borrow_mut().push(ctx);
                CUDA_SUCCESS
            })
            .unwrap()
        }

        fn leave(&self, ctx: CuContext, hold: Hold) -> anyhow::Result<()> {
            leave(
                ctx,
                hold,
                |popped| {
                    self.pops.set(self.pops.get() + 1);
                    if self.fail_pop.get() {
                        return ERROR;
                    }
                    *popped = self
                        .stack
                        .borrow_mut()
                        .pop()
                        .unwrap_or(std::ptr::null_mut());
                    CUDA_SUCCESS
                },
                |popped| {
                    self.stack.borrow_mut().push(popped);
                    CUDA_SUCCESS
                },
            )
        }

        fn top(&self) -> Option<CuContext> {
            self.stack.borrow().last().copied()
        }
    }

    fn mirror_state() -> (usize, bool) {
        with_mirror(|mirror| (mirror.frames.len(), mirror.poisoned)).unwrap()
    }

    #[test]
    fn nested_same_context_skips_push_and_pops_once() {
        isolated(|| {
            let driver = Driver::default();
            let outer = driver.enter(context(1));
            let inner = driver.enter(context(1));
            assert_eq!(inner, outer);
            assert_eq!((driver.pushes.get(), driver.top()), (1, Some(context(1))));
            driver.leave(context(1), inner).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (0, Some(context(1))));
            driver.leave(context(1), outer).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (1, None));
            assert_eq!(mirror_state(), (0, false));
        });
    }

    #[test]
    fn joining_guard_keeps_context_current_when_pusher_drops_first() {
        isolated(|| {
            let driver = Driver::default();
            let pusher = driver.enter(context(1));
            let joiner = driver.enter(context(1));
            driver.leave(context(1), pusher).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (0, Some(context(1))));
            driver.leave(context(1), joiner).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (1, None));
        });
    }

    #[test]
    fn distinct_contexts_nest_with_real_pushes() {
        isolated(|| {
            let driver = Driver::default();
            let a = driver.enter(context(1));
            let b = driver.enter(context(2));
            let a_again = driver.enter(context(1));
            let a_joined = driver.enter(context(1));
            assert_eq!(driver.pushes.get(), 3);
            assert_eq!(a_again, a_joined);
            assert_ne!(a, a_again);
            driver.leave(context(1), a_joined).unwrap();
            driver.leave(context(1), a_again).unwrap();
            assert_eq!(driver.top(), Some(context(2)));
            driver.leave(context(2), b).unwrap();
            driver.leave(context(1), a).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (3, None));
            assert_eq!(mirror_state(), (0, false));
        });
    }

    #[test]
    fn failed_pop_poisons_until_mirror_empties() {
        isolated(|| {
            let driver = Driver::default();
            let outer = driver.enter(context(1));
            let middle = driver.enter(context(2));
            driver.fail_pop.set(true);
            assert!(driver.leave(context(2), middle).is_err());
            driver.fail_pop.set(false);
            assert_eq!(mirror_state(), (1, true));
            // Poisoned: a guard for the mirrored top context still pushes.
            let pushes = driver.pushes.get();
            let fresh = driver.enter(context(1));
            assert_eq!((fresh, driver.pushes.get()), (Hold::Owned, pushes + 1));
            driver.leave(context(1), fresh).unwrap();
            // The failed pop left context 2 on the fake stack; the outer pop reports it.
            assert!(driver.leave(context(1), outer).is_err());
            assert_eq!(mirror_state(), (0, false));
        });
    }

    #[test]
    fn mismatched_pop_restores_stack_and_poisons() {
        isolated(|| {
            let driver = Driver::default();
            let first = driver.enter(context(1));
            let second = driver.enter(context(2));
            // Out-of-order drop across contexts pops context 2 and pushes it back.
            assert!(driver.leave(context(1), first).is_err());
            assert_eq!(driver.top(), Some(context(2)));
            assert_eq!(mirror_state(), (2, true));
            driver.leave(context(2), second).unwrap();
            assert_eq!(mirror_state(), (0, false));
        });
    }

    #[test]
    fn released_and_adopted_holds() {
        isolated(|| {
            let driver = Driver::default();
            driver.leave(context(1), Hold::Released).unwrap();
            assert_eq!(driver.pops.get(), 0);
            driver.stack.borrow_mut().push(context(3));
            driver.leave(context(3), Hold::Owned).unwrap();
            assert_eq!((driver.pops.get(), driver.top()), (1, None));
            assert_eq!(mirror_state(), (0, false));
        });
    }

    #[test]
    fn mirror_frames_are_index_stable() {
        let mut mirror = Mirror::default();
        assert_eq!(mirror.pushed(context(1)), Some(0));
        assert_eq!(mirror.pushed(context(2)), Some(1));
        assert!(mirror.leave(0));
        mirror.popped(0, true);
        assert!(mirror.poisoned);
        assert_eq!(mirror.frames.len(), 2);
        assert_eq!(mirror.join(context(2)), None);
        assert!(mirror.leave(1));
        mirror.popped(1, true);
        assert!(mirror.frames.is_empty() && !mirror.poisoned);
    }
}
