use super::super::driver::Context;

pub(super) struct Completion<'a> { context: &'a Context, armed: bool }

impl<'a> Completion<'a> {
    pub(super) const fn new(context: &'a Context) -> Self { Self { context, armed: true } }
    pub(super) fn finish(&mut self) {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.context.synchronize())) {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => std::process::exit(70),
        }
        self.armed = false;
    }
}

impl Drop for Completion<'_> {
    fn drop(&mut self) {
        if self.armed { self.finish(); }
    }
}
