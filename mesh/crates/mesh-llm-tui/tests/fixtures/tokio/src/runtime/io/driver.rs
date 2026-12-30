//! Panics the way Tokio's I/O driver does when it cannot poll. The panic hook
//! recognizes the driver by its path, which this file shares.

pub(crate) fn fail_to_poll() -> ! {
    panic!("unexpected error when polling the I/O driver: test")
}
