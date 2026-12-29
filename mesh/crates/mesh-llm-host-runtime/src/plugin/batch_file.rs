//! Ending a program that was started through a batch file.
//!
//! `Command` runs a batch file, such as `npx.cmd`, in a `cmd.exe` that starts
//! the real program. Windows does not end the children of a process with it, so
//! ending the `cmd.exe` alone would leave the program running.

use process_wrap::tokio::CommandWrap;
use tokio::process::Command;

/// `command`, with everything it starts in one job when it is a batch file, so
/// that all of it ends together. Any other program is started as before, and may
/// leave a process behind on purpose.
pub(super) fn with_its_program(command: Command) -> CommandWrap {
    #[cfg(windows)]
    if is_batch_file(command.as_std().get_program()) {
        let mut command = CommandWrap::from(command);
        command
            .wrap(process_wrap::tokio::KillOnDrop)
            .wrap(process_wrap::tokio::JobObject);
        return command;
    }
    command.into()
}

#[cfg(windows)]
fn is_batch_file(program: &std::ffi::OsStr) -> bool {
    std::path::Path::new(program)
        .extension()
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("cmd") || extension.eq_ignore_ascii_case("bat")
        })
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::process::Stdio;
    use std::time::Duration;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn dropping_a_batch_file_ends_the_program_it_started() {
        let folder = tempfile::tempdir().expect("tempdir");
        let script = folder.path().join("server.CMD");
        std::fs::write(&script, "@ping -n 60 127.0.0.1\r\n").expect("write the script");
        let mut command = Command::new(&script);
        command.stdout(Stdio::piped()).kill_on_drop(true);

        let mut child = with_its_program(command).spawn().expect("start the script");
        let mut output = child.stdout().take().expect("piped output");
        output.read_u8().await.expect("ping writes");
        drop(child);

        // The pipe closes once `ping`, which would run for a minute, has ended.
        let mut rest = Vec::new();
        tokio::time::timeout(Duration::from_secs(20), output.read_to_end(&mut rest))
            .await
            .expect("ping has ended")
            .expect("read the output");
    }
}
