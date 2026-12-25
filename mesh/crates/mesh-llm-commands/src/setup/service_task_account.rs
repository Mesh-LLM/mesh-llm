//! The account the registered Windows scheduled task belongs to. Windows keeps
//! one task of a name for the whole machine, so on a shared PC the `mesh-llm`
//! task may run the background service of someone else.

use super::service_runner::{ServiceCommand, ServiceCommandRunner};
use super::service_templates::SERVICE_NAME;
use anyhow::Result;

/// The definition Windows keeps for the registered task. An absent task and
/// one this user may not read both give an error.
pub(crate) fn registered_task_definition(runner: &mut dyn ServiceCommandRunner) -> Result<String> {
    runner.output(&ServiceCommand::new(
        "schtasks",
        ["/Query", "/TN", SERVICE_NAME, "/XML"],
    ))
}

/// The SID of the account the task in `definition` runs as, when that is not
/// `user_sid`. `None` also when the definition names no SID: that says nothing
/// about whose task it is. Only the principal is read, since a trigger names an
/// account too, by its name.
pub(crate) fn other_task_account<'a>(definition: &'a str, user_sid: &str) -> Option<&'a str> {
    let (_, principals) = definition.split_once("<Principals>")?;
    let (principals, _) = principals.split_once("</Principals>")?;
    let (_, account) = principals.split_once("<UserId>")?;
    let (account, _) = account.split_once("</UserId>")?;
    let account = account.trim();
    (account.starts_with("S-1-") && !account.eq_ignore_ascii_case(user_sid)).then_some(account)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALICE: &str = "S-1-5-21-1111111111-2222222222-3333333333-1001";
    const BOB: &str = "S-1-5-21-1111111111-2222222222-3333333333-1002";

    /// Shaped like `schtasks /Query /XML` output, line ends included. Windows
    /// writes the trigger's account by name and the principal's by SID.
    fn definition(principal: &str) -> String {
        format!(
            "<Task>\r\r\n  <Triggers>\r\r\n    <LogonTrigger>\r\r\n      <UserId>PC\\bob</UserId>\r\r\n    </LogonTrigger>\r\r\n  </Triggers>\r\r\n  <Principals>\r\r\n    <Principal id=\"Author\">\r\r\n      {principal}\r\r\n    </Principal>\r\r\n  </Principals>\r\r\n</Task>\r\r\n"
        )
    }

    #[test]
    fn only_a_different_principal_sid_is_another_account() {
        let bobs = definition(&format!("<UserId>{BOB}</UserId>"));
        assert_eq!(other_task_account(&bobs, ALICE), Some(BOB));
        assert_eq!(other_task_account(&bobs, BOB), None);
        for unknown in [
            definition("<UserId>PC\\bob</UserId>"),
            definition("<GroupId>S-1-5-32-545</GroupId>"),
            String::new(),
        ] {
            assert_eq!(other_task_account(&unknown, ALICE), None, "{unknown}");
        }
    }
}
