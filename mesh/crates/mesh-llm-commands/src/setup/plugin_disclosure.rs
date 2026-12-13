//! Setup's plugin disclosure: what setup will install, shown before anything
//! downloads — one line per member of the catalog's recommended set, with its
//! name and description, in the shape of the `npx skills` picker.
//!
//! The block is plain text so it reads the same in a pipe as on a TTY. Every
//! value comes from the catalog snapshot setup resolved: the description is
//! the entry's own, and each install takes that plugin's newest stable
//! release. Nothing is fetched or read from the machine to render it.

use mesh_llm_plugin_manager::{MemberAvailability, SetMemberStatus};

/// The members an offer can include: everything installable on this machine.
/// Unavailable members never reach the disclosure or the picker.
pub(crate) fn installable(members: &[SetMemberStatus]) -> Vec<SetMemberStatus> {
    members
        .iter()
        .filter(|member| member.availability == MemberAvailability::Available)
        .cloned()
        .collect()
}

/// The rows every shape of the disclosure shares: one line per plugin, its
/// name padded so the descriptions line up in a column.
pub(crate) fn plugin_rows(members: &[SetMemberStatus]) -> Vec<String> {
    let name_width = members.iter().map(|m| m.name.len()).max().unwrap_or(0);
    members
        .iter()
        .map(|member| format!("{:<name_width$}  {}", member.name, member.description))
        .collect()
}

/// What unattended setup prints: the disclosure, then it installs everything
/// listed. The header carries the opt-out so no second note is needed.
pub(crate) fn render(members: &[SetMemberStatus]) -> String {
    let mut block = vec![format!(
        "◆  Recommended plugins ({}) — skip all: --skip-plugin-install",
        members.len()
    )];
    for row in plugin_rows(members) {
        block.push(format!("│  {row}"));
    }
    block.join("\n")
}

/// What attended setup prints once the picker closes: the same lines with the
/// operator's choice marked, kept on screen and in the log as the record.
pub(crate) fn render_record(members: &[SetMemberStatus], checks: &[bool]) -> String {
    let mut block = vec![format!("◆  Recommended plugins ({})", members.len())];
    for (row, check) in plugin_rows(members).into_iter().zip(checks) {
        let checkbox = if *check { "◉" } else { "◯" };
        block.push(format!("│  {checkbox} {row}"));
    }
    block.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stable three-plugin fixture, independent of any published catalog.
    fn demo_members() -> Vec<SetMemberStatus> {
        vec![
            member(
                "capsules",
                "Keeps a signed, digest-only record of each request this node serves.",
            ),
            member("flash-moe", "Connects mesh-llm to a Flash-MoE endpoint."),
            member(
                "blackboard",
                "Shared mesh blackboard for agent coordination.",
            ),
        ]
    }

    fn member(name: &str, description: &str) -> SetMemberStatus {
        SetMemberStatus {
            name: name.to_string(),
            description: description.to_string(),
            availability: MemberAvailability::Available,
        }
    }

    #[test]
    fn the_disclosure_gives_each_plugin_one_line() {
        let members = demo_members();
        let text = render(&members);
        let lines: Vec<&str> = text.split('\n').collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert_eq!(
            lines[0],
            "◆  Recommended plugins (3) — skip all: --skip-plugin-install"
        );
        assert_eq!(
            lines[1],
            "│  capsules    Keeps a signed, digest-only record of each request this node serves."
        );
    }

    #[test]
    fn descriptions_line_up_across_plugins() {
        let rows = plugin_rows(&demo_members());
        assert_eq!(
            rows[0],
            "capsules    Keeps a signed, digest-only record of each request this node serves."
        );
        assert_eq!(
            rows[1],
            "flash-moe   Connects mesh-llm to a Flash-MoE endpoint."
        );
        assert_eq!(
            rows[2],
            "blackboard  Shared mesh blackboard for agent coordination."
        );
    }

    #[test]
    fn the_block_stays_simple_and_skips_source_and_privacy_lines() {
        let text = render(&demo_members());
        assert!(!text.contains("privacy:"), "{text}");
        assert!(!text.contains("from github.com"), "{text}");
        assert!(!text.contains("release"), "{text}");
        assert!(!text.contains("Install location"), "{text}");
        assert!(!text.contains("Install later with"), "{text}");
    }

    #[test]
    fn only_installable_members_are_disclosed() {
        let mut members = demo_members();
        members.push(SetMemberStatus {
            name: "windows-only".to_string(),
            description: "Not for this machine.".to_string(),
            availability: MemberAvailability::Unavailable(
                "no release for this platform".to_string(),
            ),
        });
        let offered = installable(&members);
        assert_eq!(offered.len(), 3, "{offered:?}");
        assert!(!render(&offered).contains("windows-only"));
    }

    #[test]
    fn the_record_marks_what_the_operator_kept() {
        let members = demo_members();
        let text = render_record(&members, &[true, false, true]);
        let lines: Vec<&str> = text.split('\n').collect();
        assert_eq!(lines.len(), 4, "{text}");
        assert_eq!(lines[0], "◆  Recommended plugins (3)");
        assert!(lines[1].starts_with("│  ◉ capsules"), "{text}");
        assert!(lines[2].starts_with("│  ◯ flash-moe"), "{text}");
        assert!(lines[3].starts_with("│  ◉ blackboard"), "{text}");
    }
}
