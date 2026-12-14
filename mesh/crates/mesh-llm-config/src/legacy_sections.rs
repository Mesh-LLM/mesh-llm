//! Config sections that the parser consumes during migration.
//!
//! `MeshConfig::deserialize` drops these sections so a node that still carries
//! them keeps starting, which also means the parsed config holds no trace of
//! them. This probes the raw document instead, so validation can tell the
//! operator their settings are being ignored rather than silently disappear.

use crate::{ConfigDiagnostic, ConfigDiagnosticCode, ConfigDiagnosticSource, ConfigPath};

struct DiscardedSection {
    /// Top-level table the parser removes.
    section: &'static str,
    /// Where the operator's settings live now.
    guidance: &'static str,
}

/// Sections retired from the node config file. Add a row when the parser starts
/// consuming another one, so it never becomes silent.
const DISCARDED_SECTIONS: &[DiscardedSection] = &[DiscardedSection {
    section: "owner_control",
    guidance: "remove the section: Mesh no longer listens for remote administration, and the Operator plugin performs it through runtime_control.v1",
}];

/// Warn about retired sections the parser consumed, so an operator still
/// carrying them learns they no longer take effect.
pub(crate) fn discarded_legacy_section_diagnostics(
    raw_toml: Option<&str>,
) -> Vec<ConfigDiagnostic> {
    let Some(raw_toml) = raw_toml else {
        return Vec::new();
    };
    let Ok(document) = toml::from_str::<toml::Value>(raw_toml) else {
        return Vec::new();
    };
    DISCARDED_SECTIONS
        .iter()
        .filter(|discarded| document.get(discarded.section).is_some())
        .map(|discarded| {
            ConfigDiagnostic::warning(
                ConfigDiagnosticCode::RejectedField,
                ConfigDiagnosticSource::Compatibility,
                format!("legacy section [{}] is ignored", discarded.section),
            )
            .with_help(discarded.guidance)
            .at_path(ConfigPath::field(discarded.section.to_string()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConfigDiagnosticCode, ConfigDiagnosticSeverity, ConfigDiagnosticSource};

    #[test]
    fn a_present_legacy_section_produces_one_compatibility_warning() {
        let diagnostics = discarded_legacy_section_diagnostics(Some(
            "[owner_control]\nbind = \"0.0.0.0:7447\"\n",
        ));

        let [diagnostic] = diagnostics.as_slice() else {
            panic!("expected exactly one warning: {diagnostics:?}");
        };
        assert_eq!(
            diagnostic.path.as_ref().map(ConfigPath::render),
            Some("owner_control".to_string())
        );
        assert_eq!(diagnostic.code, ConfigDiagnosticCode::RejectedField);
        assert_eq!(diagnostic.severity, ConfigDiagnosticSeverity::Warning);
        assert_eq!(diagnostic.source, ConfigDiagnosticSource::Compatibility);
        assert_eq!(
            diagnostic.message,
            "legacy section [owner_control] is ignored"
        );
        assert!(
            diagnostic
                .help
                .as_deref()
                .is_some_and(|help| help.contains("runtime_control.v1"))
        );
    }

    #[test]
    fn a_document_without_legacy_sections_produces_nothing() {
        assert!(
            discarded_legacy_section_diagnostics(Some("[gpu]\nassignment = \"auto\"\n")).is_empty()
        );
        assert!(discarded_legacy_section_diagnostics(None).is_empty());
    }

    #[test]
    fn only_the_exact_section_name_is_reported() {
        assert_eq!(
            discarded_legacy_section_diagnostics(Some(
                "[owner_control]\nbind = \"0.0.0.0:7447\"\n[owner_control_extra]\nkeep = true\n"
            ))
            .len(),
            1
        );
        assert!(
            discarded_legacy_section_diagnostics(Some("[owner]\nbind = \"0.0.0.0:7447\"\n"))
                .is_empty()
        );
    }
}
