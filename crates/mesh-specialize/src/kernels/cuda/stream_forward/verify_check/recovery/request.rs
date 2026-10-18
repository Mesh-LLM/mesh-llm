use crate::kernels::stream_verify_check::recovery_capture_contract::Width;
use anyhow::{Context as _, Result, ensure};
use serde_json::Value;

pub(crate) const STORY: [u32; 106] = [
    248045, 846, 198, 7734, 264, 1248, 11, 11346, 3255, 883, 264, 324, 55965, 51624, 852, 49296,
    421, 279, 27056, 682, 20720, 87748, 310, 17199, 421, 635, 524, 2905, 13, 58737, 279, 12552, 11,
    279, 51624, 579, 7071, 13618, 11, 279, 1118, 14457, 8028, 11, 321, 1204, 279, 21831, 86582,
    888, 264, 12050, 13, 5272, 40630, 46368, 7472, 321, 20623, 13, 18037, 6849, 440, 279, 3255, 26,
    635, 524, 884, 264, 2192, 466, 866, 829, 1509, 13, 561, 3255, 1220, 381, 506, 3140, 1330,
    15706, 4105, 1248, 321, 1220, 809, 440, 279, 51624, 3154, 449, 89013, 5307, 13, 248046, 198,
    248045, 74455, 198, 248068, 271, 248069, 271,
];

pub(crate) struct Request {
    pub(crate) width: Width,
    pub(crate) tokens: Vec<u32>,
}

pub(crate) fn physical_width(summary: &Value) -> Result<Width> {
    match summary["depth"].as_u64() {
        Some(1) => Ok(Width::Two),
        Some(4) => Ok(Width::Five),
        _ => anyhow::bail!("same-verify gate supports depth1 or depth4 only"),
    }
}

pub(crate) fn admit(summary: &Value) -> Result<Request> {
    let width = physical_width(summary)?;
    let tokens: Vec<u32> = serde_json::from_value(summary["cases"][0]["verify_input"].clone())?;
    ensure!(
        summary["cases"][0]["accepted"] == 0
            && tokens.len() == width.rows()
            && tokens.first() == Some(&760)
            && tokens[1..].iter().all(|&token| token == 9663),
        "same-verify gate requires frozen actual accepted0 verify input"
    );
    if width == Width::Five {
        let pending = summary["pending_token"]
            .as_u64()
            .context("missing original pending token")?;
        let greedy = summary["reference_greedy"][0]
            .as_u64()
            .context("missing original greedy token")?;
        ensure!(
            pending == u64::from(tokens[0]) && greedy == 9662,
            "N5 verify input does not match original Case pending/wrong suffix"
        );
    }
    let prompt: Vec<u32> = serde_json::from_value(summary["prompt_token_ids"].clone())?;
    ensure!(
        prompt == STORY,
        "recovery gate requires frozen story106 token IDs"
    );
    Ok(Request { width, tokens })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> Value {
        json!({"depth": 1, "cases": [{"accepted": 0, "verify_input": [760,9663]}], "prompt_token_ids": STORY.to_vec()})
    }

    #[test]
    fn original_wrong_suffix_is_admitted() {
        let result = admit(&fixture()).unwrap();
        assert_eq!(result.width, Width::Two);
        assert_eq!(result.tokens, [760, 9663]);
    }

    #[test]
    fn depth_four_missing_case_greedy_suffix_and_changed_prompt_are_invalid() {
        let mut variants = [fixture(), fixture(), fixture(), fixture(), fixture()];
        variants[0]["depth"] = json!(4);
        variants[1]["cases"] = json!([]);
        variants[2]["cases"][0]["verify_input"] = json!([760, 9662]);
        variants[3]["prompt_token_ids"][0] = json!(1);
        variants[4]["cases"][0]["accepted"] = json!(1);
        let results = variants.map(|summary| admit(&summary));
        assert!(results.iter().all(Result::is_err));
    }

    #[test]
    fn frozen_n5_is_read_from_the_retained_original_case() {
        let original: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/KNOWLEDGE/evidence/stream-verify-graph-20261005/verify-vgb-off-20261005-k/depth4.json"
        )))
        .unwrap();
        let result = admit(&original).unwrap();
        assert_eq!(result.width, Width::Five);
        assert_eq!(result.tokens, [760, 9663, 9663, 9663, 9663]);
        assert_eq!(
            serde_json::to_value(result.tokens).unwrap(),
            original["cases"][0]["verify_input"]
        );
    }

    #[test]
    fn n5_rejects_unbound_pending_greedy_width_suffix_and_acceptance() {
        let original = json!({"depth": 4, "pending_token": 760, "reference_greedy": [9662],
            "prompt_token_ids": STORY.to_vec(), "cases": [{"accepted": 0,
                "verify_input": [760,9663,9663,9663,9663]}]});
        for (path, value) in [
            ("/pending_token", json!(761)),
            ("/reference_greedy/0", json!(9663)),
            ("/cases/0/verify_input", json!([760, 9663])),
            ("/cases/0/verify_input/1", json!(9662)),
            ("/cases/0/accepted", json!(1)),
            ("/depth", json!(2)),
            ("/prompt_token_ids/0", json!(0)),
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert!(admit(&changed).is_err(), "{path}");
        }
    }

    #[test]
    fn invalid_n5_case_reports_all_480_as_not_run() {
        use crate::kernels::stream_verify_check::recovery_report::{Report, Status};
        let summary = json!({"depth": 4, "cases": []});
        let mut report = Report::for_width(physical_width(&summary).unwrap());
        report.finish(admit(&summary).map(drop));
        assert_eq!(report.status, Status::Invalid);
        assert_eq!((report.attempted, report.not_run), (0, 480));
    }
}
