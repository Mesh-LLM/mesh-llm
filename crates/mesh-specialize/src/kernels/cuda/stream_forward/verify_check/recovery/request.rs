use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(crate) const STORY: [u32; 106] = [
    248045, 846, 198, 7734, 264, 1248, 11, 11346, 3255, 883, 264, 324, 55965, 51624, 852, 49296,
    421, 279, 27056, 682, 20720, 87748, 310, 17199, 421, 635, 524, 2905, 13, 58737, 279, 12552, 11,
    279, 51624, 579, 7071, 13618, 11, 279, 1118, 14457, 8028, 11, 321, 1204, 279, 21831, 86582,
    888, 264, 12050, 13, 5272, 40630, 46368, 7472, 321, 20623, 13, 18037, 6849, 440, 279, 3255, 26,
    635, 524, 884, 264, 2192, 466, 866, 829, 1509, 13, 561, 3255, 1220, 381, 506, 3140, 1330,
    15706, 4105, 1248, 321, 1220, 809, 440, 279, 51624, 3154, 449, 89013, 5307, 13, 248046, 198,
    248045, 74455, 198, 248068, 271, 248069, 271,
];

pub(crate) fn admit(summary: &Value) -> Result<()> {
    ensure!(
        summary["depth"] == 1,
        "same-verify gate supports depth1 only"
    );
    ensure!(
        summary["cases"][0]["accepted"] == 0
            && summary["cases"][0]["verify_input"] == json!([760, 9663]),
        "same-verify gate requires actual accepted0 W=[760,9663]"
    );
    let prompt: Vec<u32> = serde_json::from_value(summary["prompt_token_ids"].clone())?;
    ensure!(
        prompt == STORY,
        "recovery gate requires frozen story106 token IDs"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        json!({"depth": 1, "cases": [{"accepted": 0, "verify_input": [760,9663]}], "prompt_token_ids": STORY.to_vec()})
    }

    #[test]
    fn original_wrong_suffix_is_admitted() {
        let result = admit(&fixture());
        assert!(result.is_ok());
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
}
