use crate::command::{DynResult, print_json};
use mesh_specialize::kernels::request_sequence::{self, RequestSequence};
use serde_json::json;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};

fn parse(args: &[String]) -> DynResult<(&str, &str, &str, i32, &str)> {
    let [a, artifact, s, sequence, p, ptx, d, device, o, output] = args else {
        return Err("usage: qwen-request-sequence --artifact PATH --sequence JSON --ptx PTX --device N --output NEW_JSON".into());
    };
    if [a.as_str(), s, p, d, o] != ["--artifact", "--sequence", "--ptx", "--device", "--output"] {
        return Err("request sequence flags must follow documented order".into());
    }
    Ok((artifact, sequence, ptx, device.parse()?, output))
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let (artifact, sequence, ptx, device, output) = parse(args)?;
    let request: RequestSequence = serde_json::from_slice(&fs::read(sequence)?)?;
    request.validate()?;
    let ptx = fs::read_to_string(ptx)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let result = request_sequence::run(Path::new(artifact), &ptx, device, &request);
    let failed = result.is_err();
    let report = result
        .unwrap_or_else(|e| json!({"completed":false,"exit_code":1,"error":format!("{e:#}")}));
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    print_json(&json!({"output":output,"completed":!failed}))?;
    if failed {
        return Err("request sequence failed; inspect report".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sequence_cli_preserves_device_and_file_arguments() {
        let args = [
            "--artifact",
            "model",
            "--sequence",
            "sequence.json",
            "--ptx",
            "kernels.ptx",
            "--device",
            "1",
            "--output",
            "new.json",
        ]
        .map(String::from);
        assert_eq!(
            parse(&args).unwrap(),
            ("model", "sequence.json", "kernels.ptx", 1, "new.json")
        );
        let mut wrong = args;
        wrong.swap(0, 2);
        assert!(parse(&wrong).is_err());
    }
}
