//! Receipt digests for the committed GDN state of a raw-ID MTP benchmark.

use crate::engine::layout::Region;
use anyhow::{Result, bail};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ffi::OsStr};

const ENV: &str = "MESH_SPECIALIZE_BENCH_GDN_STATE_DIGEST";

#[cfg(target_os = "linux")]
pub(crate) fn enabled() -> Result<bool> {
    parse(std::env::var_os(ENV).as_deref())
}

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value.map(OsStr::to_str) {
        None | Some(Some("off")) => Ok(false),
        Some(Some("on")) => Ok(true),
        Some(Some(other)) => bail!("{ENV} must be off or on (found {other:?})"),
        Some(None) => bail!("{ENV} must be Unicode off or on"),
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug, Serialize)]
pub(crate) struct StateDigest {
    pub(crate) recurrent: PlaneDigests,
    pub(crate) history: PlaneDigests,
}

#[derive(Debug, Serialize)]
pub(crate) struct PlaneDigests {
    combined_sha256: String,
    per_layer_sha256: BTreeMap<String, String>,
}

pub(crate) fn digest_planes<'a>(
    regions: impl Iterator<Item = &'a Region>,
    mut read: impl FnMut(&Region, &mut [u8]) -> Result<()>,
) -> Result<PlaneDigests> {
    let mut bytes = Vec::new();
    let mut combined = Sha256::new();
    let mut per_layer_sha256 = BTreeMap::new();
    for region in regions {
        bytes.resize(usize::try_from(region.length)?, 0);
        read(region, &mut bytes)?;
        combined.update(&bytes);
        per_layer_sha256.insert(region.name.clone(), hex::encode(Sha256::digest(&bytes)));
    }
    Ok(PlaneDigests {
        combined_sha256: hex::encode(combined.finalize()),
        per_layer_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::layout::Layout;

    #[test]
    fn selector_is_strict_and_defaults_off() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for invalid in ["", "ON", "true", " on", "off "] {
            assert!(parse(Some(OsStr::new(invalid))).is_err(), "{invalid:?}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse(Some(OsStr::from_bytes(&[255]))).is_err());
        }
    }

    #[test]
    fn receipt_hashes_each_plane_and_their_concatenated_bytes() {
        let layout = Layout::new([("layer-a".into(), 1), ("layer-b".into(), 2)]).unwrap();
        let mut planes = [b"a".as_slice(), b"bc"].into_iter();
        let report = digest_planes(layout.regions.iter(), |_, bytes| {
            bytes.copy_from_slice(planes.next().unwrap());
            Ok(())
        })
        .unwrap();
        let receipt = serde_json::to_value(report).unwrap();
        assert_eq!(
            receipt,
            serde_json::json!({
                "combined_sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                "per_layer_sha256": {
                    "layer-a": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb",
                    "layer-b": "1e0bbd6c686ba050b8eb03ffeedc64fdc9d80947fce821abbe5d6dc8d252c5ac",
                },
            })
        );
    }
}
