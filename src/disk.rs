//! File layout, all little endian:
//! magic (8) | metric (4) | dim (4) | count (8) | ids | vectors | checksum (8)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use crate::{FlatIndex, Metric};

const MAGIC: &[u8; 8] = b"vecflat1";
const HEADER: usize = 24;

impl FlatIndex {
    /// Writes the index to a temporary file next to `path` and renames it, so
    /// a crash leaves the old file in place.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");

        let mut file = File::create(&tmp)?;
        file.write_all(&self.encode())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        decode(&fs::read(path)?).map_err(|msg| io::Error::new(io::ErrorKind::InvalidData, msg))
    }

    // TODO: this needs a second copy of the index in memory, stream it instead
    fn encode(&self) -> Vec<u8> {
        let size = HEADER + self.ids.len() * 8 + self.data.len() * 4 + 8;
        let mut buf = Vec::with_capacity(size);
        buf.extend(MAGIC);
        let metric: u32 = match self.metric {
            Metric::L2 => 0,
            Metric::Cosine => 1,
        };
        buf.extend(metric.to_le_bytes());
        buf.extend((self.dim as u32).to_le_bytes());
        buf.extend((self.ids.len() as u64).to_le_bytes());
        buf.extend(self.ids.iter().flat_map(|id| id.to_le_bytes()));
        buf.extend(self.data.iter().flat_map(|x| x.to_le_bytes()));
        buf.extend(fnv1a(&buf).to_le_bytes());
        buf
    }
}

fn decode(bytes: &[u8]) -> Result<FlatIndex, &'static str> {
    if !bytes.starts_with(MAGIC) {
        return Err("not a vector index");
    }
    if bytes.len() < HEADER + 8 {
        return Err("file is cut off");
    }
    let (content, checksum) = bytes.split_at(bytes.len() - 8);
    if fnv1a(content) != u64_at(checksum, 0) {
        return Err("checksum does not match");
    }

    let metric = match u32_at(content, 8) {
        0 => Metric::L2,
        1 => Metric::Cosine,
        _ => return Err("unknown metric"),
    };
    let dim = u32_at(content, 12) as usize;
    if dim == 0 {
        return Err("vectors have no dimensions");
    }
    let count = u64_at(content, 16);
    let body = &content[HEADER..];
    // u128 because a made up header could overflow anything smaller.
    if count as u128 * (8 + 4 * dim as u128) != body.len() as u128 {
        return Err("size does not match the header");
    }

    let (ids, data) = body.split_at(count as usize * 8);
    let ids: Vec<u64> = ids
        .as_chunks()
        .0
        .iter()
        .map(|&b| u64::from_le_bytes(b))
        .collect();
    let data = data
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let rows: HashMap<u64, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    if rows.len() != ids.len() {
        return Err("duplicate id");
    }
    Ok(FlatIndex {
        dim,
        metric,
        ids,
        data,
        rows,
    })
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &b| {
        (hash ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_file(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("vector-db-{}-{name}", std::process::id()))
    }

    fn sample() -> FlatIndex {
        let mut index = FlatIndex::new(2, Metric::Cosine);
        index.insert(7, &[1.0, 0.5]);
        index.insert(u64::MAX, &[-2.0, 0.0]);
        index.insert(3, &[0.0, 1e-20]);
        index.remove(7);
        index
    }

    fn error(bytes: &[u8]) -> &'static str {
        decode(bytes).err().unwrap()
    }

    fn with_checksum(mut content: Vec<u8>) -> Vec<u8> {
        content.extend(fnv1a(&content).to_le_bytes());
        content
    }

    #[test]
    fn fnv_test_vectors() {
        assert_eq!(fnv1a(b""), 0xcbf29ce484222325);
        assert_eq!(fnv1a(b"a"), 0xaf63dc4c8601ec8c);
    }

    #[test]
    fn save_and_load() {
        let path = temp_file("roundtrip");
        FlatIndex::new(5, Metric::L2).save(&path).unwrap();
        assert!(FlatIndex::load(&path).unwrap().is_empty());

        let index = sample();
        index.save(&path).unwrap();
        let mut loaded = FlatIndex::load(&path).unwrap();
        fs::remove_file(&path).unwrap();

        let query = [0.3, 0.8];
        assert_eq!(loaded.search(&query, 5), index.search(&query, 5));
        assert_eq!(loaded.get(3), index.get(3));
        assert_eq!(loaded.get(7), None);
        assert!(loaded.remove(u64::MAX));
        assert_eq!(loaded.len(), 1);
    }

    #[test]
    fn missing_file() {
        let err = FlatIndex::load(temp_file("missing")).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn any_damage_is_noticed() {
        let good = sample().encode();
        for i in 0..good.len() {
            assert!(decode(&good[..i]).is_err(), "cut at {i}");
            let mut bad = good.clone();
            bad[i] ^= 1;
            assert!(decode(&bad).is_err(), "flipped bit in byte {i}");
        }
    }

    #[test]
    fn rejects_impossible_headers() {
        let mut content = sample().encode();
        content.truncate(content.len() - 8);

        let mut huge = content.clone();
        huge[16..24].fill(0xff);
        assert_eq!(
            error(&with_checksum(huge)),
            "size does not match the header"
        );

        let mut twice = content;
        twice.copy_within(HEADER..HEADER + 8, HEADER + 8);
        assert_eq!(error(&with_checksum(twice)), "duplicate id");
    }
}
