use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const SPECIAL_TOKENS: [&str; 7] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|sys|>",
    "<|user|>",
    "<|assistant|>",
    "<|sep|>",
];

#[derive(Debug, Deserialize)]
struct TokenizerPayload {
    #[serde(default)]
    merges: Vec<[u32; 2]>,
}

/// Rust implementation of GajahMada's `GNNMBPETokenizer` (`gnnm-bpe-v1`).
/// Byte-for-byte compatible with `gajahmada_ai/gnnm/tokenizer.py`.
pub struct GnnmBpeTokenizer {
    special_to_id: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    byte_offset: u32,
    merge_ranks: HashMap<(u32, u32), u32>,
    vocab_bytes: HashMap<u32, Vec<u8>>,
    chunk_re: Regex,
}

impl GnnmBpeTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read tokenizer {}: {e}", path.display()))?;
        let payload: TokenizerPayload = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid tokenizer JSON {}: {e}", path.display()))?;

        let mut special_to_id = HashMap::new();
        let mut id_to_special = HashMap::new();
        for (idx, tok) in SPECIAL_TOKENS.iter().enumerate() {
            let id = idx as u32;
            special_to_id.insert((*tok).to_string(), id);
            id_to_special.insert(id, (*tok).to_string());
        }

        let byte_offset = SPECIAL_TOKENS.len() as u32;
        let mut vocab_bytes = HashMap::with_capacity(256 + payload.merges.len());
        for b in 0u32..256u32 {
            vocab_bytes.insert(byte_offset + b, vec![b as u8]);
        }

        let base_size = byte_offset + 256;
        let mut merge_ranks = HashMap::with_capacity(payload.merges.len());
        for (step, pair) in payload.merges.iter().enumerate() {
            let a = pair[0];
            let b = pair[1];
            let new_id = base_size + step as u32;
            merge_ranks.insert((a, b), new_id);
            let mut merged = vocab_bytes
                .get(&a)
                .cloned()
                .ok_or_else(|| format!("Unknown token id {a} in BPE merge {step}"))?;
            let right = vocab_bytes
                .get(&b)
                .ok_or_else(|| format!("Unknown token id {b} in BPE merge {step}"))?;
            merged.extend_from_slice(right);
            vocab_bytes.insert(new_id, merged);
        }

        let chunk_re = Regex::new(r"\s*\S+|\s+")
            .map_err(|e| format!("Failed to compile pre-tokenizer regex: {e}"))?;

        Ok(Self {
            special_to_id,
            id_to_special,
            byte_offset,
            merge_ranks,
            vocab_bytes,
            chunk_re,
        })
    }

    pub fn bos_id(&self) -> u32 {
        *self.special_to_id.get("<|bos|>").unwrap_or(&1)
    }

    pub fn eos_id(&self) -> u32 {
        *self.special_to_id.get("<|eos|>").unwrap_or(&2)
    }

    pub fn vocab_size(&self) -> usize {
        self.byte_offset as usize + 256 + self.merge_ranks.len()
    }

    fn merge_sequence(seq: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(seq.len());
        let mut i = 0;
        while i < seq.len() {
            if i + 1 < seq.len() && seq[i] == pair.0 && seq[i + 1] == pair.1 {
                out.push(new_id);
                i += 2;
            } else {
                out.push(seq[i]);
                i += 1;
            }
        }
        out
    }

    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_offset + b as u32)
            .collect();

        if self.merge_ranks.is_empty() || ids.len() < 2 {
            return ids;
        }

        while ids.len() >= 2 {
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_id = u32::MAX;
            for win in ids.windows(2) {
                let pair = (win[0], win[1]);
                if let Some(&merged_id) = self.merge_ranks.get(&pair) {
                    if merged_id < best_id {
                        best_id = merged_id;
                        best_pair = Some(pair);
                    }
                }
            }
            match best_pair {
                Some(pair) => ids = Self::merge_sequence(&ids, pair, best_id),
                None => break,
            }
        }
        ids
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id());
        }
        if !text.is_empty() {
            if self.merge_ranks.is_empty() {
                ids.extend(text.as_bytes().iter().map(|&b| self.byte_offset + b as u32));
            } else {
                for m in self.chunk_re.find_iter(text) {
                    ids.extend(self.encode_chunk(m.as_str()));
                }
            }
        }
        if add_eos {
            ids.push(self.eos_id());
        }
        ids
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            if let Some(special) = self.id_to_special.get(&id) {
                if !skip_special_tokens {
                    buf.extend_from_slice(special.as_bytes());
                }
                continue;
            }
            if let Some(bytes) = self.vocab_bytes.get(&id) {
                buf.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bpe_without_merges() {
        let dir = std::env::temp_dir().join("opticore_tok_test.json");
        fs::write(&dir, r#"{"format":"gnnm-bpe-v1","merges":[]}"#).unwrap();
        let tok = GnnmBpeTokenizer::from_file(&dir).unwrap();
        let text = "Halo Indonesia! AI berdaulat 2026.";
        let ids = tok.encode(text, true, true);
        assert_eq!(ids.first().copied(), Some(tok.bos_id()));
        assert_eq!(ids.last().copied(), Some(tok.eos_id()));
        assert_eq!(tok.decode(&ids, true), text);
        let _ = fs::remove_file(&dir);
    }

    #[test]
    fn applies_bpe_merges_in_rank_order() {
        let dir = std::env::temp_dir().join("opticore_tok_merge_test.json");
        // 'a' = 7 + 97 = 104, 'b' = 7 + 98 = 105
        fs::write(&dir, r#"{"format":"gnnm-bpe-v1","merges":[[104,105]]}"#).unwrap();
        let tok = GnnmBpeTokenizer::from_file(&dir).unwrap();
        let ids = tok.encode("ab", false, false);
        assert_eq!(ids, vec![263]);
        assert_eq!(tok.decode(&ids, true), "ab");
        let _ = fs::remove_file(&dir);
    }
}
