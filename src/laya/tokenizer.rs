//! Checkpoint tokenizer with padding and truncation handled by the prompt builder.
use super::{Error, Result};
use serde_json::Value;
use std::path::Path;
use tokenizers::EncodeOptions;

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    pub cls_id: u32,
    pub sep_id: u32,
    pub pad_id: u32,
    pub mask_id: u32,
    pub mask_token: String,
}

#[cfg(test)]
pub(crate) mod tests;

fn special(config: &Value, name: &str) -> Option<String> {
    match config.get(name)? {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("content")?.as_str().map(str::to_string),
        _ => None,
    }
}

impl Tokenizer {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::from_sources(
            &std::fs::read_to_string(dir.join("tokenizer.json"))?,
            &std::fs::read_to_string(dir.join("tokenizer_config.json"))?,
        )
    }

    pub(super) fn from_sources(tokenizer: &str, config: &str) -> Result<Self> {
        // Legacy 1.0 checkpoints are upgraded in memory, leaving their files
        // untouched and keeping token IDs unchanged.
        let inner = tokenizers::from_str(tokenizer).map_err(|e| Error::Tokenizer(e.to_string()))?;
        let config: Value = serde_json::from_str(config)?;
        let id_of = |name: &str| -> Result<(String, u32)> {
            let token = special(&config, name)
                .ok_or_else(|| Error::Tokenizer(format!("missing a valid {name}")))?;
            let id = inner
                .token_to_id(&token)
                .ok_or_else(|| Error::Tokenizer(format!("missing a valid {name}")))?;
            Ok((token, id))
        };
        let cls_id = id_of("cls_token")?.1;
        let sep_id = id_of("sep_token")?.1;
        let pad_id = id_of("pad_token")?.1;
        let (mask_token, mask_id) = id_of("mask_token")?;
        Ok(Self {
            inner,
            cls_id,
            sep_id,
            pad_id,
            mask_id,
            mask_token,
        })
    }

    /// Token ids without special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let options = EncodeOptions::no_specials()
            .without_padding()
            .without_truncation();
        let mut ids = Vec::new();
        self.inner
            .encode_into(text, &options, &mut ids)
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(ids.into_iter().map(u32::from).collect())
    }
}
