//! HF bundle tokenization through the upstream read-only tokenizer pipeline.
use super::{Result, unsupported};
use std::path::Path;
use tokenizers::{DecodeOptions, EncodeOptions};

pub(super) struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub(super) fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(error)?;
        Self::from_json(&json)
    }

    pub(super) fn from_json(json: &str) -> Result<Self> {
        let inner = tokenizers::from_str(json).map_err(error)?;
        Ok(Self { inner })
    }

    pub(super) fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub(super) fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let options = EncodeOptions::no_specials()
            .without_padding()
            .without_truncation();
        let mut ids = Vec::new();
        self.inner
            .encode_into(text, &options, &mut ids)
            .map_err(error)?;
        Ok(ids.into_iter().map(u32::from).collect())
    }

    pub(super) fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.inner
            .decode(tokens, &DecodeOptions::keep_specials())
            .map_err(error)
    }
}

fn error(error: impl std::fmt::Display) -> crate::Error {
    unsupported(format!("tokenizer: {error}"))
}
