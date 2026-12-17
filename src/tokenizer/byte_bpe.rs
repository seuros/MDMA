//! GGUF byte-level BPE using the established tokenizers implementation.
use crate::gguf::GgufModel;
use std::collections::BTreeMap;
use tokenizers::models::bpe::{BPE, BpeConfig, Vocab};
use tokenizers::pipeline::{Model, NormalizerChain, PostProcessor, PreTokenizer};
use tokenizers::pre_tokenizers::{Split, SplitPattern};
use tokenizers::vocab::{AddedToken, AddedVocabulary};
use tokenizers::{RegexPattern, RegexSyntax, SplitDelimiterBehavior, Tokenizer};

const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}\p{M}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GLM4: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(super) fn from_gguf(
    g: &GgufModel,
    pieces: &[String],
    specials: &[(String, u32)],
) -> Option<Tokenizer> {
    let pattern = match g.metadata_str("tokenizer.ggml.pre")? {
        "qwen2" => QWEN2,
        "qwen35" => QWEN35,
        "glm4" => GLM4,
        _ => return None,
    };
    let vocab: Vocab = pieces
        .iter()
        .enumerate()
        .map(|(id, p)| (p.clone(), id as u32))
        .collect();
    if vocab.len() != pieces.len()
        || pieces.iter().any(String::is_empty)
        || byte_alphabet().any(|c| !vocab.contains_key(c.encode_utf8(&mut [0; 4])))
    {
        return None;
    }
    let merges = g
        .metadata_string_array("tokenizer.ggml.merges")?
        .into_iter()
        .map(|pair| {
            let (a, b) = pair.split_once(' ')?;
            if a.is_empty()
                || b.is_empty()
                || b.contains(' ')
                || !vocab.contains_key(a)
                || !vocab.contains_key(b)
                || !vocab.contains_key(&format!("{a}{b}"))
            {
                return None;
            }
            Some((a.to_owned(), b.to_owned()))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut added = AddedVocabulary::new();
    let mut special_tokens: Vec<_> = specials.iter().collect();
    special_tokens.sort_unstable_by_key(|(_, id)| *id);
    added
        .add_tokens(
            special_tokens
                .into_iter()
                .map(|(p, _)| AddedToken::from(p.clone(), true).normalized(false)),
            pieces.len(),
            |token| vocab.get(token).copied(),
            None::<&NormalizerChain<'_>>,
        )
        .ok()?;
    let mut config = BpeConfig::default();
    config.vocab = vocab;
    config.merges = merges;
    config.byte_level = true;
    let model = BPE::from_config(config).ok()?;
    // These are the patterns llama.cpp and the models' own pre-2.0
    // tokenizer.json files carry, written for Oniguruma.
    let split = Split::new(
        SplitPattern::Regex(RegexPattern::new(pattern.into(), RegexSyntax::Oniguruma)),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .ok()?;
    // Byte-level conversion belongs to the model in v1; only the regex
    // boundary split remains in the pre-tokenizer. Decode uses raw vocab bytes.
    let tokenizer = Tokenizer::from_parts(
        added,
        Vec::new(),
        None,
        PreTokenizer::Split(split),
        Model::BPE(model),
        PostProcessor::default(),
        None,
        BTreeMap::default(),
        None,
        None,
    );
    specials
        .iter()
        .all(|(p, id)| tokenizer.token_to_id(p) == Some(*id))
        .then_some(tokenizer)
}

/// GPT-2's spelling of the 256 bytes: printable ones as themselves, the other
/// 68 as U+0100 onward. A byte-level vocabulary has a piece for each.
fn byte_alphabet() -> impl Iterator<Item = char> {
    let mut shifted = '\u{100}'..;
    (0..=u8::MAX).map(move |byte| match byte {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(byte),
        _ => shifted.next().expect("68 shifted bytes"),
    })
}

#[cfg(test)]
mod tests;
