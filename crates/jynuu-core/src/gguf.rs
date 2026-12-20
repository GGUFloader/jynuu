//! Just enough GGUF to ask a model what it can do.
//!
//! The app has to decide, before it starts an engine, whether the model in
//! front of it can be told to think less. That answer is not in the filename
//! and not in this repository: it is in the model's own chat template, which
//! llama.cpp stores as the `tokenizer.chat_template` metadata string. A
//! template that never mentions `reasoning_effort` will ignore the setting, so
//! offering it in the UI is a promise the app cannot keep - the user picks
//! "extra high", nothing changes, and the control looks broken.
//!
//! So this module reads the header. It is a metadata walk, not a loader: no
//! tensor is touched, and the whole of it is one pass over the first few
//! megabytes of a page-cached file.
//!
//! The walk has to skip values it does not care about, and those values are the
//! awkward part - `tokenizer.ggml.tokens` is an array of 150,000 strings, and a
//! parser that reads each one individually spends 150,000 syscalls getting to
//! the key it wants. Reading a prefix into memory and walking it as a slice is
//! both simpler and faster, which is why `parse_header` is pure and takes bytes.

use std::io::Read;
use std::path::Path;

/// How much of a file the header may live in.
///
/// The template is not near the front: llama.cpp writes the tokenizer arrays
/// first, and a 150k-token vocabulary puts `tokenizer.chat_template` about
/// 11 MB in. 64 MiB clears every model this app would load.
pub const HEADER_BUDGET: u64 = 64 * 1024 * 1024;

const MAGIC: &[u8; 4] = b"GGUF";

/// The GGUF metadata this app reads. Every field is optional because every
/// field is optional in the format: a hand-made GGUF may carry none of them,
/// and the caller has to cope rather than refuse the file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufHeader {
    /// `general.architecture`, e.g. `qwen4exp`.
    pub architecture: Option<String>,
    /// `general.name`, the author's name for the file.
    pub name: Option<String>,
    /// `general.size_label`, llama.cpp's human size: `35B`, `12B`, `7B`.
    pub size_label: Option<String>,
    /// `<arch>.context_length`, the context the model was trained for.
    pub context_length: Option<u32>,
    /// `<arch>.block_count`, the number of transformer layers.
    pub block_count: Option<u32>,
    /// `tokenizer.chat_template`, the Jinja the engine renders every message
    /// through. This is where a model says what it understands.
    pub chat_template: Option<String>,
}

/// Read the header of a GGUF file. `None` when the file is not a GGUF at all;
/// a truncated or partially unreadable file still yields what was readable.
pub fn read_header(path: &Path) -> Option<GgufHeader> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(HEADER_BUDGET).read_to_end(&mut bytes).ok()?;
    parse_header(&bytes)
}

/// Walk a GGUF prefix. Pure, so the format is a test rather than a hope.
pub fn parse_header(bytes: &[u8]) -> Option<GgufHeader> {
    let mut at = Cursor::new(bytes);
    if at.take(4)? != MAGIC {
        return None;
    }
    let version = at.u32()?;
    // 1 is long dead, 2 and 3 differ only in how strings are counted, and 3 is
    // what every model this app loads is written as.
    if !(2..=3).contains(&version) {
        return None;
    }
    let _tensor_count = at.u64()?;
    let pair_count = at.u64()?;

    let mut header = GgufHeader::default();
    for _ in 0..pair_count {
        // A malformed pair ends the walk rather than the read: what was found
        // before it still says what this model can be asked for.
        let Some(key) = at.string() else { break };
        let Some(kind) = at.u32() else { break };
        let Some(value) = at.value(kind) else { break };
        match key.as_str() {
            "general.architecture" => header.architecture = value.text(),
            "general.name" => header.name = value.text(),
            "general.size_label" => header.size_label = value.text(),
            "tokenizer.chat_template" => header.chat_template = value.text(),
            // Suffix matches, because the prefix is the architecture and the
            // architecture is one of the keys this walk may not have seen yet.
            _ if key.ends_with(".context_length") => {
                header.context_length = value.number().map(|n| n as u32)
            }
            _ if key.ends_with(".block_count") => {
                header.block_count = value.number().map(|n| n as u32)
            }
            _ => {}
        }
    }
    Some(header)
}

/// One metadata value, reduced to the three shapes this module can use.
enum Value {
    Text(String),
    Number(u64),
    /// Read past, deliberately. A token array is 8 MB of nothing we need.
    Other,
}

impl Value {
    fn text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    fn number(self) -> Option<u64> {
        match self {
            Self::Number(number) => Some(number),
            _ => None,
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(count)?;
        let slice = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(slice)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn string(&mut self) -> Option<String> {
        let length = usize::try_from(self.u64()?).ok()?;
        Some(String::from_utf8_lossy(self.take(length)?).into_owned())
    }

    fn value(&mut self, kind: u32) -> Option<Value> {
        match kind {
            // UINT32 and UINT64 cover every number this module reads.
            4 => self.u32().map(|number| Value::Number(number as u64)),
            10 => self.u64().map(Value::Number),
            8 => self.string().map(Value::Text),
            other => {
                self.skip(other)?;
                Some(Value::Other)
            }
        }
    }

    /// Read past a value of any type, including the arrays.
    fn skip(&mut self, kind: u32) -> Option<()> {
        match kind {
            // STRING
            8 => {
                let length = usize::try_from(self.u64()?).ok()?;
                self.take(length)?;
            }
            // ARRAY: an element type and a count, then the elements.
            9 => {
                let element = self.u32()?;
                let count = self.u64()?;
                self.skip_array(element, count)?;
            }
            scalar => {
                self.take(scalar_size(scalar)?)?;
            }
        }
        Some(())
    }

    fn skip_array(&mut self, element: u32, count: u64) -> Option<()> {
        match element {
            8 => {
                for _ in 0..count {
                    let length = usize::try_from(self.u64()?).ok()?;
                    self.take(length)?;
                }
            }
            // An array of arrays. llama.cpp does not write one today; a file
            // that does must still not send this walk off the end of its
            // buffer, so the count is walked the same way as any other.
            9 => {
                for _ in 0..count {
                    let inner = self.u32()?;
                    let length = self.u64()?;
                    self.skip_array(inner, length)?;
                }
            }
            scalar => {
                let size = scalar_size(scalar)? as u128 * count as u128;
                self.take(usize::try_from(size).ok()?)?;
            }
        }
        Some(())
    }
}

/// Bytes per fixed-width value type. `None` for a type this build does not
/// know, which ends the walk rather than guessing a length.
fn scalar_size(kind: u32) -> Option<usize> {
    Some(match kind {
        // UINT8, INT8, BOOL
        0 | 1 | 7 => 1,
        // UINT16, INT16
        2 | 3 => 2,
        // UINT32, INT32, FLOAT32
        4 | 5 | 6 => 4,
        // UINT64, INT64, FLOAT64
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Enough of a GGUF writer to build the shapes the reader has to survive.
    struct Builder {
        bytes: Vec<u8>,
        pairs: u64,
    }

    impl Builder {
        fn new() -> Self {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(MAGIC);
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes()); // no tensors
            bytes.extend_from_slice(&0u64.to_le_bytes()); // pair count, patched
            Self { bytes, pairs: 0 }
        }

        fn key(&mut self, key: &str, kind: u32) {
            self.pairs += 1;
            self.bytes
                .extend_from_slice(&(key.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(key.as_bytes());
            self.bytes.extend_from_slice(&kind.to_le_bytes());
        }

        fn text(mut self, key: &str, value: &str) -> Self {
            self.key(key, 8);
            self.bytes
                .extend_from_slice(&(value.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(value.as_bytes());
            self
        }

        fn uint32(mut self, key: &str, value: u32) -> Self {
            self.key(key, 4);
            self.bytes.extend_from_slice(&value.to_le_bytes());
            self
        }

        /// The shape that breaks a naive parser: 4,000 strings before the key
        /// this module actually wants.
        fn string_array(mut self, key: &str, values: &[String]) -> Self {
            self.key(key, 9);
            self.bytes.extend_from_slice(&8u32.to_le_bytes()); // element: string
            self.bytes
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                self.bytes
                    .extend_from_slice(&(value.len() as u64).to_le_bytes());
                self.bytes.extend_from_slice(value.as_bytes());
            }
            self
        }

        /// The other array shape: fixed-width elements, skipped by stride.
        fn floats(mut self, key: &str, values: &[f32]) -> Self {
            self.key(key, 9);
            self.bytes.extend_from_slice(&6u32.to_le_bytes()); // element: float32
            self.bytes
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                self.bytes.extend_from_slice(&value.to_le_bytes());
            }
            self
        }

        fn finish(mut self) -> Vec<u8> {
            self.bytes[16..24].copy_from_slice(&self.pairs.to_le_bytes());
            self.bytes
        }
    }

    fn template() -> &'static str {
        "{% if reasoning_effort is defined and reasoning_effort not in ['xhigh','medium','low'] %}\
         {{ raise_exception('bad effort') }}{% endif %}\
         {% if not enable_thinking %}<think></think>{% endif %}"
    }

    #[test]
    fn the_header_names_the_architecture_the_size_and_the_template() {
        let vocab: Vec<String> = (0..4_000).map(|i| format!("token{i}")).collect();
        let bytes = Builder::new()
            .text("general.architecture", "qwen4exp")
            .text("general.name", "Qwen4-35B-A3B")
            .text("general.size_label", "35B")
            .string_array("tokenizer.ggml.tokens", &vocab)
            .uint32("qwen4exp.context_length", 32_768)
            .uint32("qwen4exp.block_count", 64)
            .text("tokenizer.chat_template", template())
            .finish();

        let header = parse_header(&bytes).expect("a well-formed header");
        assert_eq!(header.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(header.size_label.as_deref(), Some("35B"));
        assert_eq!(header.context_length, Some(32_768));
        assert_eq!(header.block_count, Some(64));
        let found = header.chat_template.expect("the template survives 4,000 tokens");
        assert!(found.contains("reasoning_effort"), "the walk landed on the template");
        assert!(found.contains("enable_thinking"));
    }

    /// The architecture-prefixed keys are matched by suffix, because the
    /// architecture itself may be a pair the walk has not reached yet.
    #[test]
    fn an_architecture_key_is_matched_before_the_architecture_is_known() {
        let bytes = Builder::new()
            .uint32("llama.context_length", 8_192)
            .uint32("llama.block_count", 32)
            .text("general.architecture", "llama")
            .finish();
        let header = parse_header(&bytes).expect("a well-formed header");
        assert_eq!(header.context_length, Some(8_192));
        assert_eq!(header.block_count, Some(32));
    }

    #[test]
    fn a_file_that_is_not_a_gguf_is_refused() {
        assert!(parse_header(b"not a gguf at all, not even close").is_none());
        assert!(parse_header(b"").is_none());
        assert!(parse_header(b"GGUF").is_none(), "a magic with no version");
    }

    #[test]
    fn an_unknown_version_is_refused() {
        let mut bytes = Builder::new().finish();
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(parse_header(&bytes).is_none());
    }

    /// A file cut short is a file the app still has to be able to describe.
    #[test]
    fn a_truncated_file_keeps_what_it_read() {
        let bytes = Builder::new()
            .text("general.architecture", "qwen4exp")
            .text("general.name", "a name that will be cut off part way through")
            .finish();
        let cut = &bytes[..bytes.len() - 8];
        let header = parse_header(cut).expect("the magic was intact");
        assert_eq!(header.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(header.name, None, "the half-read pair is dropped, not invented");
    }

    /// A declared length that runs past the buffer must end the walk, not
    /// index past it.
    #[test]
    fn a_length_past_the_end_of_the_file_does_not_panic() {
        let mut bytes = Builder::new().text("general.name", "x").finish();
        // Claim the name is 4 GiB long.
        let at = bytes.len() - 9;
        bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_header(&bytes).is_some());
    }

    #[test]
    fn a_scalar_array_is_skipped_by_its_stride() {
        let bytes = Builder::new()
            .floats("tokenizer.ggml.scores", &[0.0, 0.5, -0.25])
            .text("general.architecture", "qwen4exp")
            .finish();

        let header = parse_header(&bytes).expect("a well-formed header");
        assert_eq!(
            header.architecture.as_deref(),
            Some("qwen4exp"),
            "12 bytes of floats were skipped exactly"
        );
    }

    /// The one check the synthetic files cannot make: that the model this app
    /// ships for really does declare the two switches the thinking control
    /// depends on, and that the walk reaches its template through a real
    /// 150k-token vocabulary.
    ///
    /// Ignored by default because it needs the GGUF, and `cargo test` runs with
    /// no model. Run it on a machine that has one:
    ///
    /// ```text
    /// cargo test -p jynuu-core -- --ignored the_catalogue_model
    /// ```
    #[test]
    #[ignore = "needs the catalogue GGUF on disk"]
    fn the_catalogue_model_declares_its_switches() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        let header = read_header(&path).expect("the catalogue model is readable");
        let template = header.chat_template.expect("a GGUF with no template cannot be chatted with");
        assert!(
            template.contains("reasoning_effort"),
            "the thinking control would be a dead switch on this model"
        );
        assert!(template.contains("enable_thinking"));
        assert_eq!(header.architecture.as_deref(), Some("qwen4exp"));
        assert!(header.block_count.unwrap_or(0) > 0);
    }
}
