//! What a GGUF's tensors weigh, by the class a planner has to place.
//!
//! `gguf.rs` walks the *metadata* and never touches a tensor: it answers what a
//! model can be asked for, which is a question about the chat template. This
//! module answers a different question - how many bytes sit in each part of the
//! model - and that is in the tensor directory, which `gguf.rs` deliberately
//! skips past (`let _tensor_count`).
//!
//! It exists because a filename cannot answer it. Measured on the two models
//! this app ships for:
//!
//! | file | tensors | experts | attention | other |
//! |---|---|---|---|---|
//! | Qwen4 35B A3B shard 1 | 911 | **87.7%** | 5.5% | 6.7% |
//! | Qwen4 35B A3B shard 2 | **1** | 0 | 0 | 100% |
//!
//! One fact follows that no name carries: the MoE experts are the overwhelming
//! majority of the Qwen weights, which is what makes demoting them to RAM worth
//! doing. A dense model has no experts at all, so a planner that keys on
//! tensor names has to treat "nothing to demote" as an ordinary answer rather
//! than a malformed file.
//!
//! # Bytes are derived, not tabulated
//!
//! The first attempt here used a table of ggml block sizes and was **62% of the
//! truth**: Q4_K is 144 bytes per 256-element block, not 84, and Q5_K is 176, not
//! 110. A planner built on that table would refuse models that fit and start
//! models that do not.
//!
//! So the block size is *derived from the file's own tensor offsets*: two
//! consecutive tensors of the same type and the same element count differ in
//! offset by exactly one tensor's worth of bytes, and dividing by the block
//! count gives the block size without knowing the format's constants. That
//! measured 22508 MiB against 22568 MiB on disk (99.7%). A type with too few
//! same-sized neighbours to derive from falls back to the table, and the
//! caller is told which types were derived.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Where a tensor belongs, for the purpose of deciding what may be demoted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorClass {
    /// `*_exps` - the routed MoE experts. Touched sparsely: 8 of 256 per token.
    Expert,
    /// Attention and indexer tensors. Touched by every token, so they belong on
    /// the fastest bus available.
    Attention,
    /// `per_layer_token_embd` - the n-gram embedding table. One tensor, and on
    /// the Qwen UD-Q4_K_M it is a whole shard to itself.
    EmbeddingTable,
    /// `*.nextn.*` - a multi-token-prediction head, present when the model can
    /// draft for itself.
    Mtp,
    /// Everything else: norms, embeddings, the shared expert, output weights.
    Other,
}

/// The bytes of one class of tensor, and how many tensors made it up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClassBytes {
    pub bytes: u64,
    pub tensors: u64,
}

/// What a GGUF's tensors weigh, by class.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorInventory {
    pub expert: ClassBytes,
    pub attention: ClassBytes,
    pub embedding_table: ClassBytes,
    pub mtp: ClassBytes,
    pub other: ClassBytes,
    /// Every tensor's bytes, however they were classified.
    pub total_bytes: u64,
    pub tensor_count: u64,
    /// The ggml type ids whose block size was derived from the file rather than
    /// taken from the fallback table, in ascending order.
    pub derived_types: Vec<u32>,
    /// The ggml type ids that had to fall back, in ascending order.
    pub tabulated_types: Vec<u32>,
    /// Every `blk.N` index a tensor named, so the layer count is the highest
    /// one plus one. Kept rather than reduced in the walk so a caller can see
    /// whether the file names blocks at all.
    pub blocks_seen: Vec<u32>,
    /// Expert bytes per block index. A planner demotes *whole layers* - the
    /// engine's `--n-cpu-moe N` keeps the first N layers' experts on the host -
    /// so an even split would be a guess about which layers are cheap.
    pub expert_bytes_by_block: Vec<(u32, u64)>,
    /// The block index that carries the `.nextn.` tensors, when the file has
    /// them. That block is the multi-token-prediction head, and its experts are
    /// used by every *draft* rather than every token.
    pub mtp_block: Option<u32>,
}

impl TensorInventory {
    /// The most transformer blocks this file's tensors name, plus one.
    ///
    /// `None` for a file that names no `blk.N.` tensor at all - which is a file
    /// whose architecture this walk cannot see, not a model with no layers.
    pub fn block_count(&self) -> Option<u32> {
        self.blocks_seen.iter().copied().max().map(|max| max + 1)
    }

    /// How many layers' experts may be demoted, counted from layer 0.
    ///
    /// Not the same as [`Self::block_count`], and not merely a tidier number.
    /// `--n-cpu-moe N` names a *prefix* of layers, so the count decides which
    /// experts leave the card - and the MTP head's block must not be one of
    /// them.
    ///
    /// Measured: demoting all 41 expert-bearing blocks instead of 40 cost
    /// **5 tok/s** (37.0 / 37.5 / 40.1 against 31.6 / 32.9) on the same file,
    /// same prompt, same cache. The head's experts are touched by every
    /// *draft*, so sending them to the host turns each draft into a round trip
    /// and gives back exactly the gain `--spec-type draft-mtp` was bought for.
    /// The head is a transformer block like any other - it carries ordinary
    /// `ffn_*_exps` tensors, not `.nextn.`-prefixed ones - so it is found by
    /// its block index rather than by its tensor names.
    pub fn expert_layers(&self) -> u32 {
        let all = self
            .expert_bytes_by_block
            .iter()
            .map(|(block, _)| block + 1)
            .max()
            .unwrap_or(0);
        let Some(head) = self.mtp_block else {
            return all;
        };
        let below_head = self
            .expert_bytes_by_block
            .iter()
            .filter(|(block, _)| *block < head)
            .map(|(block, _)| block + 1)
            .max()
            .unwrap_or(0);
        // A file whose only experts sit in the head has nothing to demote by
        // this rule, and keeping the head resident is a preference, not a
        // reason to leave 19 GiB of experts on a card that cannot hold it.
        if below_head == 0 {
            all
        } else {
            below_head
        }
    }

    /// Whether this model has experts to demote. A dense model answers `false`
    /// and that is a real answer, not a failure to parse.
    pub fn is_moe(&self) -> bool {
        self.expert.tensors > 0
    }
}

/// Fallback bytes per block, for a type with too few same-sized neighbours to
/// derive from. Values are ggml's, and every one of them is a guess this module
/// would rather not make - which is why `TensorInventory` reports which types
/// needed it.
fn fallback_bytes_per_block(kind: u32) -> f64 {
    match kind {
        // F32, F16, BF16 are not block-quantized: one element per "block".
        0 => 4.0,
        1 | 2 | 3 => 2.0,
        // Q8_0 and Q8_1: 32 elements, a scale and 32 quants.
        8 => 34.0,
        9 => 36.0,
        // The K-quants and the IQ family, 256 elements per block.
        10 => 8.0,
        11 => 10.0,
        12 => 144.0,
        13 => 176.0,
        14 => 210.0,
        15 => 96.0,
        16 => 128.0,
        17 => 170.0,
        18 => 112.0,
        19 => 84.0,
        20 => 66.0,
        21 => 72.0,
        22 => 74.0,
        23 => 136.0,
        24 => 56.0,
        25 => 44.0,
        26 => 42.0,
        27 => 40.0,
        28 => 66.0,
        29 => 68.0,
        30 => 136.0,
        // An unknown type is not a reason to panic; it is a reason to assume
        // the middle of the range and let the caller see it in `tabulated_types`.
        _ => 144.0,
    }
}

/// How many elements one block of this type holds. Everything from type 8 up is
/// block-quantized; below that one element is one "block".
fn block_elems(kind: u32) -> u64 {
    if kind < 8 {
        1
    } else if kind <= 11 {
        32
    } else {
        256
    }
}

/// Where a tensor name puts it.
fn classify(name: &str) -> TensorClass {
    if name.contains(".nextn.") {
        TensorClass::Mtp
    } else if name.contains("per_layer_token_embd") || name.contains(".ple_") {
        TensorClass::EmbeddingTable
    } else if name.contains("_exps") {
        TensorClass::Expert
    } else if name.contains("attn") || name.contains("indexer") {
        TensorClass::Attention
    } else {
        TensorClass::Other
    }
}

fn u32le(bytes: &[u8], at: &mut usize) -> Option<u32> {
    let value = u32::from_le_bytes(bytes.get(*at..*at + 4)?.try_into().ok()?);
    *at += 4;
    Some(value)
}

fn u64le(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let value = u64::from_le_bytes(bytes.get(*at..*at + 8)?.try_into().ok()?);
    *at += 8;
    Some(value)
}

fn string<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a str> {
    let length = usize::try_from(u64le(bytes, at)?).ok()?;
    let text = std::str::from_utf8(bytes.get(*at..*at + length)?).ok()?;
    *at += length;
    Some(text)
}

fn scalar_size(kind: u32) -> Option<usize> {
    Some(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

fn skip_value(bytes: &[u8], at: &mut usize, kind: u32) -> Option<()> {
    match kind {
        8 => {
            let length = usize::try_from(u64le(bytes, at)?).ok()?;
            *at += length;
        }
        9 => {
            let element = u32le(bytes, at)?;
            let count = u64le(bytes, at)?;
            skip_array(bytes, at, element, count)?;
        }
        scalar => *at += scalar_size(scalar)?,
    }
    Some(())
}

fn skip_array(bytes: &[u8], at: &mut usize, element: u32, count: u64) -> Option<()> {
    match element {
        8 => {
            for _ in 0..count {
                let length = usize::try_from(u64le(bytes, at)?).ok()?;
                *at += length;
            }
        }
        9 => {
            for _ in 0..count {
                let inner = u32le(bytes, at)?;
                let length = u64le(bytes, at)?;
                skip_array(bytes, at, inner, length)?;
            }
        }
        scalar => {
            let size = scalar_size(scalar)? as u128 * count as u128;
            *at += usize::try_from(size).ok()?;
        }
    }
    Some(())
}

/// One entry of the tensor directory.
struct TensorEntry {
    name: String,
    elements: u64,
    kind: u32,
    offset: u64,
}

/// Walk the tensor directory of a GGUF and sum its bytes by class.
///
/// `None` when the file is not a GGUF, or when the directory runs off the end of
/// the prefix that was read - a truncated file must not produce a confident
/// inventory, because a planner acts on it.
pub fn read_inventory(path: &Path) -> Option<TensorInventory> {
    let file = File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(super::gguf::HEADER_BUDGET).read_to_end(&mut bytes).ok()?;
    parse_inventory(&bytes)
}

/// Pure, so the arithmetic is a test rather than a hope.
pub fn parse_inventory(bytes: &[u8]) -> Option<TensorInventory> {
    let mut at = 0usize;
    if bytes.get(0..4)? != b"GGUF" {
        return None;
    }
    at += 4;
    let version = u32le(bytes, &mut at)?;
    if !(2..=3).contains(&version) {
        return None;
    }
    let tensor_count = u64le(bytes, &mut at)?;
    let pair_count = u64le(bytes, &mut at)?;

    // The metadata pairs come first, and they have to be walked to reach the
    // directory at all. Nothing in them is needed here, but every one must be
    // stepped over exactly, or the directory read starts in the wrong place.
    for _ in 0..pair_count {
        string(bytes, &mut at)?;
        let kind = u32le(bytes, &mut at)?;
        skip_value(bytes, &mut at, kind)?;
    }

    let mut entries = Vec::with_capacity(usize::try_from(tensor_count).ok()?);
    for _ in 0..tensor_count {
        let name = string(bytes, &mut at)?.to_string();
        let dimensions = u32le(bytes, &mut at)?;
        let mut elements = 1u64;
        for _ in 0..dimensions {
            elements = elements.checked_mul(u64le(bytes, &mut at)?)?;
        }
        let kind = u32le(bytes, &mut at)?;
        let offset = u64le(bytes, &mut at)?;
        entries.push(TensorEntry { name, elements, kind, offset });
    }

    let block_sizes = derive_block_sizes(&entries);

    let mut inventory = TensorInventory::default();
    inventory.tensor_count = tensor_count;
    let mut expert_by_block: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    for (kind, (_, derived)) in &block_sizes {
        if *derived {
            inventory.derived_types.push(*kind);
        } else {
            inventory.tabulated_types.push(*kind);
        }
    }

    for entry in &entries {
        let per_block = block_sizes
            .get(&entry.kind)
            .map(|(size, _)| *size)
            .unwrap_or_else(|| fallback_bytes_per_block(entry.kind));
        let blocks = entry.elements.div_ceil(block_elems(entry.kind));
        let bytes = (blocks as f64 * per_block) as u64;
        let class = classify(&entry.name);
        let slot = match class {
            TensorClass::Expert => &mut inventory.expert,
            TensorClass::Attention => &mut inventory.attention,
            TensorClass::EmbeddingTable => &mut inventory.embedding_table,
            TensorClass::Mtp => &mut inventory.mtp,
            TensorClass::Other => &mut inventory.other,
        };
        slot.bytes += bytes;
        slot.tensors += 1;
        inventory.total_bytes += bytes;
        if let Some(index) = block_index(&entry.name) {
            inventory.blocks_seen.push(index);
            if class == TensorClass::Expert {
                // Accumulated per *layer*, not per tensor. A layer names three
                // expert tensors - gate, up and down - so a list of one entry
                // per tensor is three times as long as the layer count, and
                // "the first 40 entries" would mean thirteen layers. That is
                // not a naming quibble: it is what made a 40-layer demotion
                // charge 13 GiB of experts to the card and zero the cache.
                *expert_by_block.entry(index).or_insert(0) += bytes;
            }
            if class == TensorClass::Mtp {
                // The head's block, kept so `expert_layers` can leave it out:
                // its experts serve every draft, and a draft that has to reach
                // the host costs more than the draft is worth.
                inventory.mtp_block = Some(inventory.mtp_block.map_or(index, |seen| seen.min(index)));
            }
        }
    }
    // `BTreeMap` iteration is already by ascending block, which is the order
    // `--n-cpu-moe` names.
    inventory.expert_bytes_by_block = expert_by_block.into_iter().collect();
    Some(inventory)
}

/// The `N` in `blk.N.…`, when the name has one.
fn block_index(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?
        .split('.')
        .next()?
        .parse::<u32>()
        .ok()
}

/// Bytes per block for every type present, and whether it was derived.
///
/// Two tensors of the same type and the same element count that sit next to
/// each other in offset differ by exactly the first one's size, so dividing by
/// its block count gives the block size. The median is taken because a file may
/// hold a pair that straddles an alignment gap.
fn derive_block_sizes(entries: &[TensorEntry]) -> BTreeMap<u32, (f64, bool)> {
    let mut by_type: BTreeMap<u32, Vec<(u64, u64)>> = BTreeMap::new();
    for entry in entries {
        by_type.entry(entry.kind).or_default().push((entry.elements, entry.offset));
    }

    let mut out = BTreeMap::new();
    for (kind, mut list) in by_type {
        list.sort_by_key(|(_, offset)| *offset);
        let mut candidates: Vec<f64> = Vec::new();
        for pair in list.windows(2) {
            let (elements, offset) = pair[0];
            let (_, next_offset) = pair[1];
            if pair[0].0 != pair[1].0 || next_offset <= offset {
                continue;
            }
            let blocks = elements.div_ceil(block_elems(kind));
            if blocks == 0 {
                continue;
            }
            candidates.push((next_offset - offset) as f64 / blocks as f64);
        }
        candidates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let derived = candidates.get(candidates.len() / 2).copied();
        match derived {
            // A derived size is only trusted when it is within reach of the
            // table: a single odd pair must not become the size of a type.
            Some(size)
                if size > 0.0
                    && (size - fallback_bytes_per_block(kind)).abs()
                        <= fallback_bytes_per_block(kind) * 2.0 =>
            {
                out.insert(kind, (size, true));
            }
            _ => {
                out.insert(kind, (fallback_bytes_per_block(kind), false));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Enough of a GGUF writer to build a tensor directory.
    struct Builder {
        bytes: Vec<u8>,
        pairs: u64,
        tensors: u64,
    }

    impl Builder {
        fn new() -> Self {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor count, patched
            bytes.extend_from_slice(&0u64.to_le_bytes()); // pair count, patched
            Self { bytes, pairs: 0, tensors: 0 }
        }

        fn text(mut self, key: &str, value: &str) -> Self {
            self.pairs += 1;
            self.bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(key.as_bytes());
            self.bytes.extend_from_slice(&8u32.to_le_bytes());
            self.bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(value.as_bytes());
            self
        }

        /// A tensor of `elements` one-dimensional elements at `offset`.
        fn tensor(mut self, name: &str, elements: u64, kind: u32, offset: u64) -> Self {
            self.tensors += 1;
            self.bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            self.bytes.extend_from_slice(name.as_bytes());
            self.bytes.extend_from_slice(&1u32.to_le_bytes()); // one dimension
            self.bytes.extend_from_slice(&elements.to_le_bytes());
            self.bytes.extend_from_slice(&kind.to_le_bytes());
            self.bytes.extend_from_slice(&offset.to_le_bytes());
            self
        }

        fn finish(mut self) -> Vec<u8> {
            self.bytes[8..16].copy_from_slice(&self.tensors.to_le_bytes());
            self.bytes[16..24].copy_from_slice(&self.pairs.to_le_bytes());
            self.bytes
        }
    }

    /// A block size is only knowable from a pair of same-type, same-size
    /// tensors. The Q4_K answer this module exists to get right is 144 bytes
    /// per 256 elements, where a plausible-looking table said 84.
    #[test]
    fn a_block_size_is_derived_from_two_neighbouring_tensors() {
        // Two Q4_K tensors of 256 elements, 144 bytes apart.
        let bytes = Builder::new()
            .text("general.architecture", "qwen4exp")
            .tensor("blk.0.attn_q.weight", 256, 12, 0)
            .tensor("blk.0.attn_k.weight", 256, 12, 144)
            .tensor("blk.0.attn_v.weight", 256, 12, 288)
            .finish();

        let inventory = parse_inventory(&bytes).expect("a well-formed directory");
        assert_eq!(inventory.derived_types, vec![12], "Q4_K was derived, not guessed");
        assert!(inventory.tabulated_types.is_empty());
        // Three tensors of one block each, 144 bytes apiece.
        assert_eq!(inventory.attention.bytes, 432);
        assert_eq!(inventory.attention.tensors, 3);
    }

    /// The case that makes the whole module worth having: a dense model has no
    /// experts, and that is an answer rather than a parse failure.
    #[test]
    fn a_dense_model_reports_no_experts_rather_than_failing() {
        let bytes = Builder::new()
            .text("general.architecture", "qwen4exp")
            .tensor("blk.0.attn_q.weight", 256, 12, 0)
            .tensor("blk.0.attn_k.weight", 256, 12, 144)
            .tensor("blk.0.ffn_gate.weight", 256, 12, 288)
            .finish();

        let inventory = parse_inventory(&bytes).expect("a dense model still parses");
        assert!(!inventory.is_moe(), "no _exps tensor means no experts to demote");
        assert_eq!(inventory.expert.tensors, 0);
        assert_eq!(inventory.expert.bytes, 0);
        assert_eq!(inventory.other.tensors, 1, "the dense FFN is not an expert");
    }

    /// The Qwen shape: experts dominate, and the n-gram table is its own class.
    #[test]
    fn an_moe_model_splits_experts_from_the_embedding_table() {
        let bytes = Builder::new()
            .tensor("blk.0.ffn_down_exps.weight", 512, 12, 0)
            .tensor("blk.0.ffn_up_exps.weight", 512, 12, 288)
            .tensor("blk.0.attn_q.weight", 256, 12, 576)
            .tensor("per_layer_token_embd.weight", 256, 12, 720)
            .tensor("blk.40.nextn.eh_proj.weight", 256, 12, 864)
            .finish();

        let inventory = parse_inventory(&bytes).expect("an MoE model parses");
        assert!(inventory.is_moe());
        assert_eq!(inventory.expert.tensors, 2);
        assert_eq!(inventory.embedding_table.tensors, 1);
        assert_eq!(inventory.mtp.tensors, 1, "an MTP head is its own class");
        assert_eq!(inventory.attention.tensors, 1);
        // 512 elements is two blocks; 2 tensors of 2 blocks each at 144.
        assert_eq!(inventory.expert.bytes, 576);
    }

    /// A file whose directory runs off the end must not yield an inventory: a
    /// planner acts on these numbers, so a confident half-read is worse than
    /// no answer.
    #[test]
    fn a_truncated_directory_yields_nothing_rather_than_a_partial_inventory() {
        let bytes = Builder::new()
            .tensor("blk.0.attn_q.weight", 256, 12, 0)
            .tensor("blk.0.attn_k.weight", 256, 12, 144)
            .finish();
        let cut = &bytes[..bytes.len() - 12];
        assert!(parse_inventory(cut).is_none(), "a cut directory is not an inventory");
    }

    #[test]
    fn a_file_that_is_not_a_gguf_is_refused() {
        assert!(parse_inventory(b"not a gguf at all").is_none());
        assert!(parse_inventory(b"").is_none());
    }

    /// The blocks a file names are the layers a planner may demote, and the MTP
    /// head names a block past the last transformer layer.
    #[test]
    fn the_block_count_reads_the_highest_block_a_tensor_names() {
        let bytes = Builder::new()
            .tensor("blk.0.attn_q.weight", 256, 12, 0)
            .tensor("blk.39.attn_q.weight", 256, 12, 144)
            .tensor("blk.40.nextn.eh_proj.weight", 256, 12, 288)
            .finish();
        let inventory = parse_inventory(&bytes).expect("it parses");
        assert_eq!(inventory.block_count(), Some(41));
    }

    /// The one check synthetic bytes cannot make: that the arithmetic this
    /// module exists for matches the real file, and that the expert share is
    /// what the planner is told it is.
    ///
    /// Ignored by default because it reads a 23 GB shard. Run it on a machine
    /// that has the model:
    ///
    /// ```text
    /// cargo test -p jynuu-core -- --ignored the_qwen_tensor_inventory
    /// ```
    #[test]
    #[ignore = "reads the real Qwen shard from ./models"]
    fn the_qwen_tensor_inventory() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let first = models.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        if !first.is_file() {
            eprintln!("{} is not on this machine", first.display());
            return;
        }
        let inventory = read_inventory(&first).expect("a GGUF tensor directory");
        let on_disk = std::fs::metadata(&first).unwrap().len();

        eprintln!(
            "tensors {}, total {} MiB vs {} MiB on disk",
            inventory.tensor_count,
            inventory.total_bytes / 1048576,
            on_disk / 1048576
        );
        eprintln!(
            "experts {} MiB ({:.1}%), attention {} MiB, embedding table {} MiB, mtp {} MiB",
            inventory.expert.bytes / 1048576,
            100.0 * inventory.expert.bytes as f64 / inventory.total_bytes as f64,
            inventory.attention.bytes / 1048576,
            inventory.embedding_table.bytes / 1048576,
            inventory.mtp.bytes / 1048576,
        );
        eprintln!("derived {:?}, tabulated {:?}", inventory.derived_types, inventory.tabulated_types);

        // The derived total has to be within a few percent of the file, or the
        // planner is sizing from a fiction.
        let ratio = inventory.total_bytes as f64 / on_disk as f64;
        assert!(
            (0.95..=1.05).contains(&ratio),
            "derived {} bytes against {} on disk is {ratio:.3}",
            inventory.total_bytes,
            on_disk
        );
        // What the whole design rests on: the experts are the bulk.
        let share = inventory.expert.bytes as f64 / inventory.total_bytes as f64;
        assert!(share > 0.7, "experts are only {share:.1}% - the planner's premise is wrong");
        assert!(inventory.is_moe());
        assert_eq!(inventory.block_count(), Some(41));

        let blocks: Vec<u32> = inventory
            .expert_bytes_by_block
            .iter()
            .map(|(block, _)| *block)
            .collect();
        let per_block_sum: u64 = inventory
            .expert_bytes_by_block
            .iter()
            .map(|(_, bytes)| *bytes)
            .sum();
        eprintln!(
            "expert-bearing blocks {} ({:?}..={:?}), mtp block {:?}, expert_layers {}, \
             head block {} MiB",
            blocks.len(),
            blocks.first(),
            blocks.last(),
            inventory.mtp_block,
            inventory.expert_layers(),
            inventory
                .expert_bytes_by_block
                .iter()
                .filter(|(block, _)| Some(*block) == inventory.mtp_block)
                .map(|(_, bytes)| *bytes)
                .sum::<u64>()
                / 1048576,
        );

        // One entry per *layer*, not per tensor: a layer names three expert
        // tensors, and a list three times too long made "the first 40" mean
        // thirteen layers and charged 13 GiB of experts to the card.
        assert_eq!(per_block_sum, inventory.expert.bytes, "per-layer bytes must add up");
        assert_eq!(blocks.len(), 41);
        // The head's block carries experts too, and it is the one block that
        // must not be demoted: 528 MiB every draft needs on the card.
        assert_eq!(inventory.mtp_block, Some(40));
        assert_eq!(inventory.expert_layers(), 40, "41 blocks carry experts, the head is not demoted");
    }

    /// A dense file: nothing to demote is an ordinary answer, not a parse
    /// failure. Built in memory, so no second model file is needed to state it.
    #[test]
    fn a_dense_model_has_no_experts_to_demote() {
        // One attention tensor, no experts: the planner's "nothing to demote"
        // path, exercised without a 35 GB download.
        let bytes = Builder::new()
            .text("general.architecture", "dense")
            .tensor("blk.0.attn_q.weight", 256, 12, 0)
            .finish();
        let inventory = parse_inventory(&bytes).expect("a GGUF tensor directory");
        assert!(!inventory.is_moe(), "dense means nothing to demote");
        assert!(inventory.expert_layers() == 0);
    }
}
