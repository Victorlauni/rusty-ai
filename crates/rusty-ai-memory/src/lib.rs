pub mod embedder;
pub mod error;
pub mod index;
pub mod markdown;
pub mod mcp;
pub mod ops;

pub use embedder::{
    build_embedder, build_embedder_auto, cosine_similarity, decode_f32_le, encode_f32_le,
    is_onnx_embed_compiled, probe_embedder, probe_embedder_with_opts, resolve_embedder_selection,
    Embedder, EmbedderKind, EmbedderProbe, EmbedderSelection, HashEmbedder, OnnxEmbedderConfig,
    DEFAULT_HASH_DIM, DEFAULT_ONNX_DIM, ONNX_EMBEDDER_NAME,
};
#[cfg(feature = "onnx-embed")]
pub use embedder::OnnxEmbedder;
pub use error::MemoryError;
pub use index::{
    MemoryIndex, ReindexReport, SearchHit, SearchMode, SearchResponse, RRF_K,
    SUPPORTED_INDEX_SCHEMA_VERSION, WRITE_FLOOR_KEY,
};
pub use markdown::{
    chunk_markdown, classify_memory_path, collect_memory_markdown_files,
    count_transient_status_markers, current_utc_date, current_utc_timestamp,
    current_utc_year_month, extract_transient_status_lines, has_explicit_date,
    has_imperative_keyword, has_typed_owner_prefix, is_heading_line, is_protected_line,
    protection_reason, sha256_hex, utc_timestamp_from_ms, validate_utc_date, ChunkKind, FenceState,
    MarkdownChunk, TransientExtraction, DEFAULT_MAX_WALK_DEPTH, EXCLUDED_DIRS, MEMORY_INDEX_LINE_CAP,
};
pub use mcp::{run_mcp_server, run_mcp_stdio, tool_definitions, McpContext, MCP_PROTOCOL_VERSION};
pub use ops::{
    memory_forget, memory_forget_in_file, memory_propose_identity_edit, memory_propose_note,
    memory_read, memory_record_episode, memory_update_mind_state, migrate_transient_status_lines,
    resolve_existing_confined, resolve_propose_note_target, write_lf_atomic, ForgetResult,
    MigrateStatusResult, ProposeIdentityEditRequest, ProposeIdentityEditResult, ProposeNoteRequest,
    ProposeNoteResult, ReadNoteResult, RecordEpisodeRequest, RecordEpisodeResult,
    UpdateMindStateRequest, UpdateMindStateResult,
};
