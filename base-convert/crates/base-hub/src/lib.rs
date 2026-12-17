//! base-hub — model hub for baseRT: resolve, download, and catalog `.base`
//! models from HuggingFace.
//!
//! Two source kinds resolve behind one [`registry::MergedRegistry`]:
//! pre-converted `.base` artifacts hosted in the basecompute HF org (fast path,
//! no local conversion), and arbitrary HF repos of source safetensors that
//! are downloaded and converted locally by `base-convert`.

pub mod cache;
pub mod catalog;
pub mod download;
pub mod fetch;
pub mod gen;
pub mod os;
pub mod parts;
pub mod registry;
pub mod scan;
pub mod update;

pub use cache::{models_dir, HubSidecar};
pub use registry::{ModelEntry, ModelRef, Registry, SourceKind};
