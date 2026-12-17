//! File fetching, abstracted so tests can run without network.
//!
//! [`HfFetcher`] is the real implementation over hf-hub's blocking API. Which
//! transport a file takes is the Hub's choice, not ours: Xet-backed files go
//! through hf-xet's chunk-deduplicated CAS path, and everything else through
//! the parallel, resumable range downloader in [`crate::download`]. Neither
//! the trait nor its callers see the difference. [`MockFetcher`] copies from a
//! local fixture directory so the pull/convert pipeline can be exercised in
//! CI with no HuggingFace access.

use anyhow::{Context, Result};
use hf_hub::progress::{DownloadEvent, FileStatus, Progress, ProgressEvent, ProgressHandler};
use hf_hub::{HFClient, HFClientSync, HFRepositorySync, RepoTypeModel};
use indicatif::{ProgressBar, ProgressStyle};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

/// Download retries hf-hub performs on transient failures (peer disconnects,
/// truncated chunks — routine on multi-GB model pulls). hf-hub's own default
/// is `3`; ours is higher because a pull that dies at 90% of a 30GB artifact
/// costs far more than a few extra backoffs. The same count bounds per-chunk
/// retries in [`crate::download`]. Override with `$BASERT_HF_MAX_RETRIES`
/// (`0` disables retries).
const DEFAULT_HF_MAX_RETRIES: usize = 5;

/// Files at or above this size go through the parallel, resumable path. Below
/// it the whole transfer is shorter than one retry's backoff, so hf-hub's own
/// single-stream download (and its snapshot/symlink cache bookkeeping) is the
/// better trade — this threshold separates `config.json` from a weight shard.
const RANGED_MIN_BYTES: u64 = 32 * 1024 * 1024;

/// Send large files over Xet's CAS path instead of ranged HTTPS
/// (`$BASERT_HF_XET`).
///
/// Off by default, which is the whole point of this knob's existence rather
/// than its opposite. Xet cannot resume: hf-hub 1.0 builds its `XetSession`
/// from a default `XetConfig` and exposes no way to pass one, so there is no
/// chunk cache to pick up from, and an interrupted 20GB pull starts over.
/// Measured on the 19.8GB Qwen3.5-35B-A3B bundle: killed at 2246MiB, the next
/// attempt was 12s in with 328MiB.
///
/// It is not a speed trade either, which is what made this an easy call. Over
/// three rounds on the same link the ranged path at its defaults matched or
/// beat Xet every time (Xet 47.3 / 28.8 MiB/s; ranged 24x16MB 54.4 / 81.7).
///
/// What Xet still has is cross-model deduplication: chunks shared with
/// something already fetched do not cross the wire at all. That does not show
/// up in a cold single-model pull like the one measured, so this stays
/// available for anyone pulling a family of related bundles.
fn prefer_xet() -> bool {
    std::env::var("BASERT_HF_XET")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false)
}

/// Resolve the retry count from `$BASERT_HF_MAX_RETRIES`, falling back to
/// [`DEFAULT_HF_MAX_RETRIES`] when the var is unset or unparseable.
fn resolve_max_retries() -> usize {
    std::env::var("BASERT_HF_MAX_RETRIES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_HF_MAX_RETRIES)
}

/// Fetches model files from a remote (or, for tests, a fixture) source.
pub trait Fetcher {
    /// Download `filename` from `repo` at `revision`; returns the local path.
    fn get_file(&self, repo: &str, revision: &str, filename: &str) -> Result<PathBuf>;

    /// List the filenames available in `repo` at `revision`.
    fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<String>>;

    /// The staging directory this fetcher owns for `repo` — every byte it
    /// downloaded for that repo lives under it, and nothing else does. `None`
    /// when the fetcher serves files it does not own (fixtures, a shared
    /// cache): those must be copied on install and never deleted.
    fn staging_dir(&self, repo: &str) -> Option<PathBuf> {
        let _ = repo;
        None
    }

    /// Pin `revision` to something immutable — the commit it names on the
    /// Hub — so that a sequence of requests against a moving branch all
    /// observe one publication. Sources with no such notion return the
    /// revision unchanged.
    fn resolve_revision(&self, repo: &str, revision: &str) -> Result<String> {
        let _ = repo;
        Ok(revision.to_string())
    }

    /// A stable identifier for the *content* of `filename` at `revision` —
    /// the LFS sha256 on the Hub — or `None` when the source has no such
    /// notion (fixtures). Lets a multi-file install notice that a file it
    /// already consumed has since been replaced under the same name.
    fn content_id(&self, repo: &str, revision: &str, filename: &str) -> Result<Option<String>> {
        let _ = (repo, revision, filename);
        Ok(None)
    }

    /// Read `range` of `filename` without downloading the rest.
    ///
    /// A `.base` header is a 16-byte prefix plus a JSON blob, both at the front
    /// of a file that may be tens of gigabytes. Two ranged reads are what let
    /// [`crate::scan`] learn a published bundle's arch and backend without
    /// fetching the bundle.
    fn read_range(
        &self,
        repo: &str,
        revision: &str,
        filename: &str,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>> {
        let _ = (repo, revision, filename, range);
        anyhow::bail!("this fetcher cannot read byte ranges")
    }
}

/// Terminal progress for one hf-hub-driven download.
///
/// Two event families have to land on the same bar. Plain HTTPS transfers
/// report per-file deltas ([`DownloadEvent::Progress`], only the files whose
/// counters moved), so the running total is a sum over remembered per-file
/// positions. Xet transfers report one aggregate for the in-flight batch with
/// no per-file breakdown ([`DownloadEvent::AggregateProgress`]), which sets
/// the position directly. A download uses one family or the other, never both.
///
/// hf-hub calls handlers from its transfer threads and forbids blocking, so
/// the state is a plain mutex held only long enough to update counters.
struct BarProgress {
    label: String,
    state: Mutex<BarState>,
}

#[derive(Default)]
struct BarState {
    bar: Option<ProgressBar>,
    /// Latest `bytes_completed` per file, for summing HTTPS deltas.
    per_file: HashMap<String, u64>,
}

impl BarProgress {
    fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            state: Mutex::new(BarState::default()),
        }
    }
}

/// Shared bar rendering, so the hf-hub-driven and range-driven paths look
/// identical to whoever is watching the pull.
pub(crate) fn bar_style() -> ProgressStyle {
    ProgressStyle::with_template(
        "{msg:.bold} [{bar:30}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})",
    )
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .progress_chars("=> ")
}

impl ProgressHandler for BarProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        // A poisoned mutex here means a previous callback panicked; progress
        // display is not worth propagating that into the transfer.
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        match event {
            DownloadEvent::Start { total_bytes, .. } => {
                let bar = ProgressBar::new(*total_bytes);
                bar.set_style(bar_style());
                bar.set_message(self.label.clone());
                state.bar = Some(bar);
            }
            DownloadEvent::Progress { files } => {
                for f in files {
                    // A `Complete` file with an unknown size (a cache hit) must
                    // not rewind the sum to zero.
                    let done = match f.status {
                        FileStatus::Complete if f.total_bytes == 0 => {
                            *state.per_file.get(&f.filename).unwrap_or(&0)
                        }
                        FileStatus::Complete => f.total_bytes,
                        _ => f.bytes_completed,
                    };
                    state.per_file.insert(f.filename.clone(), done);
                }
                let total: u64 = state.per_file.values().sum();
                if let Some(bar) = &state.bar {
                    bar.set_position(total);
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => {
                if let Some(bar) = &state.bar {
                    // The xet batch total is authoritative once it is known:
                    // dedup means fewer bytes cross the wire than HEAD implied.
                    if *total_bytes > 0 {
                        bar.set_length(*total_bytes);
                    }
                    bar.set_position(*bytes_completed);
                }
            }
            DownloadEvent::Complete => {
                if let Some(bar) = state.bar.take() {
                    bar.finish_and_clear();
                }
            }
        }
    }
}

/// The Hub token, if any: `$HF_TOKEN`, the legacy `$HUGGING_FACE_HUB_TOKEN`,
/// the file `$HF_TOKEN_PATH` names, then the cached login under `$HF_HOME`
/// (default `~/.cache/huggingface`). The same order hf-hub uses, spelled
/// out here because the raw tree listing below is not an hf-hub call.
pub(crate) fn resolve_token() -> Option<String> {
    let from_env = |k: &str| std::env::var(k).ok().filter(|s| !s.trim().is_empty());
    if let Some(t) = from_env("HF_TOKEN").or_else(|| from_env("HUGGING_FACE_HUB_TOKEN")) {
        return Some(t.trim().to_string());
    }
    let path = std::env::var_os("HF_TOKEN_PATH")
        .map(PathBuf::from)
        .or_else(|| hf_home().map(|h| h.join("token")))?;
    std::fs::read_to_string(path)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Where the cached login lives, in hf-hub's own order: `$HF_HOME`, then
/// `$XDG_CACHE_HOME/huggingface`, then `~/.cache/huggingface`.
fn hf_home() -> Option<PathBuf> {
    hf_home_from(
        std::env::var_os("HF_HOME").map(PathBuf::from),
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from),
        dirs::home_dir(),
    )
}

fn hf_home_from(
    hf_home: Option<PathBuf>,
    xdg_cache: Option<PathBuf>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    let nonempty = |p: PathBuf| (!p.as_os_str().is_empty()).then_some(p);
    hf_home
        .and_then(nonempty)
        .or_else(|| xdg_cache.and_then(nonempty).map(|x| x.join("huggingface")))
        .or_else(|| home.map(|h| h.join(".cache").join("huggingface")))
}

/// Hub API base. `$HF_ENDPOINT` redirects everything at a mirror, the same
/// variable hf-hub honors for downloads.
pub(crate) fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// One file in a repo tree, as the Hub's own JSON describes it.
///
/// Read raw rather than through hf-hub's typed listing: that type expects
/// `sha256`/`pointer_size` under `lfs` while the Hub sends `oid`/`pointerSize`,
/// so the LFS hash — the one number that identifies a part's bytes — always
/// came back `None` and routing fell back to the git object id, which is
/// not a hash anything can check a download against.
#[derive(Debug, Clone)]
pub(crate) struct TreeEntry {
    pub path: String,
    /// Size of the content (the LFS payload where there is one).
    pub size: u64,
    /// The git object id — a sha1 over the pointer, not the content.
    pub git_oid: String,
    /// sha256 of the content, for LFS-backed files.
    pub lfs_sha256: Option<String>,
    /// Served through Xet.
    pub xet: bool,
}

/// Parse one page of `/api/models/<repo>/tree/<rev>` into file entries.
pub(crate) fn parse_tree(body: &str) -> Result<Vec<TreeEntry>> {
    let entries: Vec<serde_json::Value> =
        serde_json::from_str(body).context("parsing the tree listing")?;
    Ok(entries
        .iter()
        .filter(|e| e.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|e| {
            let path = e.get("path")?.as_str()?.to_string();
            let git_oid = e.get("oid")?.as_str()?.to_string();
            let lfs = e.get("lfs").filter(|l| !l.is_null());
            Some(TreeEntry {
                size: lfs
                    .and_then(|l| l.get("size"))
                    .or_else(|| e.get("size"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
                lfs_sha256: lfs
                    .and_then(|l| l.get("oid"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                xet: e.get("xetHash").is_some_and(|x| !x.is_null()),
                git_oid,
                path,
            })
        })
        .collect())
}

/// What a pinned revision may be: the commit the Hub reports for the
/// requested one, or the requested one itself when it is already a commit
/// id. A branch that resolves to nothing usable is refused rather than
/// handed on as if it were immutable — everything after the pin assumes it
/// cannot move.
pub(crate) fn pinned_revision(requested: &str, sha: Option<String>) -> Result<String> {
    let is_commit = |s: &str| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit());
    match sha {
        Some(sha) if is_commit(&sha) => Ok(sha),
        _ if is_commit(requested) => Ok(requested.to_string()),
        other => anyhow::bail!(
            "the Hub did not resolve {requested:?} to a commit (got {other:?}); pass a commit id as the revision"
        ),
    }
}

/// `revision` as one URL path segment: a ref like `feature/foo` or
/// `release#1` must not become a sub-path or a fragment.
pub(crate) fn encode_segment(s: &str) -> String {
    use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
    const KEEP: &AsciiSet = &NON_ALPHANUMERIC
        .remove(b'-')
        .remove(b'_')
        .remove(b'.')
        .remove(b'~');
    utf8_percent_encode(s, KEEP).to_string()
}

/// The whole tree of `repo` at `revision`, following the Hub's `Link`
/// pagination.
pub(crate) fn fetch_tree(repo: &str, revision: &str) -> Result<Vec<TreeEntry>> {
    let url = Some(format!(
        "{}/api/models/{repo}/tree/{}?recursive=true",
        endpoint(),
        encode_segment(revision)
    ));
    let token = resolve_token();
    // The same bounded reads the download client gets: a mirror that sends
    // headers and then goes quiet must fail, not hang the pull before it
    // starts.
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(crate::download::read_timeout()))
        .timeout_recv_body(Some(crate::download::read_timeout()))
        .build()
        .into();
    collect_pages(url, |u| {
        let mut req = agent.get(u);
        if let Some(t) = &token {
            req = req.header("Authorization", &format!("Bearer {t}"));
        }
        let resp = req
            .call()
            .with_context(|| format!("listing files in {repo}@{revision}"))?;
        let next = resp
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(crate::scan::parse_next_link);
        let body = resp
            .into_body()
            .read_to_string()
            .with_context(|| format!("reading the file listing for {repo}@{revision}"))?;
        Ok((parse_tree(&body)?, next))
    })
}

/// The commit that last changed a file, as the Hub's expanded listing names
/// it: what an update notice says changed, and when.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileCommit {
    pub id: String,
    pub title: String,
    /// As the Hub writes it (RFC 3339, UTC).
    pub date: String,
}

/// One `.base` as a repo publishes it now: what an installed copy is compared
/// against ([`crate::update`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedFile {
    pub size: u64,
    /// sha256 of the content; `None` for a file git stores inline.
    pub sha256: Option<String>,
    pub last_commit: Option<FileCommit>,
    /// For a bundle published in parts (`<name>.base.part-NNN`): the sha256
    /// of each part, in byte order. `size` and `sha256` are then the whole
    /// file's, as the manifest beside the parts states them (the Hub has no
    /// hash of the whole), and `last_commit` is the latest of the parts'.
    pub parts_sha256: Option<Vec<String>>,
}

/// One part of a split bundle, as a listing names it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ListedPart {
    path: String,
    sha256: Option<String>,
    last_commit: Option<FileCommit>,
}

/// What an expanded listing holds under one `.base` name: the file itself,
/// or the parts it is published in.
#[derive(Debug, Default)]
struct Listed {
    whole: Option<PublishedFile>,
    parts: std::collections::BTreeMap<u32, ListedPart>,
    /// An index two files claim (`part-000` and `part-0000`).
    doubled: Option<u32>,
}

impl Listed {
    /// Take what one page of an expanded listing
    /// (`/tree/<rev>/<dir>?expand=true`, which adds `lastCommit` to each
    /// file) says of `path`.
    fn add_page(&mut self, body: &str, path: &str) -> Result<()> {
        let entries: Vec<serde_json::Value> =
            serde_json::from_str(body).context("parsing the tree listing")?;
        let text =
            |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
        for e in &entries {
            if e.get("type").and_then(|t| t.as_str()) != Some("file") {
                continue;
            }
            let Some(p) = e.get("path").and_then(|p| p.as_str()) else {
                continue;
            };
            let part = crate::parts::split_part_name(p)
                .filter(|(name, _)| name == path)
                .map(|(_, idx)| idx);
            if p != path && part.is_none() {
                continue;
            }
            let lfs = e.get("lfs").filter(|l| !l.is_null());
            let sha256 = lfs.and_then(|l| text(l, "oid"));
            let last_commit = e.get("lastCommit").filter(|c| !c.is_null()).and_then(|c| {
                Some(FileCommit {
                    id: text(c, "id")?,
                    title: text(c, "title").unwrap_or_default(),
                    date: text(c, "date").unwrap_or_default(),
                })
            });
            match part {
                Some(idx) => {
                    let listed = ListedPart {
                        path: p.to_string(),
                        sha256,
                        last_commit,
                    };
                    if self.parts.insert(idx, listed).is_some() {
                        self.doubled = Some(idx);
                    }
                }
                None => {
                    self.whole = Some(PublishedFile {
                        size: lfs
                            .and_then(|l| l.get("size"))
                            .or_else(|| e.get("size"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                        sha256,
                        last_commit,
                        parts_sha256: None,
                    })
                }
            }
        }
        Ok(())
    }

    /// The listed parts as the bundle `manifest` describes: the whole file's
    /// size and hash from the manifest, once the listing agrees with it part
    /// by part (names, count, and the Hub's own hash of each). An error when
    /// they disagree: a publish under way, or a manifest left behind.
    fn split(self, manifest: &crate::parts::Manifest) -> Result<PublishedFile> {
        if let Some(idx) = self.doubled {
            anyhow::bail!("part {idx:03} is listed twice");
        }
        if let Some((want, _)) = (0u32..)
            .zip(self.parts.keys())
            .find(|(want, have)| *have != want)
        {
            anyhow::bail!("the part set is missing part {want:03}");
        }
        let paths: Vec<String> = self.parts.values().map(|p| p.path.clone()).collect();
        manifest.check_against(&paths)?;
        for (listed, stated) in self.parts.values().zip(&manifest.parts) {
            if let Some(have) = &listed.sha256 {
                if !have.eq_ignore_ascii_case(&stated.sha256) {
                    anyhow::bail!(
                        "{} is {have} on the Hub but the manifest says {}",
                        listed.path,
                        stated.sha256
                    );
                }
            }
        }
        Ok(PublishedFile {
            size: manifest.size,
            sha256: Some(manifest.sha256.to_ascii_lowercase()),
            // RFC 3339 in UTC, as the Hub writes it, sorts as text
            last_commit: self
                .parts
                .into_values()
                .filter_map(|p| p.last_commit)
                .max_by(|a, b| a.date.cmp(&b.date)),
            parts_sha256: Some(
                manifest
                    .part_ids()
                    .iter()
                    .map(|s| s.to_ascii_lowercase())
                    .collect(),
            ),
        })
    }
}

/// The entry for `path` itself in one page of an expanded listing.
#[cfg(test)]
pub(crate) fn parse_published(body: &str, path: &str) -> Result<Option<PublishedFile>> {
    let mut listed = Listed::default();
    listed.add_page(body, path)?;
    Ok(listed.whole)
}

/// `a/b c.base` as URL path segments: `/a/b%20c.base`.
fn encode_path(path: &str) -> String {
    path.split('/')
        .map(|seg| format!("/{}", encode_segment(seg)))
        .collect()
}

/// `path` in `repo` at `revision` as published now, with the commit that last
/// changed it: one expanded listing of its directory and, for a bundle
/// published in parts, the manifest beside them. `timeout` bounds all of it
/// together, every page and every body. `None` when the repo holds no such
/// file, or holds parts of it a pull could not install now (no manifest, or
/// one the listing disagrees with).
pub fn published_file(
    repo: &str,
    revision: &str,
    path: &str,
    timeout: Duration,
) -> Result<Option<PublishedFile>> {
    published_file_from(
        &endpoint(),
        resolve_token().as_deref(),
        repo,
        revision,
        path,
        timeout,
    )
}

/// [`published_file`] asked of the Hub at `endpoint` (a mirror, or a test's
/// [`MockHub`]), with `token` when the repo needs one.
pub fn published_file_from(
    endpoint: &str,
    token: Option<&str>,
    repo: &str,
    revision: &str,
    path: &str,
    timeout: Duration,
) -> Result<Option<PublishedFile>> {
    let deadline = std::time::Instant::now() + timeout;
    let agent: ureq::Agent = ureq::Agent::config_builder().build().into();
    // One request inside what is left of `timeout`: connecting, the answer
    // and reading its body all count, so a slow Hub cannot spend the budget
    // once per page. `limit` caps the body.
    let get =
        |url: &str, limit: u64| -> std::result::Result<(Option<String>, String), ureq::Error> {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(ureq::Error::Timeout(ureq::Timeout::Global));
            }
            let mut req = agent.get(url).config().timeout_global(Some(left)).build();
            if let Some(t) = token {
                req = req.header("Authorization", &format!("Bearer {t}"));
            }
            let mut resp = req.call()?;
            let next = resp
                .headers()
                .get("link")
                .and_then(|v| v.to_str().ok())
                .and_then(crate::scan::parse_next_link);
            let body = resp
                .body_mut()
                .with_config()
                .limit(limit)
                .read_to_string()?;
            Ok((next, body))
        };

    let dir = path
        .rsplit_once('/')
        .map_or(String::new(), |(d, _)| encode_path(d));
    let rev = encode_segment(revision);
    let url = format!("{endpoint}/api/models/{repo}/tree/{rev}{dir}?expand=true");
    let mut listed = Listed::default();
    collect_pages(Some(url), |u| {
        let (next, body) =
            get(u, LISTING_PAGE_LIMIT).with_context(|| format!("listing {repo}@{revision}"))?;
        listed.add_page(&body, path)?;
        // the file itself is all that was asked for: no page after it matters
        let next = next.filter(|_| listed.whole.is_none());
        Ok((Vec::<()>::new(), next))
    })?;
    if listed.whole.is_some() || listed.parts.is_empty() {
        return Ok(listed.whole);
    }
    // Parts: the Hub hashes each, and only the manifest states the whole.
    let mname = crate::parts::manifest_name(path);
    let url = format!("{endpoint}/{repo}/resolve/{rev}{}", encode_path(&mname));
    let body = match get(&url, crate::parts::MAX_MANIFEST_LEN) {
        Ok((_, body)) => body,
        // parts with no manifest are not a bundle a pull can install
        Err(ureq::Error::StatusCode(404)) => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| format!("reading {repo}/{mname}@{revision}"));
        }
    };
    let split = serde_json::from_str::<crate::parts::Manifest>(&body)
        .map_err(anyhow::Error::from)
        .and_then(|m| listed.split(&m));
    // a manifest the listing disagrees with: a publish under way, nothing to pull yet
    Ok(split.ok())
}

/// A page of an expanded listing is up to 1000 entries of a few hundred
/// bytes; one claiming to be larger than this is not a listing.
const LISTING_PAGE_LIMIT: u64 = 16 * 1024 * 1024;

/// Pages a listing may run to before it is treated as a misbehaving
/// mirror rather than a big repo (a page is up to 1000 entries).
const MAX_TREE_PAGES: usize = 100;

/// Follow `next` links from `first`, `fetch` returning one page's entries
/// and the link after it. A listing still pointing onward at the cap is an
/// error: a truncated tree would be memoized and make files vanish.
fn collect_pages<T>(
    first: Option<String>,
    mut fetch: impl FnMut(&str) -> Result<(Vec<T>, Option<String>)>,
) -> Result<Vec<T>> {
    let mut url = first;
    let mut out = Vec::new();
    for _ in 0..MAX_TREE_PAGES {
        let Some(u) = url.take() else {
            return Ok(out);
        };
        let (page, next) = fetch(&u)?;
        out.extend(page);
        url = next;
    }
    match url {
        None => Ok(out),
        Some(more) => anyhow::bail!(
            "the file listing did not end after {MAX_TREE_PAGES} pages (next: {more}); refusing a truncated tree"
        ),
    }
}

/// Build one hf-hub client pointed at `staging_root`.
///
/// The reqwest client is ours rather than hf-hub's default so it can carry
/// timeouts: `read_timeout` is what turns a connection that stops delivering
/// bytes — without ever closing — into an error the retry loop can act on,
/// instead of a pull that hangs until someone notices.
fn build_client(staging_root: &Path) -> Result<HFClientSync> {
    let http = reqwest::Client::builder()
        .read_timeout(crate::download::read_timeout())
        .connect_timeout(Duration::from_secs(30))
        .user_agent(concat!("baseRT/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("building the HTTP client")?;
    let mut builder = HFClient::builder()
        // Points the whole cache — blobs, snapshots, refs — at our staging
        // tree instead of `~/.cache/huggingface/hub`.
        .cache_dir(staging_root.to_path_buf())
        .retry_max_attempts(resolve_max_retries())
        .client(http);
    // hf-hub resolves `$HF_TOKEN` itself but not the legacy
    // `$HUGGING_FACE_HUB_TOKEN`; resolve once here (see `resolve_token`) and
    // pass it explicitly so every request agrees on who is asking.
    if let Some(tok) = resolve_token() {
        builder = builder.token(tok);
    }
    builder
        .build_sync()
        .context("initializing HuggingFace API client")
}

/// Real fetcher backed by hf-hub's blocking API. Reads the HF token from
/// `$HF_TOKEN` / `$HUGGING_FACE_HUB_TOKEN`, falling back to hf-hub's own
/// resolution (`$HF_TOKEN_PATH`, then the cached login token under
/// `$HF_HOME`).
///
/// Downloads land in a private staging directory (normally
/// `<models root>/.src/hf` — see [`crate::cache::hf_staging_dir`]), NOT the
/// user's global HuggingFace cache: multi-GB `.base` artifacts would otherwise
/// persist there as a second copy after installation. Keeping staging on the
/// same filesystem as the models root also lets installs move (rename) the
/// downloaded bytes instead of copying them.
pub struct HfFetcher {
    client: HFClientSync,
    staging_root: PathBuf,
    /// Memoized tree listings, keyed by `(repo, revision)`. A pull asks about
    /// several files in the same repo — the artifact, then its sidecars — and
    /// the listing that answers "how big, and is it Xet?" is the same one
    /// `list_files` needs.
    trees: Mutex<HashMap<(String, String), Vec<TreeEntry>>>,
}

/// What routing needs to know about one remote file.
struct FileFacts {
    size: u64,
    xet: bool,
    /// Content id to key the staged blob on — the LFS oid where there is one
    /// (a sha256 of the content), else the git object id.
    key: String,
}

impl HfFetcher {
    pub fn new(staging_root: impl Into<PathBuf>) -> Result<Self> {
        let staging_root = staging_root.into();
        let client = build_client(&staging_root)?;
        Ok(Self {
            client,
            staging_root,
            trees: Mutex::new(HashMap::new()),
        })
    }

    /// The repo's file tree at `revision`, fetched once and remembered.
    fn tree(&self, repo: &str, revision: &str) -> Result<Vec<TreeEntry>> {
        let key = (repo.to_string(), revision.to_string());
        if let Some(hit) = self.trees.lock().unwrap().get(&key) {
            return Ok(hit.clone());
        }
        let entries = fetch_tree(repo, revision)?;
        self.trees.lock().unwrap().insert(key, entries.clone());
        Ok(entries)
    }

    /// Size, transport and content id for one file, from the tree listing.
    ///
    /// The listing is the right source for this, not a HEAD on the resolve
    /// URL: `resolve/...` 302s to a CDN, and hf-hub's public
    /// `get_file_metadata` follows that redirect with its normal client, so
    /// the headers routing depends on — `X-Repo-Commit`, `X-Xet-Hash` — are
    /// gone from the response it reads. (It fails outright on Xet-backed
    /// files for exactly that reason.) The tree endpoint answers the same
    /// questions with no redirect in the way.
    fn facts(&self, repo: &str, revision: &str, filename: &str) -> Result<Option<FileFacts>> {
        Ok(self
            .tree(repo, revision)?
            .into_iter()
            .find(|e| e.path == filename)
            .map(|e| FileFacts {
                size: e.size,
                xet: e.xet,
                key: e.lfs_sha256.unwrap_or(e.git_oid),
            }))
    }

    fn repo(&self, repo: &str) -> HFRepositorySync<RepoTypeModel> {
        let (owner, name) = hf_hub::split_id(repo);
        self.client.model(owner, name)
    }

    /// Where the parallel path parks a finished blob: the same `blobs/`
    /// directory hf-hub uses, so one `staging_dir` still covers every byte we
    /// fetched however it arrived.
    fn blob_path(&self, repo: &str, etag: &str) -> PathBuf {
        let safe: String = etag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.staging_dir(repo)
            .unwrap_or_else(|| self.staging_root.clone())
            .join("blobs")
            .join(safe)
    }
}

impl Fetcher for HfFetcher {
    fn get_file(&self, repo: &str, revision: &str, filename: &str) -> Result<PathBuf> {
        let handle = self.repo(repo);
        let facts = self.facts(repo, revision, filename)?;

        // Xet-backed: hand it to hf-hub, which routes to hf-xet — already
        // chunk-parallel, deduplicated against the local chunk cache, and
        // resumable. Re-implementing that on top of range requests would be
        // strictly worse. Small files take the same path: not worth a chunk
        // plan, and a retry costs less there than planning one. A file the
        // listing does not describe goes there too, rather than guessing.
        // Large files take the resumable path whatever transport the Hub
        // offers. Xet is opt-in (see `prefer_xet`): it cannot resume, and a
        // 20GB pull that has to restart is the failure this release exists to
        // fix.
        let facts = facts.filter(|f| !(f.xet && prefer_xet()) && f.size >= RANGED_MIN_BYTES);
        let Some(facts) = facts else {
            return handle
                .download_file()
                .filename(filename)
                .revision(revision)
                .progress(Progress::new(BarProgress::new(filename.to_string())))
                .send()
                .with_context(|| format!("downloading {filename} from {repo}@{revision}"));
        };

        // Plain HTTPS blob, large: parallel and resumable (see `download`).
        let dst = self.blob_path(repo, &facts.key);
        if std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0) == facts.size {
            return Ok(dst);
        }
        let staging_root = self.staging_root.clone();
        let mint = move || build_client(&staging_root);
        crate::download::download_ranged(
            &mint,
            repo,
            revision,
            filename,
            facts.size,
            &dst,
            resolve_max_retries(),
        )
        .with_context(|| format!("downloading {filename} from {repo}@{revision}"))?;
        Ok(dst)
    }

    fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<String>> {
        Ok(self
            .tree(repo, revision)?
            .into_iter()
            .map(|e| e.path)
            .collect())
    }

    fn staging_dir(&self, repo: &str) -> Option<PathBuf> {
        // hf-hub keeps everything for a repo under `models--<org>--<repo>`.
        // The helper that spells this is crate-private, so the one-line
        // mapping is mirrored here.
        Some(
            self.staging_root
                .join(format!("models--{}", repo.replace('/', "--"))),
        )
    }

    fn resolve_revision(&self, repo: &str, revision: &str) -> Result<String> {
        let info = self
            .repo(repo)
            .info()
            .revision(revision.to_string())
            .send()
            .with_context(|| format!("looking up {repo}@{revision}"))?;
        pinned_revision(revision, info.sha)
    }

    fn content_id(&self, repo: &str, revision: &str, filename: &str) -> Result<Option<String>> {
        // Only the LFS hash is a hash of the bytes. A file git stores inline
        // has a sha1 over its header and content, which nothing downstream
        // can compare a download against, so it reports no id at all.
        Ok(self
            .tree(repo, revision)?
            .into_iter()
            .find(|e| e.path == filename)
            .and_then(|e| e.lfs_sha256))
    }

    fn read_range(
        &self,
        repo: &str,
        revision: &str,
        filename: &str,
        range: std::ops::Range<u64>,
    ) -> Result<Vec<u8>> {
        let bytes = self
            .repo(repo)
            .download_file_to_bytes()
            .filename(filename)
            .revision(revision)
            .range(range.clone())
            .send()
            .with_context(|| {
                format!(
                    "reading bytes {}..{} of {filename} from {repo}@{revision}",
                    range.start, range.end
                )
            })?;
        Ok(bytes.to_vec())
    }
}

/// Install a file returned by [`Fetcher::get_file`] at `dst`, leaving at most
/// one surviving copy of the bytes.
///
/// When `src` sits inside the fetcher's own staging tree for `repo`, the
/// underlying blob is *moved* (symlinks resolved first — hf-hub's snapshot
/// paths are pointers into `blobs/`), so no duplicate ever exists; a rename
/// that fails (e.g. across filesystems) degrades to a copy, and the source is
/// then reclaimed by [`cleanup_staging`]. Files the fetcher does not own
/// (fixtures, shared caches) are copied and left untouched.
pub fn install_file(fetcher: &dyn Fetcher, repo: &str, src: &Path, dst: &Path) -> Result<()> {
    let owned = fetcher
        .staging_dir(repo)
        .is_some_and(|dir| src.starts_with(&dir));
    if owned {
        // Resolve the snapshot symlink to the actual blob before renaming;
        // renaming the symlink itself would strand the payload in staging.
        let real =
            std::fs::canonicalize(src).with_context(|| format!("resolving {}", src.display()))?;
        if std::fs::rename(&real, dst).is_ok() {
            return Ok(());
        }
        // Rename can fail across filesystems; fall through to a copy (the
        // staged source is removed later by `cleanup_staging`).
    }
    std::fs::copy(src, dst)
        .with_context(|| format!("installing {} into {}", src.display(), dst.display()))?;
    Ok(())
}

/// Delete everything the fetcher staged for `repo`. Call only once the
/// installed artifact is in place (or known-bad): partial downloads left
/// behind by a failed pull are exactly what makes resume-on-retry work, so
/// failures should skip this. A no-op for fetchers that own no staging.
pub fn cleanup_staging(fetcher: &dyn Fetcher, repo: &str) {
    if let Some(dir) = fetcher.staging_dir(repo) {
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// Test Hub: a loopback HTTP server answering GETs from a fixed table, each
/// after its delay. What [`published_file_from`] is asked of in tests, here
/// and in base-convert.
pub struct MockHub {
    /// `http://127.0.0.1:<port>`, the `endpoint` to ask.
    pub endpoint: String,
    served: std::sync::Arc<Mutex<Vec<String>>>,
}

/// One answer of a [`MockHub`].
#[derive(Debug, Clone, Default)]
pub struct MockAnswer {
    pub delay: Duration,
    pub body: String,
    /// The request target of the next page, sent as `Link: <…>; rel="next"`.
    pub next: Option<String>,
}

impl MockHub {
    /// Serve `routes`: request target (path and query, as sent) to answer.
    /// Any other target is a 404. Requests are answered concurrently; the
    /// server lives until the test process ends.
    pub fn serve(routes: Vec<(String, MockAnswer)>) -> Self {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let endpoint = format!("http://{}", listener.local_addr().expect("its address"));
        let routes: std::sync::Arc<HashMap<String, MockAnswer>> =
            std::sync::Arc::new(routes.into_iter().collect());
        let served = std::sync::Arc::new(Mutex::new(Vec::new()));
        let (base, log) = (endpoint.clone(), served.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (routes, base, log) = (routes.clone(), base.clone(), log.clone());
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(&stream);
                    let mut request = String::new();
                    if reader.read_line(&mut request).is_err() {
                        return;
                    }
                    let mut line = String::new();
                    while reader.read_line(&mut line).is_ok_and(|n| n > 2) {
                        line.clear();
                    }
                    let target = request.split(' ').nth(1).unwrap_or_default().to_string();
                    log.lock().unwrap().push(target.clone());
                    let answer = match routes.get(&target) {
                        Some(a) => {
                            std::thread::sleep(a.delay);
                            let link = a.next.as_ref().map_or(String::new(), |n| {
                                format!("Link: <{base}{n}>; rel=\"next\"\r\n")
                            });
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                 Content-Length: {}\r\nConnection: close\r\n{link}\r\n{}",
                                a.body.len(),
                                a.body
                            )
                        }
                        None => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\
                                 Connection: close\r\n\r\n"
                            .to_string(),
                    };
                    // a client that gave up is not an error here
                    let _ = (&stream).write_all(answer.as_bytes());
                });
            }
        });
        Self { endpoint, served }
    }

    /// The request targets asked for so far, in order of arrival.
    pub fn served(&self) -> Vec<String> {
        self.served.lock().unwrap().clone()
    }
}

/// Test fetcher that serves files from a local fixture directory laid out as
/// `<root>/<repo>/<filename>` (repo slashes become nested dirs).
pub struct MockFetcher {
    pub root: PathBuf,
}

impl MockFetcher {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn repo_dir(&self, repo: &str) -> PathBuf {
        let mut p = self.root.clone();
        for seg in repo.split('/') {
            p.push(seg);
        }
        p
    }
}

impl Fetcher for MockFetcher {
    fn get_file(&self, repo: &str, _revision: &str, filename: &str) -> Result<PathBuf> {
        let path = self.repo_dir(repo).join(filename);
        if !path.exists() {
            anyhow::bail!("mock fixture missing: {}", path.display());
        }
        Ok(path)
    }

    fn list_files(&self, repo: &str, _revision: &str) -> Result<Vec<String>> {
        let dir = self.repo_dir(repo);
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&dir)
            .with_context(|| format!("listing mock repo {}", dir.display()))?
        {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                if let Some(name) = entry.file_name().to_str() {
                    out.push(name.to_string());
                }
            }
        }
        Ok(out)
    }
}

/// Fixtures the tests of this crate share: a [`MockHub`] publishing a bundle
/// in parts.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// One file entry of an expanded listing, as the Hub writes it.
    pub(crate) fn listed(path: &str, sha256: Option<&str>, size: u64, changed: &str) -> String {
        let lfs = sha256.map_or(String::new(), |s| {
            format!(r#""lfs":{{"oid":"{s}","size":{size},"pointerSize":136}},"#)
        });
        format!(
            r#"{{"type":"file","oid":"0a0b","size":{size},"path":"{path}",{lfs}
               "lastCommit":{{"id":"{id}","title":"published {changed}","date":"{changed}"}}}}"#,
            id = "c".repeat(40)
        )
    }

    /// The request target of the first listing page of `repo` at `revision`.
    pub(crate) fn listing_target(repo: &str, revision: &str) -> String {
        format!("/api/models/{repo}/tree/{revision}?expand=true")
    }

    /// A Hub publishing `file` at the root of `repo` on `revision` in two
    /// parts of 40 and 24 bytes with the given hashes, and a manifest beside
    /// them stating `whole` for the 64 bytes together.
    pub(crate) fn split_hub(
        repo: &str,
        revision: &str,
        file: &str,
        whole: &str,
        parts: [&str; 2],
    ) -> MockHub {
        let listing = format!(
            "[{},{},{}]",
            listed(
                &format!("{file}.part-000"),
                Some(parts[0]),
                40,
                "2026-12-01T00:00:00.000Z"
            ),
            listed(
                &format!("{file}.part-001"),
                Some(parts[1]),
                24,
                "2026-12-15T07:08:45.000Z"
            ),
            listed(
                &format!("{file}.manifest.json"),
                None,
                300,
                "2026-12-15T07:08:45.000Z"
            ),
        );
        let manifest = format!(
            r#"{{"size":64,"sha256":"{whole}","parts":[
                {{"name":"{file}.part-000","size":40,"sha256":"{}"}},
                {{"name":"{file}.part-001","size":24,"sha256":"{}"}}]}}"#,
            parts[0], parts[1]
        );
        MockHub::serve(vec![
            (
                listing_target(repo, revision),
                MockAnswer {
                    body: listing,
                    ..Default::default()
                },
            ),
            (
                format!("/{repo}/resolve/{revision}/{file}.manifest.json"),
                MockAnswer {
                    body: manifest,
                    ..Default::default()
                },
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cached_login_is_looked_for_where_hf_hub_puts_it() {
        let p = |s: &str| Some(PathBuf::from(s));
        assert_eq!(hf_home_from(p("/hf"), p("/xdg"), p("/home/u")), p("/hf"));
        assert_eq!(
            hf_home_from(None, p("/xdg"), p("/home/u")),
            p("/xdg/huggingface")
        );
        assert_eq!(
            hf_home_from(p(""), p("/xdg"), p("/home/u")),
            p("/xdg/huggingface")
        );
        assert_eq!(
            hf_home_from(None, None, p("/home/u")),
            p("/home/u/.cache/huggingface")
        );
        assert_eq!(hf_home_from(None, None, None), None);
    }

    #[test]
    fn a_listing_that_never_ends_is_refused_not_truncated() {
        // Every page points onward: exhausting the cap is an error, and
        // nothing partial is returned.
        let mut pages = 0;
        let err = collect_pages(Some("p0".to_string()), |_| {
            pages += 1;
            Ok((vec![pages], Some(format!("p{pages}"))))
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("truncated tree"), "{err}");
        assert_eq!(pages, MAX_TREE_PAGES);

        // A listing that ends is returned whole, however many pages.
        let got = collect_pages(Some("p0".to_string()), |u| {
            let n: usize = u[1..].parse().unwrap();
            Ok((vec![n], (n < 3).then(|| format!("p{}", n + 1))))
        })
        .unwrap();
        assert_eq!(got, vec![0, 1, 2, 3]);
        let none: Vec<u8> = collect_pages(None, |_| -> Result<(Vec<u8>, Option<String>)> {
            unreachable!()
        })
        .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn a_pin_is_a_commit_or_nothing() {
        let sha = "7c73ace2115ad5a838277152d555ec1229281c46".to_string();
        assert_eq!(pinned_revision("main", Some(sha.clone())).unwrap(), sha);
        // Asked for a commit already: it stands on its own.
        assert_eq!(pinned_revision(&sha, None).unwrap(), sha);
        // A branch the Hub cannot resolve is not quietly kept mutable.
        let err = pinned_revision("main", None).unwrap_err().to_string();
        assert!(err.contains("did not resolve"), "{err}");
        let err = pinned_revision("main", Some("not-a-sha".into()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("did not resolve"), "{err}");
    }

    #[test]
    fn a_revision_is_one_path_segment() {
        assert_eq!(encode_segment("main"), "main");
        assert_eq!(encode_segment("feature/foo"), "feature%2Ffoo");
        assert_eq!(encode_segment("release#1"), "release%231");
        assert_eq!(encode_segment("v1.2-rc_3~x"), "v1.2-rc_3~x");
    }

    #[test]
    fn tree_listing_keeps_the_lfs_hash_the_typed_client_drops() {
        // Verbatim shape of the Hub's answer: `lfs.oid` is the sha256 of the
        // content, top-level `oid` the git object id, and small files have
        // no `lfs` block at all.
        let body = r#"[
          {"type":"file","oid":"7bc52451a2e2576b266715c7898b9d79dbe0bb25","size":134,
           "lfs":{"oid":"cc36eece6e94329331b5c4abe4f0d31c06d56658c4360ebb1c4b8a974ed20bfe","size":48318382080,"pointerSize":134},
           "path":"parts/GLM-5.2-Q4.base.part-000"},
          {"type":"file","oid":"abc","size":12,"path":"README.md"},
          {"type":"directory","oid":"def","path":"parts"}
        ]"#;
        let got = parse_tree(body).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].path, "parts/GLM-5.2-Q4.base.part-000");
        assert_eq!(got[0].size, 48318382080);
        assert_eq!(
            got[0].lfs_sha256.as_deref(),
            Some("cc36eece6e94329331b5c4abe4f0d31c06d56658c4360ebb1c4b8a974ed20bfe")
        );
        assert_eq!(got[0].git_oid, "7bc52451a2e2576b266715c7898b9d79dbe0bb25");
        assert!(!got[0].xet);
        assert_eq!(got[1].size, 12);
        assert_eq!(got[1].lfs_sha256, None);
    }

    #[test]
    fn an_expanded_listing_gives_a_files_hash_and_the_commit_that_changed_it() {
        // The Hub's `tree/main?expand=true` answer for basecompute/Qwen4-35B-A3B-BaseQuant-V1
        // on 2026-12-16, cut to two files.
        let body = r#"[
          {"type":"file","oid":"0942e2256174f4d5aa6b9d8b0a3e6ed4b7a5a2b1","size":45,"path":"config.json",
           "lastCommit":{"id":"9938ebb8e111b7a9c0d1e2f3a4b5c6d7e8f90a1b","title":"Qwen4-35B-A3B BaseQuant V1 Medium: GGUF and baseRT bundle","date":"2026-12-08T06:39:09.000Z"}},
          {"type":"file","oid":"3a0d1f2e","size":136,"path":"Qwen4-35B-A3B-BaseQuant-V1-Medium.base",
           "lfs":{"oid":"9f4ea43f78add9459477da4ac7d81a1d3dbd6b6db931dad15477c148b26eaa5d","size":50203600896,"pointerSize":136},
           "lastCommit":{"id":"0bc62d671d026f33aeed20e382b81c50b53ae9db","title":"MTP head updated to Qwen's 1207 MTP weights (Qwen/Qwen4-35B-A3B c93e56b); card describes the .base bundle","date":"2026-12-15T07:08:45.000Z"}}
        ]"#;
        let got = parse_published(body, "Qwen4-35B-A3B-BaseQuant-V1-Medium.base")
            .unwrap()
            .unwrap();
        assert_eq!(got.size, 50203600896);
        assert_eq!(
            got.sha256.as_deref(),
            Some("9f4ea43f78add9459477da4ac7d81a1d3dbd6b6db931dad15477c148b26eaa5d")
        );
        let c = got.last_commit.unwrap();
        assert_eq!(c.id, "0bc62d671d026f33aeed20e382b81c50b53ae9db");
        assert!(c.title.starts_with("MTP head updated"));
        assert_eq!(c.date, "2026-12-15T07:08:45.000Z");
        // a file git stores inline has no content hash; a missing one is none
        let cfg = parse_published(body, "config.json").unwrap().unwrap();
        assert_eq!((cfg.size, cfg.sha256), (45, None));
        assert_eq!(parse_published(body, "nope.base").unwrap(), None);
    }

    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const W: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    fn ask(hub: &MockHub, revision: &str, path: &str, ms: u64) -> Result<Option<PublishedFile>> {
        published_file_from(
            &hub.endpoint,
            None,
            "review/Demo",
            revision,
            path,
            Duration::from_millis(ms),
        )
    }

    /// A bundle past the Hub's file cap is published as parts and a manifest,
    /// with no file under its own name: its size and hash are the whole
    /// file's, from the manifest, once the listing agrees with it.
    #[test]
    fn a_bundle_published_in_parts_is_read_through_its_manifest() {
        let hub = testing::split_hub("review/Demo", "dev", "Demo-Medium.base", W, [A, B]);
        let got = ask(&hub, "dev", "Demo-Medium.base", 10_000)
            .unwrap()
            .expect("the split bundle");
        assert_eq!((got.size, got.sha256.as_deref()), (64, Some(W)));
        assert_eq!(got.parts_sha256, Some(vec![A.to_string(), B.to_string()]));
        // the commit that last changed any part
        assert_eq!(got.last_commit.unwrap().date, "2026-12-15T07:08:45.000Z");
        assert_eq!(
            hub.served(),
            [
                testing::listing_target("review/Demo", "dev"),
                "/review/Demo/resolve/dev/Demo-Medium.base.manifest.json".to_string()
            ]
        );
        // another name in the same repo is still no file
        assert_eq!(ask(&hub, "dev", "Other.base", 10_000).unwrap(), None);
    }

    #[test]
    fn parts_a_pull_could_not_install_are_no_published_file() {
        let part = |i: u32, sha: &str| {
            testing::listed(
                &format!("m.base.part-{i:03}"),
                Some(sha),
                if i == 0 { 40 } else { 24 },
                "2026-12-15T07:08:45.000Z",
            )
        };
        let manifest = |p0: &str, p1: &str| {
            serde_json::from_str::<crate::parts::Manifest>(&format!(
                r#"{{"size":64,"sha256":"{W}","parts":[
                    {{"name":"m.base.part-000","size":40,"sha256":"{p0}"}},
                    {{"name":"m.base.part-001","size":24,"sha256":"{p1}"}}]}}"#
            ))
            .unwrap()
        };
        let listed = |entries: &[String]| {
            let mut l = Listed::default();
            l.add_page(&format!("[{}]", entries.join(",")), "m.base")
                .unwrap();
            l
        };
        // the listing and the manifest agree
        let ok = listed(&[part(0, A), part(1, B)])
            .split(&manifest(A, B))
            .unwrap();
        assert_eq!(ok.sha256.as_deref(), Some(W));
        // the Hub's hash of a part is not the manifest's: a publish under way
        let err = listed(&[part(0, A), part(1, A)])
            .split(&manifest(A, B))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("m.base.part-001") && err.contains("manifest says"),
            "{err}"
        );
        // a part is missing, or one more is listed than the manifest states
        let err = listed(&[part(1, B)]).split(&manifest(A, B)).unwrap_err();
        assert!(err.to_string().contains("missing part 000"), "{err}");
        assert!(listed(&[part(0, A)]).split(&manifest(A, B)).is_err());
        // two spellings of one index
        let twice = listed(&[
            part(0, A),
            testing::listed("m.base.part-0000", Some(A), 40, "2026-12-15T07:08:45.000Z"),
            part(1, B),
        ]);
        assert!(twice.split(&manifest(A, B)).is_err());
        // parts of another bundle are not this one's
        assert!(listed(&[testing::listed(
            "other.base.part-000",
            Some(A),
            40,
            "2026-12-15T07:08:45.000Z"
        )])
        .parts
        .is_empty());

        // asked of a Hub: parts with no manifest, and parts the manifest
        // disagrees with, answer "no such file" rather than an error
        let listing = |entries: &[String]| MockAnswer {
            body: format!("[{}]", entries.join(",")),
            ..Default::default()
        };
        let target = testing::listing_target("review/Demo", "main");
        let bare = MockHub::serve(vec![(target.clone(), listing(&[part(0, A), part(1, B)]))]);
        assert_eq!(ask(&bare, "main", "m.base", 10_000).unwrap(), None);
        let stale = MockHub::serve(vec![
            (target, listing(&[part(0, A), part(1, A)])),
            (
                "/review/Demo/resolve/main/m.base.manifest.json".to_string(),
                MockAnswer {
                    body: serde_json::to_string(&manifest(A, B)).unwrap(),
                    ..Default::default()
                },
            ),
        ]);
        assert_eq!(ask(&stale, "main", "m.base", 10_000).unwrap(), None);
    }

    /// Three pages, 300 ms each, the file on the third.
    fn slow_pages() -> MockHub {
        let target = |cursor: usize| match cursor {
            0 => testing::listing_target("review/Demo", "main"),
            n => format!("/api/models/review/Demo/tree/main?expand=true&cursor={n}"),
        };
        let page = |cursor: usize, entry: String, next: Option<usize>| {
            (
                target(cursor),
                MockAnswer {
                    delay: Duration::from_millis(300),
                    body: format!("[{entry}]"),
                    next: next.map(target),
                },
            )
        };
        let at = "2026-12-15T07:08:45.000Z";
        MockHub::serve(vec![
            page(0, testing::listed("a.base", Some(A), 1, at), Some(1)),
            page(1, testing::listed("b.base", Some(B), 2, at), Some(2)),
            page(2, testing::listed("m.base", Some(W), 3, at), None),
        ])
    }

    /// The timeout is for the lookup, not for each page of it: every request
    /// gets what is left, and a lookup out of time stops asking.
    #[test]
    fn a_lookup_in_pages_has_one_deadline() {
        // enough for all three pages
        let hub = slow_pages();
        let got = ask(&hub, "main", "m.base", 10_000).unwrap().unwrap();
        assert_eq!(got.sha256.as_deref(), Some(W));
        assert_eq!(hub.served().len(), 3);
        // a file on the first page ends the lookup there
        let hub = slow_pages();
        assert!(ask(&hub, "main", "a.base", 10_000).unwrap().is_some());
        assert_eq!(hub.served().len(), 1);

        // 700 ms: two pages fit, the third is cut off at the deadline. Each
        // page alone answers well inside 700 ms, so a timeout per request
        // would let all three through, in 900 ms.
        let hub = slow_pages();
        let started = std::time::Instant::now();
        let err = ask(&hub, "main", "m.base", 700).unwrap_err();
        let took = started.elapsed();
        assert!(
            format!("{err:#}").contains("listing review/Demo@main"),
            "{err:#}"
        );
        // (the upper bound is loose for a busy machine; that it is an error
        // at all is what a timeout per request would fail)
        assert!(
            took >= Duration::from_millis(600) && took < Duration::from_millis(2500),
            "{took:?}"
        );
        // out of time before a request: it is not made
        let hub = slow_pages();
        assert!(ask(&hub, "main", "m.base", 0).is_err());
        assert!(hub.served().is_empty());
    }

    /// Fetcher that owns an hf-hub-style staging tree:
    /// `<staging>/models--<org>--<repo>/blobs/<etag>` with
    /// `snapshots/<rev>/<file>` symlinks pointing at the blobs — the layout
    /// `HfFetcher` produces.
    struct StagedFetcher {
        staging: PathBuf,
    }

    impl StagedFetcher {
        fn repo_dir(&self, repo: &str) -> PathBuf {
            self.staging
                .join(format!("models--{}", repo.replace('/', "--")))
        }

        /// Materialize a staged download of `filename` with `bytes`.
        fn stage(&self, repo: &str, revision: &str, filename: &str, bytes: &[u8]) -> PathBuf {
            let rdir = self.repo_dir(repo);
            let blobs = rdir.join("blobs");
            let snap = rdir.join("snapshots").join(revision);
            std::fs::create_dir_all(&blobs).unwrap();
            std::fs::create_dir_all(&snap).unwrap();
            let blob = blobs.join(format!("etag-{filename}"));
            std::fs::write(&blob, bytes).unwrap();
            let pointer = snap.join(filename);
            crate::os::link_file(&blob, &pointer).unwrap();
            pointer
        }
    }

    impl Fetcher for StagedFetcher {
        fn get_file(&self, repo: &str, revision: &str, filename: &str) -> Result<PathBuf> {
            let p = self
                .repo_dir(repo)
                .join("snapshots")
                .join(revision)
                .join(filename);
            anyhow::ensure!(p.exists(), "not staged: {}", p.display());
            Ok(p)
        }

        fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<String>> {
            let dir = self.repo_dir(repo).join("snapshots").join(revision);
            let mut out = Vec::new();
            for e in std::fs::read_dir(dir)? {
                out.push(e?.file_name().to_string_lossy().into_owned());
            }
            Ok(out)
        }

        fn staging_dir(&self, repo: &str) -> Option<PathBuf> {
            Some(self.repo_dir(repo))
        }
    }

    #[test]
    #[cfg(unix)] // staged pointers are symbolic links here; on Windows a hard link is moved and the blob stays until cleanup
    fn install_moves_owned_blob_then_cleanup_leaves_one_copy() {
        let tmp = tempfile::tempdir().unwrap();
        let f = StagedFetcher {
            staging: tmp.path().join("staging"),
        };
        let src = f.stage("org/m", "main", "m-Q4.base", b"payload");
        let dst = tmp.path().join("model.base");

        install_file(&f, "org/m", &src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"payload");
        // The blob was moved, not copied: the staged payload is gone (only a
        // dangling pointer symlink may remain until cleanup).
        let blob = f.repo_dir("org/m").join("blobs").join("etag-m-Q4.base");
        assert!(!blob.exists(), "blob must be moved out of staging");

        cleanup_staging(&f, "org/m");
        assert!(
            !f.repo_dir("org/m").exists(),
            "staging tree must be removed"
        );
        // Exactly one copy survives.
        assert_eq!(std::fs::read(&dst).unwrap(), b"payload");
    }

    #[test]
    fn install_moves_a_plain_staged_blob() {
        // The range downloader parks a plain file in `blobs/`, not a
        // snapshot symlink into it — the shape hf-hub's own path produces and
        // the one the other install tests cover. Install must move it just
        // the same, leaving nothing behind in staging.
        let tmp = tempfile::tempdir().unwrap();
        let f = StagedFetcher {
            staging: tmp.path().join("staging"),
        };
        let blobs = f.repo_dir("org/m").join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let src = blobs.join("sha256-of-the-content");
        std::fs::write(&src, b"ranged-payload").unwrap();
        let dst = tmp.path().join("model.base");

        install_file(&f, "org/m", &src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"ranged-payload");
        assert!(!src.exists(), "the staged blob must be moved, not copied");

        cleanup_staging(&f, "org/m");
        assert!(!f.repo_dir("org/m").exists());
    }

    #[test]
    fn install_overwrites_existing_artifact() {
        // `--force` re-pulls install over an existing model.base.
        let tmp = tempfile::tempdir().unwrap();
        let f = StagedFetcher {
            staging: tmp.path().join("staging"),
        };
        let src = f.stage("org/m", "main", "m-Q4.base", b"new-bytes");
        let dst = tmp.path().join("model.base");
        std::fs::write(&dst, b"old-bytes").unwrap();

        install_file(&f, "org/m", &src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"new-bytes");
    }

    #[test]
    fn install_copies_unowned_sources_and_preserves_them() {
        // MockFetcher owns no staging: fixtures must survive installation and
        // cleanup must be a no-op.
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("org").join("m");
        std::fs::create_dir_all(&repo_dir).unwrap();
        let fixture = repo_dir.join("m.base");
        std::fs::write(&fixture, b"fixture-bytes").unwrap();
        let f = MockFetcher::new(tmp.path());

        let src = f.get_file("org/m", "main", "m.base").unwrap();
        let dst = tmp.path().join("model.base");
        install_file(&f, "org/m", &src, &dst).unwrap();
        cleanup_staging(&f, "org/m");

        assert_eq!(std::fs::read(&dst).unwrap(), b"fixture-bytes");
        assert!(fixture.exists(), "unowned source must not be deleted");
    }

    // All assertions live in one test: they mutate the shared process env, so
    // splitting them into separate `#[test]` fns would race under Rust's
    // parallel test runner. Sequential mutation within a single fn is safe.
    #[test]
    fn resolve_max_retries_reads_env_with_default_fallback() {
        let prev = std::env::var("BASERT_HF_MAX_RETRIES").ok();

        // Unset -> the opted-in default (must be > 0, else the retry loop that
        // makes multi-GB pulls resilient stays disabled — the bug this fixes).
        std::env::remove_var("BASERT_HF_MAX_RETRIES");
        const {
            assert!(
                DEFAULT_HF_MAX_RETRIES > 0,
                "retries must be opted in by default"
            )
        };
        assert_eq!(resolve_max_retries(), DEFAULT_HF_MAX_RETRIES);

        // A valid override is honored.
        std::env::set_var("BASERT_HF_MAX_RETRIES", "9");
        assert_eq!(resolve_max_retries(), 9);

        // "0" is a deliberate opt-out (fail fast), not a fallback.
        std::env::set_var("BASERT_HF_MAX_RETRIES", "0");
        assert_eq!(resolve_max_retries(), 0);

        // Surrounding whitespace is tolerated.
        std::env::set_var("BASERT_HF_MAX_RETRIES", "  3 ");
        assert_eq!(resolve_max_retries(), 3);

        // Garbage falls back to the default rather than panicking.
        std::env::set_var("BASERT_HF_MAX_RETRIES", "not-a-number");
        assert_eq!(resolve_max_retries(), DEFAULT_HF_MAX_RETRIES);

        match prev {
            Some(v) => std::env::set_var("BASERT_HF_MAX_RETRIES", v),
            None => std::env::remove_var("BASERT_HF_MAX_RETRIES"),
        }
    }
}
