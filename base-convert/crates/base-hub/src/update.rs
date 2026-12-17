//! Whether an installed `.base` is still the file its source publishes.
//!
//! A pull records the sha256 of the bytes it installed beside them
//! (`hub.json`). The source can publish another file under the same name
//! later (a new MTP head, a fixed tokenizer): a catalog row's `sha256`
//! changes, or the Hub's LFS hash of the file does. Nothing replaces an
//! installed copy on its own: `basert pull` says it is installed, and a
//! server serves it. This module finds the newer file so that `basert pull`,
//! `basert list` and a runtime start can say so; downloading it stays the
//! user's call (`basert pull <id>:<variant> --force`).
//!
//! What is compared:
//! - a catalog install: the row of its id and variant, as the catalog stands.
//!   A forced pull of a row installs the row's bytes or fails, so when the
//!   Hub can be asked, a row that differs is an update only if the Hub
//!   publishes exactly what the row names. A Hub still on the installed
//!   file (the catalog is ahead of it) or already on a third (the catalog is
//!   behind) names no update: there is nothing a pull could take yet.
//! - a Hub install with no catalog row (a `--file` pull, a release in sizes):
//!   the Hub's hash of the file it was taken from, on the branch it was taken
//!   from, which the update carries so the pull that takes it names it too.
//!
//! A bundle published in parts (`<name>.base.part-NNN`) has no hash of the
//! whole on the Hub: it is read from the manifest beside the parts, once the
//! Hub's hash of each part agrees with it ([`crate::fetch::published_file`]).
//!
//! Left alone: conversions (they have no published file), local imports,
//! installs pinned to a commit, and installs with no recorded hash (pulled
//! before hashes were recorded).
//!
//! A check's result is kept beside the install (`update.json`), so `basert
//! list` can show it without the network and a runtime start looks at most
//! once a day. A kept check answers only for what it compared ([`Source`]):
//! the same installed bytes from the same repo, file and revision, judged by
//! the same catalog row. Pulled again from elsewhere or pinned to a commit,
//! the same bytes included, or with its row changed, an install is looked at
//! afresh.
//!
//! What a notice can promise: when the Hub answered, that a forced pull
//! takes the file named. When it was not asked (`basert list` with no kept
//! check) or could not be reached, a catalog install is judged by its row
//! alone: a suggestion the Hub has not confirmed.

use crate::cache::{self, HubSidecar};
use crate::fetch::{FileCommit, PublishedFile};
use crate::registry::CatalogRegistry;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The file a check's result is kept in, inside the variant directory.
pub const CHECK_FILE: &str = "update.json";

/// A newer file at the source of an installed one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Update {
    /// The file to pull (the catalog row's, or the one the install recorded).
    pub file: String,
    /// sha256 of the published file.
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// The commit that last changed it, when the Hub was asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<FileCommit>,
    /// The branch or tag it is published on, when that is not the default
    /// one: a pull that takes it has to name it (`--revision`), or it takes
    /// the default branch's file of the same name. `None` for a catalog
    /// install, whose row carries its own revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// The catalog's row alone says so: the Hub was not asked, or did not
    /// answer. A forced pull may find the Hub publishes other bytes than the
    /// row names, and fail its checksum.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unconfirmed: bool,
}

/// The revision a pull takes when none is given.
pub const DEFAULT_REVISION: &str = "main";

/// What a check compared an install with. A kept check answers only while
/// this is still what the install would be compared with: the bytes alone do
/// not say so, since the same file can be pulled again from another branch,
/// or pinned to the commit that has it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    /// `catalog` or `huggingface` (the sidecar's `source_kind`).
    pub kind: String,
    /// The repo, file and revision asked of the Hub: a catalog row's, or the
    /// ones a Hub install recorded.
    pub repo: String,
    pub file: String,
    pub revision: String,
    /// A catalog install: the sha256 its row named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_sha256: Option<String>,
    /// And, for a bundle in parts, the sha256 of each part the row pinned, in
    /// order: the same whole file cut elsewhere is another thing to pull.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_parts_sha256: Option<Vec<String>>,
}

impl Source {
    /// A Hub install taken at a commit: nothing it could be behind.
    fn pinned(&self) -> bool {
        self.kind != "catalog" && is_commit(&self.revision)
    }
}

/// What the last check of one install found (`update.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Check {
    /// Unix seconds.
    pub checked_at: u64,
    /// The installed sha256 the check was for: a check of other bytes (the
    /// file was pulled again since) says nothing about these.
    pub installed_sha256: String,
    /// What those bytes were compared with. A check kept without it (by a
    /// build before it was recorded) is never reused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update: Option<Update>,
    /// Unix seconds: when a runtime start last said there is an update.
    #[serde(default)]
    pub notified_at: u64,
}

/// How a published file is looked up: `(repo, revision, path)` to the file
/// as published now, `None` when the repo holds no such file.
pub type Lookup<'a> = &'a dyn Fn(&str, &str, &str) -> Result<Option<PublishedFile>>;

fn is_commit(rev: &str) -> bool {
    rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit())
}

fn same(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn sidecar_of(artifact: &Path) -> Option<(PathBuf, HubSidecar)> {
    let vdir = artifact.parent()?;
    let sidecar = cache::read_sidecar(vdir).ok()??;
    Some((vdir.to_path_buf(), sidecar))
}

/// The installed sha256 this module can compare, from an install whose
/// source publishes files (a catalog or Hub pull, not a conversion).
fn comparable(sidecar: &HubSidecar) -> Option<&str> {
    if sidecar.profile.is_some()
        || !matches!(sidecar.source_kind.as_str(), "catalog" | "huggingface")
    {
        return None;
    }
    sidecar.base_sha256.as_deref()
}

/// The catalog row a catalog install is judged by: the row of its id and
/// variant that this client can run. A row for another backend is no row
/// here: `basert pull` refuses it, so it is nothing to offer.
fn catalog_row<'a>(
    catalog: &'a CatalogRegistry,
    sidecar: &'a HubSidecar,
) -> Option<&'a crate::catalog::CatalogEntry> {
    catalog
        .rows(&sidecar.id)
        .find(|e| e.quant == sidecar.variant && CatalogRegistry::backend_ok(e))
}

/// What `sidecar`'s install is compared with as things stand, `None` when it
/// is compared with nothing (a conversion, no recorded hash, a catalog
/// variant with no row this client can run or a row with no hash, a Hub
/// install with no file).
fn source_of(catalog: &CatalogRegistry, sidecar: &HubSidecar) -> Option<Source> {
    comparable(sidecar)?;
    if sidecar.source_kind == "catalog" {
        let row = catalog_row(catalog, sidecar)?;
        return Some(Source {
            kind: sidecar.source_kind.clone(),
            repo: row.hf_repo.clone(),
            file: row.file.clone(),
            revision: row.revision.clone(),
            row_sha256: Some(row.sha256.as_deref()?.to_ascii_lowercase()),
            row_parts_sha256: row
                .parts_sha256
                .as_ref()
                .map(|parts| parts.iter().map(|p| p.to_ascii_lowercase()).collect()),
        });
    }
    Some(Source {
        kind: sidecar.source_kind.clone(),
        repo: sidecar.hf_repo.clone(),
        file: sidecar.file.clone()?,
        revision: sidecar.revision.clone(),
        row_sha256: None,
        row_parts_sha256: None,
    })
}

/// Whether the installed file at `artifact` has a newer one at its source.
/// `lookup` asks the Hub; with none (no network), a catalog install is
/// judged by the catalog alone and a Hub install cannot be judged. A lookup
/// that fails leaves a catalog install to the catalog and says nothing of a
/// Hub install.
pub fn installed_update(
    catalog: &CatalogRegistry,
    artifact: &Path,
    lookup: Option<Lookup>,
) -> Option<Update> {
    let (_, sidecar) = sidecar_of(artifact)?;
    let have = comparable(&sidecar)?;
    if sidecar.source_kind == "catalog" {
        let row = catalog_row(catalog, &sidecar)?;
        let want = row.sha256.as_deref()?;
        if same(want, have) {
            return None;
        }
        let from_catalog = || Update {
            file: row.file.clone(),
            sha256: want.to_ascii_lowercase(),
            size_bytes: row.size,
            commit: None,
            revision: None,
            unconfirmed: true,
        };
        let Some(lookup) = lookup else {
            return Some(from_catalog());
        };
        let published = match lookup(&row.hf_repo, &row.revision, &row.file) {
            Ok(p) => p,
            // the Hub cannot be asked: the catalog answers
            Err(_) => return Some(from_catalog()),
        };
        // no file there: a pull of the row would fail, not update
        let published = published?;
        // A forced pull checks what it downloads against the row and keeps
        // nothing else. So the Hub has to publish the row's bytes: still on
        // the installed file, or on a third the catalog does not list yet,
        // there is nothing to take.
        if !same(published.sha256.as_deref()?, want) {
            return None;
        }
        // and, for a bundle in parts, in the parts the row pins
        if let (Some(pinned), Some(now)) = (&row.parts_sha256, &published.parts_sha256) {
            if pinned.len() != now.len() || !pinned.iter().zip(now).all(|(a, b)| same(a, b)) {
                return None;
            }
        }
        return Some(Update {
            file: row.file.clone(),
            sha256: want.to_ascii_lowercase(),
            size_bytes: Some(published.size),
            commit: published.last_commit,
            revision: None,
            unconfirmed: false,
        });
    }
    // a Hub install: only the Hub knows
    let file = sidecar.file.as_deref()?;
    if is_commit(&sidecar.revision) {
        return None;
    }
    let published = lookup?(&sidecar.hf_repo, &sidecar.revision, file).ok()??;
    let s = published.sha256?;
    (!same(&s, have)).then(|| Update {
        file: file.to_string(),
        sha256: s.to_ascii_lowercase(),
        size_bytes: Some(published.size),
        commit: published.last_commit,
        revision: (!sidecar.revision.is_empty() && sidecar.revision != DEFAULT_REVISION)
            .then(|| sidecar.revision.clone()),
        unconfirmed: false,
    })
}

fn check_path(artifact: &Path) -> Option<PathBuf> {
    Some(artifact.parent()?.join(CHECK_FILE))
}

/// The kept check of `artifact`, when it still answers: made for the bytes
/// installed now, compared with what they would be compared with now (the
/// same repo, file and revision, and for a catalog install the same row
/// hash). An install pinned to a commit has no update whatever was kept.
pub fn kept_check(catalog: &CatalogRegistry, artifact: &Path) -> Option<Check> {
    let (_, sidecar) = sidecar_of(artifact)?;
    let have = comparable(&sidecar)?;
    let source = source_of(catalog, &sidecar)?;
    let mut check: Check =
        serde_json::from_slice(&std::fs::read(check_path(artifact)?).ok()?).ok()?;
    if !same(&check.installed_sha256, have) || check.source.as_ref() != Some(&source) {
        return None;
    }
    if source.pinned() {
        check.update = None;
    }
    Some(check)
}

fn keep(artifact: &Path, check: &Check) {
    if let (Some(path), Ok(json)) = (check_path(artifact), serde_json::to_vec_pretty(check)) {
        let _ = std::fs::write(path, json);
    }
}

/// Check `artifact` now, unless a check that still answers
/// ([`kept_check`]) was kept less than `max_age` seconds before `now` (then
/// that one does). The result is kept, a failed lookup's too, so a source
/// that cannot be reached is not asked again before `max_age` either.
pub fn check(
    catalog: &CatalogRegistry,
    artifact: &Path,
    now: u64,
    max_age: Option<u64>,
    lookup: Lookup,
) -> Option<Check> {
    let (_, sidecar) = sidecar_of(artifact)?;
    let have = comparable(&sidecar)?.to_string();
    let kept = kept_check(catalog, artifact);
    if let Some(age) = max_age {
        if kept
            .as_ref()
            .is_some_and(|k| k.checked_at <= now && now - k.checked_at < age)
        {
            return kept;
        }
    }
    let update = installed_update(catalog, artifact, Some(lookup));
    // the same update keeps when it was last said
    let notified_at = kept
        .filter(|k| k.update.as_ref().map(|u| &u.sha256) == update.as_ref().map(|u| &u.sha256))
        .map_or(0, |k| k.notified_at);
    let fresh = Check {
        checked_at: now,
        installed_sha256: have,
        source: source_of(catalog, &sidecar),
        update,
        notified_at,
    };
    keep(artifact, &fresh);
    Some(fresh)
}

/// Record that a runtime start said there is an update, at `now`.
pub fn mark_notified(catalog: &CatalogRegistry, artifact: &Path, now: u64) {
    if let Some(mut k) = kept_check(catalog, artifact) {
        k.notified_at = now;
        keep(artifact, &k);
    }
}

/// What is known of `artifact` without the network: the kept check while it
/// still answers, else the catalog's row alone (a catalog install only; the
/// Hub has not confirmed it).
pub fn known_update(catalog: &CatalogRegistry, artifact: &Path) -> Option<Update> {
    match kept_check(catalog, artifact) {
        Some(k) => k.update,
        None => installed_update(catalog, artifact, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Catalog;
    use std::cell::Cell;

    const ID: &str = "basecompute/Demo-7B";
    const OLD: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const NEW: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    fn catalog(sha: &str) -> CatalogRegistry {
        CatalogRegistry::from_catalog(
            Catalog::from_json(&format!(
                r#"{{"schema":1,"updated":"x","models":[
                    {{"id":"{ID}","hf_repo":"{ID}","file":"Demo-7B-Q4.base","quant":"default-q4",
                      "size":40,"sha256":"{sha}"}}]}}"#
            ))
            .unwrap(),
        )
    }

    /// An installed file with the sidecar a pull writes.
    fn install(
        root: &Path,
        variant: &str,
        kind: &str,
        revision: &str,
        edit: impl FnOnce(&mut HubSidecar),
    ) -> PathBuf {
        let vdir = cache::variant_dir(root, ID, variant).unwrap();
        std::fs::create_dir_all(&vdir).unwrap();
        let artifact = cache::base_artifact_path(&vdir);
        std::fs::write(&artifact, b"BASE").unwrap();
        let mut s = HubSidecar {
            id: ID.into(),
            source_kind: kind.into(),
            hf_repo: ID.into(),
            source_repo: None,
            revision: revision.into(),
            variant: variant.into(),
            profile: None,
            pulled_at: "0".into(),
            base_sha256: Some(OLD.into()),
            file: Some("Demo-7B-Medium.base".into()),
        };
        edit(&mut s);
        cache::write_sidecar(&vdir, &s).unwrap();
        artifact
    }

    fn published(sha: &str) -> PublishedFile {
        PublishedFile {
            size: 50,
            sha256: Some(sha.into()),
            last_commit: Some(FileCommit {
                id: "c".repeat(40),
                title: "MTP head updated".into(),
                date: "2026-12-15T07:08:45.000Z".into(),
            }),
            parts_sha256: None,
        }
    }

    #[test]
    fn a_catalog_install_is_behind_when_its_row_names_other_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let a = install(tmp.path(), "default-q4", "catalog", "main", |s| {
            s.file = Some("Demo-7B-Q4.base".into())
        });
        // the catalog alone
        assert_eq!(installed_update(&catalog(OLD), &a, None), None);
        let u = installed_update(&catalog(NEW), &a, None).expect("an update");
        assert_eq!(
            (u.file.as_str(), u.sha256.as_str(), u.size_bytes, u.commit),
            ("Demo-7B-Q4.base", NEW, Some(40), None)
        );
        // the row's word alone
        assert!(u.unconfirmed);
        // hashes compare whatever their case
        assert_eq!(
            installed_update(&catalog(&OLD.to_ascii_uppercase()), &a, None),
            None
        );

        // the Hub, asked, has the row's bytes: the update carries its commit
        let hub_new: Lookup = &|repo, rev, f| {
            assert_eq!((repo, rev, f), (ID, "main", "Demo-7B-Q4.base"));
            Ok(Some(published(NEW)))
        };
        let u = installed_update(&catalog(NEW), &a, Some(hub_new)).unwrap();
        assert!(!u.unconfirmed);
        assert_eq!(u.commit.unwrap().title, "MTP head updated");
        // the Hub still serves the installed bytes: the catalog is off, no update
        let hub_old: Lookup = &|_, _, _| Ok(Some(published(OLD)));
        assert_eq!(installed_update(&catalog(NEW), &a, Some(hub_old)), None);
        // the Hub cannot be reached: the catalog answers
        let down: Lookup = &|_, _, _| anyhow::bail!("offline");
        let u = installed_update(&catalog(NEW), &a, Some(down)).unwrap();
        assert_eq!((u.sha256.as_str(), u.unconfirmed), (NEW, true));
        // the row's file is gone from the repo: nothing a pull could fetch
        let gone: Lookup = &|_, _, _| Ok(None);
        assert_eq!(installed_update(&catalog(NEW), &a, Some(gone)), None);
    }

    #[test]
    fn a_hub_install_is_behind_when_the_hub_has_other_bytes_under_its_name() {
        let tmp = tempfile::tempdir().unwrap();
        let a = install(
            tmp.path(),
            "file-demo-7b-medium-0a1b2c3d",
            "huggingface",
            "main",
            |_| {},
        );
        let asked = Cell::new(0);
        let hub_new: Lookup = &|repo, rev, f| {
            asked.set(asked.get() + 1);
            assert_eq!((repo, rev, f), (ID, "main", "Demo-7B-Medium.base"));
            Ok(Some(published(NEW)))
        };
        let u = installed_update(&catalog(NEW), &a, Some(hub_new)).unwrap();
        assert_eq!(
            (u.file.as_str(), u.sha256.as_str(), u.size_bytes),
            ("Demo-7B-Medium.base", NEW, Some(50))
        );
        assert_eq!(asked.get(), 1);
        let hub_old: Lookup = &|_, _, _| Ok(Some(published(OLD)));
        assert_eq!(installed_update(&catalog(NEW), &a, Some(hub_old)), None);
        // no network, a failed lookup, a file no longer there, a file with no hash: nothing said
        assert_eq!(installed_update(&catalog(NEW), &a, None), None);
        let down: Lookup = &|_, _, _| anyhow::bail!("offline");
        assert_eq!(installed_update(&catalog(NEW), &a, Some(down)), None);
        let gone: Lookup = &|_, _, _| Ok(None);
        assert_eq!(installed_update(&catalog(NEW), &a, Some(gone)), None);
        let inline: Lookup = &|_, _, _| {
            Ok(Some(PublishedFile {
                size: 3,
                sha256: None,
                last_commit: None,
                parts_sha256: None,
            }))
        };
        assert_eq!(installed_update(&catalog(NEW), &a, Some(inline)), None);
    }

    /// Installed A, catalog B, Hub C: a forced pull of the row downloads C
    /// and discards it for not being B, so nothing is offered, kept or
    /// listed until the catalog names what the Hub publishes.
    #[test]
    fn a_hub_ahead_of_the_catalog_is_no_update_a_pull_could_take() {
        const THIRD: &str = "3333333333333333333333333333333333333333333333333333333333333333";
        let tmp = tempfile::tempdir().unwrap();
        let a = install(tmp.path(), "default-q4", "catalog", "main", |s| {
            s.file = Some("Demo-7B-Q4.base".into())
        });
        let hub_third: Lookup = &|_, _, _| Ok(Some(published(THIRD)));
        assert_eq!(
            installed_update(&catalog(NEW), &a, Some(hub_third)),
            None,
            "installed {OLD}, catalog {NEW}, Hub {THIRD}"
        );
        // the check is kept with no update in it, so `list` shows none either
        let c = check(&catalog(NEW), &a, 1000, None, hub_third).unwrap();
        assert_eq!(c.update, None);
        assert_eq!(known_update(&catalog(NEW), &a), None);
        // once the catalog names the Hub's file, it is the update
        let u = installed_update(&catalog(THIRD), &a, Some(hub_third)).unwrap();
        assert_eq!((u.sha256.as_str(), u.size_bytes), (THIRD, Some(50)));
        let c = check(&catalog(THIRD), &a, 2000, None, hub_third).unwrap();
        assert_eq!(c.update.unwrap().sha256, THIRD);
        assert_eq!(known_update(&catalog(THIRD), &a).unwrap().sha256, THIRD);
    }

    /// A Hub install's update names the branch it was taken from when that is
    /// not the default one; a catalog install's never does.
    #[test]
    fn an_update_carries_the_branch_a_hub_install_was_taken_from() {
        let tmp = tempfile::tempdir().unwrap();
        let on_dev = install(tmp.path(), "file-dev", "huggingface", "dev", |_| {});
        let on_main = install(tmp.path(), "file-main", "huggingface", "main", |_| {});
        let cat = install(tmp.path(), "default-q4", "catalog", "main", |s| {
            s.file = Some("Demo-7B-Q4.base".into())
        });
        let asked = std::cell::RefCell::new(Vec::new());
        let hub: Lookup = &|_, rev, _| {
            asked.borrow_mut().push(rev.to_string());
            Ok(Some(published(NEW)))
        };
        let u = installed_update(&catalog(NEW), &on_dev, Some(hub)).unwrap();
        assert_eq!(u.revision.as_deref(), Some("dev"));
        let u = installed_update(&catalog(NEW), &on_main, Some(hub)).unwrap();
        assert_eq!(u.revision, None);
        let u = installed_update(&catalog(NEW), &cat, Some(hub)).unwrap();
        assert_eq!(u.revision, None);
        assert_eq!(*asked.borrow(), ["dev", "main", "main"]);
        // kept and read back with it
        check(&catalog(NEW), &on_dev, 1000, None, hub);
        assert_eq!(
            known_update(&catalog(NEW), &on_dev)
                .unwrap()
                .revision
                .as_deref(),
            Some("dev")
        );
        // a check kept before the field existed still reads
        let old: Check = serde_json::from_str(&format!(
            r#"{{"checked_at":1,"installed_sha256":"{OLD}",
                "update":{{"file":"f.base","sha256":"{NEW}"}}}}"#
        ))
        .unwrap();
        assert_eq!(old.update.unwrap().revision, None);
    }

    /// A bundle published in parts has no entry under its own name in the
    /// listing: it is compared by the whole-file hash its manifest states.
    #[test]
    fn a_split_bundle_is_compared_by_its_manifests_whole_file_hash() {
        use crate::fetch::testing::split_hub;
        const P0: &str = "a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0";
        const P1: &str = "b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1";
        const Q0: &str = "c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2";
        const Q1: &str = "d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3";
        let file = "Demo-7B-Medium.base";
        let tmp = tempfile::tempdir().unwrap();
        let unchanged = split_hub(ID, "main", file, OLD, [P0, P1]);
        let republished = split_hub(ID, "main", file, NEW, [Q0, Q1]);
        let asking = |hub: &crate::fetch::MockHub| {
            let endpoint = hub.endpoint.clone();
            move |repo: &str, rev: &str, f: &str| {
                crate::fetch::published_file_from(
                    &endpoint,
                    None,
                    repo,
                    rev,
                    f,
                    std::time::Duration::from_secs(10),
                )
            }
        };
        let (same_bytes, new_bytes) = (asking(&unchanged), asking(&republished));

        // a Hub install (`--file Demo-7B-Medium.base`): the sidecar records the logical name
        let hub_install = install(tmp.path(), "file-demo", "huggingface", "main", |_| {});
        assert_eq!(
            installed_update(&catalog(NEW), &hub_install, Some(&same_bytes)),
            None
        );
        let u = installed_update(&catalog(NEW), &hub_install, Some(&new_bytes))
            .expect("the republished bundle");
        assert_eq!(
            (u.file.as_str(), u.sha256.as_str(), u.size_bytes),
            (file, NEW, Some(64))
        );
        assert_eq!(u.commit.unwrap().date, "2026-12-15T07:08:45.000Z");

        // a catalog row of a split bundle pins the whole file and its parts
        let row = |sha: &str, parts: [&str; 2]| {
            CatalogRegistry::from_catalog(
                Catalog::from_json(&format!(
                    r#"{{"schema":1,"updated":"x","models":[
                        {{"id":"{ID}","hf_repo":"{ID}","file":"{file}","quant":"default-q4",
                          "size":64,"sha256":"{sha}","parts_sha256":["{}","{}"]}}]}}"#,
                    parts[0], parts[1]
                ))
                .unwrap(),
            )
        };
        let cat_install = install(tmp.path(), "default-q4", "catalog", "main", |_| {});
        // the row still names the installed bundle: nothing is asked
        let never: Lookup = &|_, _, _| panic!("looked up");
        assert_eq!(
            installed_update(&row(OLD, [P0, P1]), &cat_install, Some(never)),
            None
        );
        // the row changed and the Hub publishes what it names
        let u = installed_update(&row(NEW, [Q0, Q1]), &cat_install, Some(&new_bytes))
            .expect("the republished row");
        assert_eq!((u.sha256.as_str(), u.size_bytes), (NEW, Some(64)));
        // the row changed but the Hub still has the installed bundle: the
        // catalog is ahead, nothing to pull
        assert_eq!(
            installed_update(&row(NEW, [Q0, Q1]), &cat_install, Some(&same_bytes)),
            None
        );
        // the Hub's parts are not the ones the row pins (the same bytes cut
        // elsewhere): the pull would refuse them
        assert_eq!(
            installed_update(&row(NEW, [Q1, Q0]), &cat_install, Some(&new_bytes)),
            None
        );
    }

    #[test]
    fn conversions_pinned_installs_and_unhashed_installs_are_never_looked_up() {
        let tmp = tempfile::tempdir().unwrap();
        let never: Lookup = &|_, _, _| panic!("looked up");
        let converted = install(tmp.path(), "default-q8", "huggingface", "main", |s| {
            s.profile = Some("p".into())
        });
        let pinned = install(tmp.path(), "file-a", "huggingface", &"a".repeat(40), |_| {});
        let unhashed = install(tmp.path(), "file-b", "huggingface", "main", |s| {
            s.base_sha256 = None
        });
        let local = install(tmp.path(), "file-c", "local", "main", |_| {});
        for a in [&converted, &pinned, &unhashed, &local] {
            assert_eq!(
                installed_update(&catalog(NEW), a, Some(never)),
                None,
                "{}",
                a.display()
            );
        }
        // a catalog install of a variant the catalog no longer lists
        let unlisted = install(tmp.path(), "default-q2", "catalog", "main", |_| {});
        assert_eq!(
            installed_update(&catalog(NEW), &unlisted, Some(never)),
            None
        );
    }

    #[test]
    fn a_kept_check_answers_until_it_is_old_or_the_file_is_pulled_again() {
        let tmp = tempfile::tempdir().unwrap();
        let a = install(tmp.path(), "file-demo", "huggingface", "main", |_| {});
        let asked = Cell::new(0);
        let hub: Lookup = &|_, _, _| {
            asked.set(asked.get() + 1);
            Ok(Some(published(NEW)))
        };
        let day = 86_400;
        let c = check(&catalog(NEW), &a, 1000, Some(day), hub).unwrap();
        assert_eq!(
            (c.checked_at, c.update.as_ref().map(|u| u.sha256.as_str())),
            (1000, Some(NEW))
        );
        assert_eq!(asked.get(), 1);
        // within the day: the kept check, no lookup; `list` reads it too
        assert_eq!(
            check(&catalog(NEW), &a, 1000 + day - 1, Some(day), hub)
                .unwrap()
                .checked_at,
            1000
        );
        assert_eq!(asked.get(), 1);
        assert_eq!(known_update(&catalog(NEW), &a).unwrap().sha256, NEW);
        // a day on: looked up again
        check(&catalog(NEW), &a, 1000 + day, Some(day), hub);
        assert_eq!(asked.get(), 2);
        // no age given (a pull): looked up every time
        check(&catalog(NEW), &a, 1000 + day, None, hub);
        assert_eq!(asked.get(), 3);

        // the notice time survives a check that finds the same update
        mark_notified(&catalog(NEW), &a, 5000);
        assert_eq!(
            check(&catalog(NEW), &a, 6000, None, hub)
                .unwrap()
                .notified_at,
            5000
        );

        // a failed lookup is kept as a check, so it is not retried within the day
        let down: Lookup = &|_, _, _| {
            asked.set(asked.get() + 1);
            anyhow::bail!("offline")
        };
        let c = check(&catalog(NEW), &a, 10 * day, Some(day), down).unwrap();
        assert_eq!((c.checked_at, c.update), (10 * day, None));
        check(&catalog(NEW), &a, 10 * day + 60, Some(day), down);
        assert_eq!(asked.get(), 5);

        // pulled again: the kept check was for other bytes and answers nothing
        let vdir = a.parent().unwrap();
        let mut s = cache::read_sidecar(vdir).unwrap().unwrap();
        s.base_sha256 = Some(NEW.into());
        cache::write_sidecar(vdir, &s).unwrap();
        assert_eq!(kept_check(&catalog(NEW), &a), None);
        assert_eq!(known_update(&catalog(NEW), &a), None);
    }

    /// Rewrite the sidecar of `artifact` as another pull of it would.
    fn repull(artifact: &Path, edit: impl FnOnce(&mut HubSidecar)) {
        let vdir = artifact.parent().unwrap();
        let mut s = cache::read_sidecar(vdir).unwrap().unwrap();
        edit(&mut s);
        cache::write_sidecar(vdir, &s).unwrap();
    }

    /// The same bytes pulled again from somewhere else are another install as
    /// far as a kept check goes: pinned to the commit that has them, the
    /// notice that named the branch must not come back and undo the pin.
    #[test]
    fn a_kept_check_does_not_outlive_the_source_it_compared() {
        let tmp = tempfile::tempdir().unwrap();
        let day = 86_400;
        let never: Lookup = &|_, _, _| panic!("looked up");
        let asked = std::cell::RefCell::new(Vec::new());
        let hub: Lookup = &|repo, rev, f| {
            asked.borrow_mut().push(format!("{repo}@{rev}/{f}"));
            Ok(Some(published(NEW)))
        };

        // installed from `dev`; a pull finds the newer file there
        let a = install(tmp.path(), "file-demo", "huggingface", "dev", |_| {});
        let c = check(&catalog(NEW), &a, 1000, None, hub).unwrap();
        let src = c.source.clone().expect("what it compared");
        assert_eq!(
            (
                src.kind.as_str(),
                src.repo.as_str(),
                src.file.as_str(),
                src.revision.as_str()
            ),
            ("huggingface", ID, "Demo-7B-Medium.base", "dev")
        );
        assert_eq!(
            known_update(&catalog(NEW), &a).unwrap().revision.as_deref(),
            Some("dev")
        );

        // the same bytes, pinned to the commit that has them: no update is
        // known, and a start neither reuses the kept one nor asks
        repull(&a, |s| s.revision = "a".repeat(40));
        assert_eq!(kept_check(&catalog(NEW), &a), None);
        assert_eq!(known_update(&catalog(NEW), &a), None);
        let c = check(&catalog(NEW), &a, 1000 + 60, Some(day), never).unwrap();
        assert_eq!(c.update, None);
        assert_eq!(known_update(&catalog(NEW), &a), None);
        // even a kept file that names one for the pin is not believed
        let mut forged = c.clone();
        forged.update = Some(Update {
            file: "Demo-7B-Medium.base".into(),
            sha256: NEW.into(),
            size_bytes: None,
            commit: None,
            revision: Some("dev".into()),
            unconfirmed: false,
        });
        keep(&a, &forged);
        assert_eq!(kept_check(&catalog(NEW), &a).unwrap().update, None);
        assert_eq!(known_update(&catalog(NEW), &a), None);

        // back on a branch, another one: looked up there, inside the day
        repull(&a, |s| s.revision = "main".into());
        assert_eq!(kept_check(&catalog(NEW), &a), None);
        let c = check(&catalog(NEW), &a, 1000 + 120, Some(day), hub).unwrap();
        assert_eq!(c.update.unwrap().revision, None);
        assert_eq!(
            asked.borrow().last().unwrap(),
            &format!("{ID}@main/Demo-7B-Medium.base")
        );
        // and the same for another repo or another file of it
        let n = asked.borrow().len();
        repull(&a, |s| s.hf_repo = "mirror/Demo-7B".into());
        check(&catalog(NEW), &a, 1000 + 180, Some(day), hub);
        repull(&a, |s| s.file = Some("Demo-7B-Large.base".into()));
        check(&catalog(NEW), &a, 1000 + 240, Some(day), hub);
        assert_eq!(
            asked.borrow()[n..],
            [
                "mirror/Demo-7B@main/Demo-7B-Medium.base".to_string(),
                "mirror/Demo-7B@main/Demo-7B-Large.base".to_string()
            ]
        );
        // unchanged since: the kept check answers, nothing is asked
        check(&catalog(NEW), &a, 1000 + 300, Some(day), never);

        // a check kept before the source was recorded is not reused
        let mut old = kept_check(&catalog(NEW), &a).unwrap();
        old.source = None;
        keep(&a, &old);
        assert_eq!(kept_check(&catalog(NEW), &a), None);
    }

    /// A catalog install's kept check was judged by one row: when the row
    /// goes back to the installed file, or on to another, it says nothing.
    #[test]
    fn a_kept_check_does_not_outlive_the_catalog_row_it_was_judged_by() {
        const THIRD: &str = "3333333333333333333333333333333333333333333333333333333333333333";
        let tmp = tempfile::tempdir().unwrap();
        let day = 86_400;
        let a = install(tmp.path(), "default-q4", "catalog", "main", |s| {
            s.file = Some("Demo-7B-Q4.base".into())
        });
        let hub_new: Lookup = &|_, _, _| Ok(Some(published(NEW)));
        let c = check(&catalog(NEW), &a, 1000, None, hub_new).unwrap();
        assert_eq!(c.source.unwrap().row_sha256.as_deref(), Some(NEW));
        assert_eq!(known_update(&catalog(NEW), &a).unwrap().sha256, NEW);

        // the row is rolled back to the installed file: nothing to say, to
        // `list` or to a start, and nothing to ask
        let never: Lookup = &|_, _, _| panic!("looked up");
        assert_eq!(known_update(&catalog(OLD), &a), None);
        let c = check(&catalog(OLD), &a, 1000 + 60, Some(day), never).unwrap();
        assert_eq!(c.update, None);
        assert_eq!(known_update(&catalog(OLD), &a), None);

        // the row moves on to a third file: the kept check (for the row at
        // OLD) is not it, `list` has the row alone, and a start asks the Hub
        let third = known_update(&catalog(THIRD), &a).unwrap();
        assert_eq!((third.sha256.as_str(), third.commit), (THIRD, None));
        let asked = Cell::new(0);
        let hub_third: Lookup = &|_, _, _| {
            asked.set(asked.get() + 1);
            Ok(Some(published(THIRD)))
        };
        let c = check(&catalog(THIRD), &a, 1000 + 120, Some(day), hub_third).unwrap();
        assert_eq!((asked.get(), c.update.unwrap().sha256.as_str()), (1, THIRD));
    }

    /// A split bundle's row pins its parts as well as the whole: when only
    /// the parts change, the whole file's hash the same, a kept check is as
    /// stale as when the whole does. Both ways: a confirmed update whose
    /// parts the row no longer names, and a "nothing to pull" the row has
    /// since been corrected for.
    #[test]
    fn a_kept_check_does_not_outlive_the_parts_its_row_pinned() {
        use crate::fetch::testing::split_hub;
        const Q0: &str = "c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2";
        const Q1: &str = "d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3d3";
        let file = "Demo-7B-Medium.base";
        let tmp = tempfile::tempdir().unwrap();
        let day = 86_400;
        let a = install(tmp.path(), "default-q4", "catalog", "main", |_| {});
        let row = |parts: [&str; 2]| {
            CatalogRegistry::from_catalog(
                Catalog::from_json(&format!(
                    r#"{{"schema":1,"updated":"x","models":[
                        {{"id":"{ID}","hf_repo":"{ID}","file":"{file}","quant":"default-q4",
                          "size":64,"sha256":"{NEW}","parts_sha256":["{}","{}"]}}]}}"#,
                    parts[0],
                    parts[1].to_ascii_uppercase()
                ))
                .unwrap(),
            )
        };
        // the Hub publishes NEW in the parts Q0, Q1
        let hub = split_hub(ID, "main", file, NEW, [Q0, Q1]);
        let asked = Cell::new(0);
        let ask: Lookup = &|repo, rev, f| {
            asked.set(asked.get() + 1);
            crate::fetch::published_file_from(
                &hub.endpoint,
                None,
                repo,
                rev,
                f,
                std::time::Duration::from_secs(10),
            )
        };
        let (right, cut_elsewhere) = (row([Q0, Q1]), row([Q1, Q0]));

        // confirmed against the row that names those parts, and kept
        let c = check(&right, &a, 1000, Some(day), ask).unwrap();
        assert_eq!(c.update.as_ref().map(|u| u.unconfirmed), Some(false));
        assert_eq!(
            c.source.unwrap().row_parts_sha256,
            Some(vec![Q0.to_string(), Q1.to_string()]),
            "in order, whatever their case in the catalog"
        );
        check(&right, &a, 1000 + 60, Some(day), ask);
        assert_eq!(asked.get(), 1, "the kept check answers");

        // the row now names other parts for the same whole: the kept
        // confirmation is not for it. `list` has the row alone; a start asks
        // again and finds nothing the pull could take.
        let known = known_update(&cut_elsewhere, &a).unwrap();
        assert!(known.unconfirmed);
        let c = check(&cut_elsewhere, &a, 1000 + 120, Some(day), ask).unwrap();
        assert_eq!((asked.get(), c.update), (2, None));
        assert_eq!(known_update(&cut_elsewhere, &a), None);

        // the row is corrected: that "nothing" is not for it either
        let c = check(&right, &a, 1000 + 180, Some(day), ask).unwrap();
        assert_eq!(asked.get(), 3);
        assert_eq!(c.update.unwrap().sha256, NEW);
        assert!(!known_update(&right, &a).unwrap().unconfirmed);
    }

    /// A row for another backend is one `basert pull` refuses: it is no
    /// update, and an earlier notice does not survive the row becoming one.
    #[test]
    fn a_row_this_client_cannot_run_is_no_update() {
        let here = CatalogRegistry::client_backend();
        let there = if here == "cuda" { "metal" } else { "cuda" };
        let rows = |backends: &[Option<&str>]| {
            let rows: Vec<String> = backends
                .iter()
                .map(|b| {
                    let backend = b.map_or(String::new(), |b| format!(r#","backend":"{b}""#));
                    format!(
                        r#"{{"id":"{ID}","hf_repo":"{ID}","file":"Demo-7B-Q4.base",
                             "quant":"default-q4","size":40,"sha256":"{NEW}"{backend}}}"#
                    )
                })
                .collect();
            CatalogRegistry::from_catalog(
                Catalog::from_json(&format!(
                    r#"{{"schema":1,"updated":"x","models":[{}]}}"#,
                    rows.join(",")
                ))
                .unwrap(),
            )
        };
        let tmp = tempfile::tempdir().unwrap();
        let day = 86_400;
        let a = install(tmp.path(), "default-q4", "catalog", "main", |s| {
            s.file = Some("Demo-7B-Q4.base".into())
        });
        let hub_new: Lookup = &|_, _, _| Ok(Some(published(NEW)));
        let never: Lookup = &|_, _, _| panic!("looked up");

        // a row every backend runs: an update, kept
        let universal = rows(&[None]);
        assert!(check(&universal, &a, 1000, Some(day), hub_new)
            .unwrap()
            .update
            .is_some());
        assert!(known_update(&universal, &a).is_some());

        // the catalog now has the variant for the other backend only
        let theirs = rows(&[Some(there)]);
        assert_eq!(installed_update(&theirs, &a, Some(never)), None);
        assert_eq!(installed_update(&theirs, &a, None), None);
        assert_eq!(
            known_update(&theirs, &a),
            None,
            "the kept notice is not reused"
        );
        assert_eq!(
            check(&theirs, &a, 1000 + 60, Some(day), never)
                .unwrap()
                .update,
            None
        );
        // with a row for each, this client's is the one judged by
        let both = rows(&[Some(there), Some(here)]);
        assert_eq!(
            installed_update(&both, &a, Some(hub_new)).unwrap().sha256,
            NEW
        );
    }

    #[test]
    fn without_a_kept_check_list_knows_only_what_the_catalog_says() {
        let tmp = tempfile::tempdir().unwrap();
        let cat = install(tmp.path(), "default-q4", "catalog", "main", |_| {});
        let hub = install(tmp.path(), "file-demo", "huggingface", "main", |_| {});
        assert_eq!(known_update(&catalog(NEW), &cat).unwrap().sha256, NEW);
        assert_eq!(known_update(&catalog(NEW), &hub), None);
    }
}
