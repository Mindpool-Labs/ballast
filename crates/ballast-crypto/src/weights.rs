// SPDX-License-Identifier: Apache-2.0

//! Streaming SHA-256 manifest over a local weight directory.
//!
//! The manifest folds, for each regular file in sorted relative-path order:
//! `u32_be(path.len()) || path_bytes || u64_be(file_len) || sha256(file)`.
//! The root digest is the SHA-256 of that concatenation.

use std::fs::{self, File};
use std::io::{ErrorKind, Read};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use aws_lc_rs::digest::{Context, SHA256};
use ballast_core::schema::WeightVerificationMode;

use crate::{CryptoError, Result};

/// Read buffer size for streaming file hashes.
const CHUNK_BYTES: usize = 64 * 1024;

/// Crate-sealed proof that a weight directory was measured by [`verify_weights_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedWeights {
    manifest_sha256: String,
    mode: WeightVerificationMode,
}

impl VerifiedWeights {
    /// Creates the token after a successful measurement.
    pub(crate) const fn new(manifest_sha256: String, mode: WeightVerificationMode) -> Self {
        Self {
            manifest_sha256,
            mode,
        }
    }

    /// Returns the lowercase hex root manifest digest.
    #[must_use]
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Returns `PinnedLocalDir` when an expected digest matched, otherwise `MeasuredLocalDir`.
    #[must_use]
    pub const fn verification_mode(&self) -> WeightVerificationMode {
        self.mode
    }
}

/// One regular file found by [`collect_files`].
pub(crate) struct FileEntry {
    pub(crate) relative: String,
    pub(crate) absolute: PathBuf,
}

/// Folds per-file digests into the root manifest digest, in the order the caller adds them.
pub(crate) struct ManifestFolder {
    root: Context,
}

impl ManifestFolder {
    pub(crate) fn new() -> Self {
        Self {
            root: Context::new(&SHA256),
        }
    }

    /// Adds one file: `u32_be(path.len()) || path || u64_be(length) || digest`.
    pub(crate) fn add_file(
        &mut self,
        relative: &[u8],
        length: u64,
        digest: &[u8; 32],
    ) -> Result<()> {
        let path_len =
            u32::try_from(relative.len()).map_err(|_| CryptoError::WeightsNonUtf8Path)?;
        self.root.update(&path_len.to_be_bytes());
        self.root.update(relative);
        self.root.update(&length.to_be_bytes());
        self.root.update(digest);
        Ok(())
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        crate::fixed(self.root.finish().as_ref())
    }
}

/// Measures a local weight directory and optionally checks it against a pinned digest.
///
/// Symlinks, non-regular files, and empty directories fail the call. When
/// `expected_sha256` is `Some`, the measured digest must equal it and the
/// result reports `PinnedLocalDir`. When it is `None`, the result reports
/// `MeasuredLocalDir`.
///
/// # Errors
/// Returns [`CryptoError`] on I/O failure, a rejected entry, a malformed pin,
/// or a digest mismatch.
pub fn verify_weights_path(path: &Path, expected_sha256: Option<&str>) -> Result<VerifiedWeights> {
    verify_weights_path_inner(path, expected_sha256, false)
}

/// Measures a weight directory on a confidential tier, verifying RAM residency (`ramfs` on Linux)
/// and pinning every opened file to the root directory's filesystem device (`st_dev`) so nested
/// mounts or path swaps fail closed in a single measurement pass.
///
/// # Errors
/// Returns [`CryptoError`] on non-Linux confidential tiers, non-`ramfs` mounts, mount crossings,
/// symlinks, non-regular files, or digest mismatches.
pub fn verify_weights_path_ramfs(path: &Path, expected_sha256: &str) -> Result<VerifiedWeights> {
    verify_weights_path_inner(path, Some(expected_sha256), true)
}

fn verify_weights_path_inner(
    path: &Path,
    expected_sha256: Option<&str>,
    require_ramfs: bool,
) -> Result<VerifiedWeights> {
    let expected = expected_sha256.map(parse_expected_digest).transpose()?;

    #[cfg(unix)]
    let (root_file, root_dev) = {
        use rustix::fs::{open, Mode, OFlags};
        let fd = open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|err| {
            if err == rustix::io::Errno::LOOP
                || (err == rustix::io::Errno::NOTDIR
                    && fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()))
            {
                CryptoError::WeightsSymlink(display(path))
            } else if err == rustix::io::Errno::NOTDIR {
                CryptoError::WeightsRootNotDirectory
            } else {
                CryptoError::Io(err.to_string())
            }
        })?;
        let file = File::from(fd);
        let meta = file.metadata()?;
        if !meta.is_dir() {
            return Err(CryptoError::WeightsRootNotDirectory);
        }
        if require_ramfs {
            verify_fd_is_ramfs(&file)?;
        }
        let dev = meta.dev();
        (file, dev)
    };
    #[cfg(not(unix))]
    {
        if require_ramfs {
            return Err(CryptoError::Io(
                "confidential ramfs weight verification requires Linux".to_owned(),
            ));
        }
        let root_meta = fs::symlink_metadata(path)?;
        if root_meta.file_type().is_symlink() {
            return Err(CryptoError::WeightsSymlink(display(path)));
        }
        if !root_meta.is_dir() {
            return Err(CryptoError::WeightsRootNotDirectory);
        }
    }

    let mut files = Vec::new();
    collect_files(path, "", &mut files)?;
    files.sort_by(|a, b| a.relative.as_bytes().cmp(b.relative.as_bytes()));

    let mut root = ManifestFolder::new();
    for file in &files {
        let opened = open_regular_file(&file.absolute)?;
        #[cfg(unix)]
        {
            let meta = opened.metadata()?;
            if meta.dev() != root_dev {
                return Err(CryptoError::WeightsNonRegular(file.relative.clone()));
            }
            if require_ramfs {
                verify_fd_is_ramfs(&opened)?;
            }
        }
        let (digest, length) = stream_sha256(opened)?;
        root.add_file(file.relative.as_bytes(), length, &digest)?;
    }
    #[cfg(unix)]
    drop(root_file);
    let manifest: [u8; 32] = root.finish();
    let manifest_hex = hex::encode(manifest);

    match expected {
        Some(pin) if pin != manifest => Err(CryptoError::WeightsDigestMismatch),
        Some(_) => Ok(VerifiedWeights::new(
            manifest_hex,
            WeightVerificationMode::PinnedLocalDir,
        )),
        None => Ok(VerifiedWeights::new(
            manifest_hex,
            WeightVerificationMode::MeasuredLocalDir,
        )),
    }
}

#[cfg(unix)]
fn verify_fd_is_ramfs(file: &File) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        const RAMFS_MAGIC: i128 = 0x8584_58f6;
        let stat = rustix::fs::fstatfs(file).map_err(|err| CryptoError::Io(err.to_string()))?;
        if i128::from(stat.f_type) != RAMFS_MAGIC {
            return Err(CryptoError::Io(
                "confidential adapter weights directory must reside on Linux ramfs".to_owned(),
            ));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        Err(CryptoError::Io(
            "confidential ramfs weight verification requires Linux".to_owned(),
        ))
    }
}

/// Walks one directory and appends its regular files. Rejects symlinks, other entry
/// kinds, and any directory with no entries.
pub(crate) fn collect_files(dir: &Path, prefix: &str, out: &mut Vec<FileEntry>) -> Result<()> {
    let mut entries = 0usize;
    for item in fs::read_dir(dir)? {
        let entry = item?;
        entries = entries.saturating_add(1);

        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| CryptoError::WeightsNonUtf8Path)?;
        let relative = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let absolute = entry.path();
        let file_type = entry.file_type()?;

        if file_type.is_symlink() {
            return Err(CryptoError::WeightsSymlink(relative));
        } else if file_type.is_dir() {
            collect_files(&absolute, &relative, out)?;
        } else if file_type.is_file() {
            out.push(FileEntry { relative, absolute });
        } else {
            return Err(CryptoError::WeightsNonRegular(relative));
        }
    }
    if entries == 0 {
        return Err(CryptoError::WeightsEmptyDirectory(display(dir)));
    }
    Ok(())
}

/// Streams any reader through SHA-256 in 64 KiB chunks. Returns the digest and the byte count read.
pub(crate) fn stream_sha256<R: Read>(mut reader: R) -> Result<([u8; 32], u64)> {
    let mut ctx = Context::new(&SHA256);
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut total: u64 = 0;
    loop {
        let read = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        };
        let chunk = buf
            .get(..read)
            .ok_or(CryptoError::Io("read length out of range".to_owned()))?;
        ctx.update(chunk);
        let read_u64 = u64::try_from(read).map_err(|_| CryptoError::Io("read size".to_owned()))?;
        total = total.saturating_add(read_u64);
    }
    Ok((crate::fixed(ctx.finish().as_ref()), total))
}

/// Opens one file for hashing. On unix, the device and inode captured before
/// the open must match the opened handle, so a swap during the open fails closed.
pub(crate) fn open_regular_file(path: &Path) -> Result<File> {
    #[cfg(unix)]
    let pinned = pinned_identity(path)?;
    let file = File::open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(CryptoError::WeightsNonRegular(display(path)));
    }
    #[cfg(unix)]
    verify_opened_identity(path, pinned, &opened)?;
    Ok(file)
}

/// Captures the device and inode of a path before it is opened.
#[cfg(unix)]
fn pinned_identity(path: &Path) -> Result<(u64, u64)> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(CryptoError::WeightsSymlink(display(path)));
    }
    if !meta.is_file() {
        return Err(CryptoError::WeightsNonRegular(display(path)));
    }
    Ok((meta.dev(), meta.ino()))
}

/// Fails closed when an opened handle is not the object whose identity was captured.
#[cfg(unix)]
fn verify_opened_identity(path: &Path, pinned: (u64, u64), opened: &fs::Metadata) -> Result<()> {
    if (opened.dev(), opened.ino()) != pinned {
        return Err(CryptoError::WeightsIdentityChanged(display(path)));
    }
    Ok(())
}

pub(crate) fn parse_expected_digest(value: &str) -> Result<[u8; 32]> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !valid {
        return Err(CryptoError::InvalidExpectedDigest);
    }
    let bytes = hex::decode(value).map_err(|_| CryptoError::InvalidExpectedDigest)?;
    <[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| CryptoError::InvalidExpectedDigest)
}

pub(crate) fn display(path: &Path) -> String {
    path.display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    /// Golden digest from an independent Python `hashlib` reference of the manifest format.
    const GOLDEN_SMALL_TREE: &str =
        "04668546a1693b846b07d1d4b1c207ef5118ffd5a0bd11b9af395757691f2eb0";
    /// Golden digest for `big.bin` = bytes `i % 251` for `i` in `0..200_000` (spans 4 chunks).
    const GOLDEN_BIG_FILE: &str =
        "b7e96d399f40fe749b58df3a46dfe16c5f1d95e47d5710dc761724c6331d116f";

    fn small_tree(dir: &Path) -> std::io::Result<()> {
        fs::create_dir_all(dir.join("a"))?;
        fs::write(dir.join("two.txt"), b"world")?;
        fs::write(dir.join("a").join("one.bin"), b"hello")?;
        Ok(())
    }

    #[test]
    fn golden_manifest_matches_reference_and_ignores_creation_order(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        small_tree(tmp.path())?;
        let verified = verify_weights_path(tmp.path(), None)?;
        assert_eq!(verified.manifest_sha256(), GOLDEN_SMALL_TREE);
        assert_eq!(
            verified.verification_mode(),
            WeightVerificationMode::MeasuredLocalDir
        );

        let reversed = tempfile::tempdir()?;
        fs::create_dir_all(reversed.path().join("a"))?;
        fs::write(reversed.path().join("a").join("one.bin"), b"hello")?;
        fs::write(reversed.path().join("two.txt"), b"world")?;
        assert_eq!(
            verify_weights_path(reversed.path(), None)?.manifest_sha256(),
            GOLDEN_SMALL_TREE
        );
        Ok(())
    }

    #[test]
    fn streaming_hash_matches_reference_across_chunk_boundaries(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let content: Vec<u8> = (0..200_000usize)
            .map(|i| u8::try_from(i % 251).unwrap_or(0))
            .collect();
        fs::write(tmp.path().join("big.bin"), &content)?;
        assert_eq!(
            verify_weights_path(tmp.path(), None)?.manifest_sha256(),
            GOLDEN_BIG_FILE
        );
        Ok(())
    }

    #[test]
    fn pinned_digest_matches_and_reports_pinned_mode() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        small_tree(tmp.path())?;
        let verified = verify_weights_path(tmp.path(), Some(GOLDEN_SMALL_TREE))?;
        assert_eq!(
            verified.verification_mode(),
            WeightVerificationMode::PinnedLocalDir
        );
        Ok(())
    }

    #[test]
    fn pinned_digest_mismatch_fails_closed() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        small_tree(tmp.path())?;
        let wrong = "0".repeat(64);
        assert_eq!(
            verify_weights_path(tmp.path(), Some(&wrong)).err(),
            Some(CryptoError::WeightsDigestMismatch)
        );
        Ok(())
    }

    #[test]
    fn malformed_pin_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        small_tree(tmp.path())?;
        for bad in ["ABCDEF", &"A".repeat(64), &"g".repeat(64), &"0".repeat(63)] {
            assert_eq!(
                verify_weights_path(tmp.path(), Some(bad)).err(),
                Some(CryptoError::InvalidExpectedDigest)
            );
        }
        Ok(())
    }

    #[test]
    fn empty_directory_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        assert!(matches!(
            verify_weights_path(tmp.path(), None),
            Err(CryptoError::WeightsEmptyDirectory(_))
        ));
        fs::write(tmp.path().join("file.bin"), b"x")?;
        fs::create_dir(tmp.path().join("nested-empty"))?;
        assert!(matches!(
            verify_weights_path(tmp.path(), None),
            Err(CryptoError::WeightsEmptyDirectory(_))
        ));
        Ok(())
    }

    #[test]
    fn root_must_be_a_directory() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("single.bin");
        fs::write(&file, b"x")?;
        assert_eq!(
            verify_weights_path(&file, None).err(),
            Some(CryptoError::WeightsRootNotDirectory)
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlink_inside_tree_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        small_tree(tmp.path())?;
        std::os::unix::fs::symlink(tmp.path().join("two.txt"), tmp.path().join("link.txt"))?;
        assert!(matches!(
            verify_weights_path(tmp.path(), None),
            Err(CryptoError::WeightsSymlink(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlink_swapped_in_after_identity_capture_is_rejected(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let target = tmp.path().join("target.bin");
        let victim = tmp.path().join("weights.bin");
        fs::write(&target, b"attacker bytes")?;
        fs::write(&victim, b"measured bytes")?;
        let pinned = pinned_identity(&victim)?;
        fs::remove_file(&victim)?;
        std::os::unix::fs::symlink(&target, &victim)?;
        let opened = File::open(&victim)?;
        assert!(matches!(
            verify_opened_identity(&victim, pinned, &opened.metadata()?),
            Err(CryptoError::WeightsIdentityChanged(_))
        ));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn matching_identity_is_accepted() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("weights.bin");
        fs::write(&file, b"measured bytes")?;
        let pinned = pinned_identity(&file)?;
        let opened = File::open(&file)?;
        verify_opened_identity(&file, pinned, &opened.metadata()?)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_root_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let tmp = tempfile::tempdir()?;
        let real = tmp.path().join("real");
        fs::create_dir(&real)?;
        fs::write(real.join("w.bin"), b"x")?;
        let link = tmp.path().join("link");
        std::os::unix::fs::symlink(&real, &link)?;
        assert!(matches!(
            verify_weights_path(&link, None),
            Err(CryptoError::WeightsSymlink(_))
        ));
        Ok(())
    }
}
