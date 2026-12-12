// SPDX-License-Identifier: Apache-2.0

//! Sealed weight archives (`BLSTW01`) and RAM-only unsealing (Unix only).
//!
//! A sealed archive holds every weight file as AES-256-GCM chunks. A random
//! 32-byte salt and a data-encryption key (DEK) derive one key per archive.
//! One global counter gives each chunk and the final manifest record a unique nonce.
//!
//! Unsealing writes plaintext only into an empty `0o700` directory on `ramfs`.
//! It hashes the extracted files again, and it publishes them only when the
//! digest matches the authenticated final record and the caller's pin.
//!
//! Layout, integers big-endian:
//!
//! ```text
//! "BLSTW01\0" | salt[32] | file_count u32
//! per file:  path_len u32 | path | plain_len u64
//!            chunk*:  ct_len u32 | ciphertext+tag      (last chunk ends the file)
//! final:     ct_len u32 (= 48) | ciphertext+tag of root_manifest_sha256[32]
//! EOF immediately after the final record.
//! ```

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::ops::Bound;
use std::os::fd::OwnedFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use aws_lc_rs::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use aws_lc_rs::digest::{Context as DigestContext, SHA256};
use aws_lc_rs::rand;
use ballast_core::schema::WeightVerificationMode;
#[cfg(target_os = "linux")]
use rustix::fs::fstatfs;
use rustix::fs::{
    fstat, mkdirat, open, openat, renameat, statat, unlinkat, AtFlags, Dir, FileType, Mode, OFlags,
};
use rustix::io::Errno;
use rustix::process::geteuid;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::keys::{hkdf_expand, hkdf_extract};
use crate::weights::{
    collect_files, open_regular_file, parse_expected_digest, stream_sha256, ManifestFolder,
    VerifiedWeights,
};
use crate::{CryptoError, Result};

/// Archive magic and format version.
pub const ARCHIVE_MAGIC: &[u8; 8] = b"BLSTW01\0";
/// Largest number of files one archive may hold.
pub const MAX_FILE_COUNT: u32 = 65_536;
/// Longest accepted relative path, in bytes.
pub const MAX_PATH_BYTES: usize = 512;
/// Deepest accepted relative path, in segments.
pub const MAX_PATH_DEPTH: usize = 16;
/// Plaintext bytes per AEAD chunk.
pub const CHUNK_BYTES: usize = 64 * 1024;
/// Largest total plaintext an archive may declare.
pub const MAX_TOTAL_PLAIN_BYTES: u64 = 1 << 40;

const CHUNK_BYTES_U64: u64 = 64 * 1024;
const SALT_LEN: usize = 32;
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
const TAG_LEN: usize = 16;
const DIGEST_LEN: usize = 32;
const FINAL_CT_LEN: usize = DIGEST_LEN + TAG_LEN;
const DEK_LEN: usize = 32;
const KEY_LABEL: &[u8] = b"ballast:sealed-weight:v1";
const CHUNK_AAD_PREFIX: &[u8] = b"ballast:sealed-weight-chunk:v1\0";
const FINAL_AAD_PREFIX: &[u8] = b"ballast:sealed-weight-final:v1\0";
const STAGING_DIR: &str = ".ballast-staging";
const PUBLISHED_DIR: &str = "weights";
#[cfg(target_os = "linux")]
const RAMFS_MAGIC: i128 = 0x8584_58f6;

/// 32-byte data-encryption key for sealed weights. Zeroized on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct WeightDek([u8; DEK_LEN]);

impl WeightDek {
    /// Copies a 32-byte DEK from a slice.
    ///
    /// # Errors
    /// Returns [`CryptoError::WeightKeyFile`] when the slice is not exactly 32 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        <[u8; DEK_LEN]>::try_from(bytes)
            .map(Self)
            .map_err(|_| CryptoError::WeightKeyFile("DEK must be exactly 32 bytes"))
    }
}

impl fmt::Debug for WeightDek {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("WeightDek([REDACTED])")
    }
}

/// Supplies the DEK that seals and unseals weight archives.
pub trait WeightKeyProvider {
    /// Returns the DEK for one seal or unseal call.
    ///
    /// # Errors
    /// Returns [`CryptoError`] when the key source is missing or invalid.
    fn load_dek(&self) -> Result<WeightDek>;
}

/// Reads the DEK from an air-gapped staging file.
///
/// The file must be a regular file, owned by the effective user, with exact
/// mode `0o600`, and it must hold exactly 32 bytes. This provider is for
/// air-gapped staging and integrity only. Network key services are out of scope.
#[derive(Debug, Clone)]
pub struct FileWeightKeyProvider {
    path: PathBuf,
}

impl FileWeightKeyProvider {
    /// Names the DEK file to read on each call.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl WeightKeyProvider for FileWeightKeyProvider {
    fn load_dek(&self) -> Result<WeightDek> {
        let fd = open(
            &self.path,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(dek_open_error)?;
        let stat = fstat(&fd)?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
            return Err(CryptoError::WeightKeyFile("not a regular file"));
        }
        if stat.st_uid != geteuid().as_raw() {
            return Err(CryptoError::WeightKeyFile(
                "not owned by the effective user",
            ));
        }
        if (stat.st_mode & 0o7777) != 0o600 {
            return Err(CryptoError::WeightKeyFile("mode must be 0600"));
        }
        let mut file = File::from(fd);
        let mut bytes = Zeroizing::new([0u8; DEK_LEN + 1]);
        let mut filled = 0usize;
        while filled < bytes.len() {
            let window = bytes
                .get_mut(filled..)
                .ok_or(CryptoError::WeightKeyFile("read window"))?;
            match file.read(window) {
                Ok(0) => break,
                Ok(count) => filled = filled.saturating_add(count),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err.into()),
            }
        }
        let key = bytes
            .get(..filled)
            .ok_or(CryptoError::WeightKeyFile("read length"))?;
        WeightDek::from_slice(key)
    }
}

fn dek_open_error(err: Errno) -> CryptoError {
    match err {
        Errno::LOOP => CryptoError::WeightKeyFile("symlink refused"),
        other => CryptoError::from(other),
    }
}

/// Per-archive AEAD key. The raw bytes stay zeroized on drop.
struct ArchiveKey {
    aead: LessSafeKey,
    _raw: Zeroizing<[u8; KEY_LEN]>,
}

impl ArchiveKey {
    fn derive(dek: &WeightDek, salt: &[u8; SALT_LEN]) -> Result<Self> {
        let prk = hkdf_extract(salt, &dek.0);
        let mut raw = Zeroizing::new([0u8; KEY_LEN]);
        hkdf_expand(prk.as_slice(), &[KEY_LABEL], raw.as_mut_slice())?;
        let unbound = UnboundKey::new(&AES_256_GCM, raw.as_slice())
            .map_err(|_| CryptoError::SealedArchive("archive key rejected"))?;
        Ok(Self {
            aead: LessSafeKey::new(unbound),
            _raw: raw,
        })
    }

    fn seal_in_place(&self, seq: u64, aad: &[u8], buf: &mut Vec<u8>) -> Result<()> {
        self.aead
            .seal_in_place_append_tag(nonce_for(seq), Aad::from(aad), buf)
            .map_err(|_| CryptoError::SealedAuthentication)
    }

    /// Opens in place and returns the plaintext length at the front of `buf`.
    fn open_in_place(&self, seq: u64, aad: &[u8], buf: &mut [u8]) -> Result<usize> {
        let plain = self
            .aead
            .open_in_place(nonce_for(seq), Aad::from(aad), buf)
            .map_err(|_| CryptoError::SealedAuthentication)?;
        Ok(plain.len())
    }
}

fn nonce_for(seq: u64) -> Nonce {
    let mut bytes = [0u8; NONCE_LEN];
    for (dst, src) in bytes.iter_mut().skip(NONCE_LEN - 8).zip(seq.to_be_bytes()) {
        *dst = src;
    }
    Nonce::assume_unique_for_key(bytes)
}

/// Global chunk counter. Every chunk and the final record take one value.
struct ChunkSeq(u64);

impl ChunkSeq {
    fn take(&mut self) -> Result<u64> {
        let current = self.0;
        self.0 = self
            .0
            .checked_add(1)
            .ok_or(CryptoError::SealedArchive("chunk sequence overflow"))?;
        Ok(current)
    }
}

fn chunk_aad(
    file_count: u32,
    file_index: u32,
    plain_len: u64,
    seq: u64,
    is_final: bool,
    path: &[u8],
) -> Result<Vec<u8>> {
    let path_len = to_u32(path.len())?;
    let capacity = CHUNK_AAD_PREFIX
        .len()
        .saturating_add(path.len())
        .saturating_add(29);
    let mut aad = Vec::with_capacity(capacity);
    aad.extend_from_slice(CHUNK_AAD_PREFIX);
    aad.extend_from_slice(&file_count.to_be_bytes());
    aad.extend_from_slice(&file_index.to_be_bytes());
    aad.extend_from_slice(&plain_len.to_be_bytes());
    aad.extend_from_slice(&seq.to_be_bytes());
    aad.push(u8::from(is_final));
    aad.extend_from_slice(&path_len.to_be_bytes());
    aad.extend_from_slice(path);
    Ok(aad)
}

fn final_aad(file_count: u32, seq: u64) -> Vec<u8> {
    let mut aad = Vec::with_capacity(FINAL_AAD_PREFIX.len().saturating_add(12));
    aad.extend_from_slice(FINAL_AAD_PREFIX);
    aad.extend_from_slice(&file_count.to_be_bytes());
    aad.extend_from_slice(&seq.to_be_bytes());
    aad
}

fn to_u32(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| CryptoError::SealedArchive("length exceeds u32"))
}

fn to_u64(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| CryptoError::SealedArchive("length exceeds u64"))
}

fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| CryptoError::SealedArchive("length exceeds usize"))
}

/// Checks one path against every rule and tracks the order and the prefix collisions.
#[derive(Default)]
struct PathLedger {
    seen: BTreeSet<String>,
    last: Option<String>,
}

impl PathLedger {
    /// Validates `path`, then records it. Returns the path as text.
    fn admit(&mut self, path: &[u8]) -> Result<String> {
        let text = validate_path(path)?;
        if let Some(last) = &self.last {
            if text.as_bytes() <= last.as_bytes() {
                return Err(CryptoError::SealedPath("paths are not strictly ascending"));
            }
        }
        check_collisions(&self.seen, text)?;
        self.seen.insert(text.to_owned());
        self.last = Some(text.to_owned());
        Ok(text.to_owned())
    }
}

/// Accepts only canonical relative POSIX paths.
fn validate_path(path: &[u8]) -> Result<&str> {
    if path.is_empty() || path.len() > MAX_PATH_BYTES {
        return Err(CryptoError::SealedPath("length must be 1 to 512 bytes"));
    }
    if path.iter().any(|byte| *byte == b'\\' || *byte == 0) {
        return Err(CryptoError::SealedPath("backslash or NUL byte"));
    }
    let text = std::str::from_utf8(path).map_err(|_| CryptoError::SealedPath("not UTF-8"))?;
    if text.starts_with('/') || text.ends_with('/') {
        return Err(CryptoError::SealedPath("leading or trailing slash"));
    }
    let segments: Vec<&str> = text.split('/').collect();
    if segments.len() > MAX_PATH_DEPTH {
        return Err(CryptoError::SealedPath("depth exceeds 16 segments"));
    }
    if segments
        .iter()
        .any(|segment| segment.is_empty() || *segment == "." || *segment == "..")
    {
        return Err(CryptoError::SealedPath("empty, dot, or dot-dot segment"));
    }
    Ok(text)
}

/// Rejects a path that sits under an existing file, or a file that sits under an existing path.
fn check_collisions(seen: &BTreeSet<String>, path: &str) -> Result<()> {
    for (index, byte) in path.bytes().enumerate() {
        if byte == b'/'
            && path
                .get(..index)
                .is_some_and(|parent| seen.contains(parent))
        {
            return Err(CryptoError::SealedPath("path lies under a file"));
        }
    }
    let prefix = format!("{path}/");
    let range = (Bound::Included(prefix.as_str()), Bound::Unbounded);
    if seen
        .range::<str, _>(range)
        .next()
        .is_some_and(|child| child.starts_with(prefix.as_str()))
    {
        return Err(CryptoError::SealedPath("file collides with a directory"));
    }
    Ok(())
}

/// Where one archive entry gets its plaintext.
pub(crate) enum EntrySource {
    /// Read from a file on disk, with the identity checks of `open_regular_file`.
    Disk(PathBuf),
    /// Read from memory. Used by tests and to build hostile archives.
    #[cfg(test)]
    Memory(Vec<u8>),
}

/// One archive entry. The writer does not validate `path`; the caller must.
pub(crate) struct ArchiveEntry {
    pub(crate) path: Vec<u8>,
    pub(crate) source: EntrySource,
}

/// Writes a complete archive. Returns the root manifest digest.
pub(crate) fn write_archive<W: Write>(
    out: &mut W,
    dek: &WeightDek,
    entries: &[ArchiveEntry],
) -> Result<[u8; DIGEST_LEN]> {
    let file_count = validate_file_count(entries.len())?;
    let mut writer = ArchiveWriter::new(out, dek, file_count)?;
    for (index, entry) in entries.iter().enumerate() {
        let file_index = to_u32(index)?;
        match &entry.source {
            EntrySource::Disk(path) => {
                let mut file = open_regular_file(path)?;
                let length = file.metadata()?.len();
                writer.write_file(file_index, &entry.path, length, &mut file)?;
            }
            #[cfg(test)]
            EntrySource::Memory(bytes) => {
                let length = to_u64(bytes.len())?;
                writer.write_file(file_index, &entry.path, length, &mut bytes.as_slice())?;
            }
        }
    }
    writer.finish()
}

fn validate_file_count(count: usize) -> Result<u32> {
    let count = to_u32(count)?;
    if count == 0 || count > MAX_FILE_COUNT {
        return Err(CryptoError::SealedArchive("file count must be 1 to 65536"));
    }
    Ok(count)
}

struct ArchiveWriter<'a, W: Write> {
    out: &'a mut W,
    key: ArchiveKey,
    seq: ChunkSeq,
    file_count: u32,
    total: u64,
    root: ManifestFolder,
}

impl<'a, W: Write> ArchiveWriter<'a, W> {
    fn new(out: &'a mut W, dek: &WeightDek, file_count: u32) -> Result<Self> {
        let mut salt = [0u8; SALT_LEN];
        rand::fill(&mut salt).map_err(|_| CryptoError::Random)?;
        out.write_all(ARCHIVE_MAGIC)?;
        out.write_all(&salt)?;
        out.write_all(&file_count.to_be_bytes())?;
        Ok(Self {
            out,
            key: ArchiveKey::derive(dek, &salt)?,
            seq: ChunkSeq(0),
            file_count,
            total: 0,
            root: ManifestFolder::new(),
        })
    }

    fn write_file<R: Read>(
        &mut self,
        file_index: u32,
        path: &[u8],
        length: u64,
        source: &mut R,
    ) -> Result<()> {
        self.total = self
            .total
            .checked_add(length)
            .filter(|sum| *sum <= MAX_TOTAL_PLAIN_BYTES)
            .ok_or(CryptoError::SealedArchive("total size exceeds the cap"))?;
        let path_len = to_u32(path.len())?;
        self.out.write_all(&path_len.to_be_bytes())?;
        self.out.write_all(path)?;
        self.out.write_all(&length.to_be_bytes())?;

        let mut digest = DigestContext::new(&SHA256);
        let mut remaining = length;
        loop {
            let chunk_len = remaining.min(CHUNK_BYTES_U64);
            let size = to_usize(chunk_len)?;
            let mut buf = Zeroizing::new(Vec::with_capacity(size.saturating_add(TAG_LEN)));
            buf.resize(size, 0);
            source
                .read_exact(buf.as_mut_slice())
                .map_err(|err| truncated_or(err, "source is shorter than its declared length"))?;
            digest.update(&buf);

            let is_final = chunk_len == remaining;
            let seq = self.seq.take()?;
            let aad = chunk_aad(self.file_count, file_index, length, seq, is_final, path)?;
            self.key.seal_in_place(seq, &aad, &mut buf)?;
            self.out.write_all(&to_u32(buf.len())?.to_be_bytes())?;
            self.out.write_all(&buf)?;

            remaining = remaining
                .checked_sub(chunk_len)
                .ok_or(CryptoError::SealedArchive("length underflow"))?;
            if remaining == 0 {
                break;
            }
        }

        let mut probe = [0u8; 1];
        if source.read(&mut probe)? != 0 {
            return Err(CryptoError::SealedArchive(
                "source is longer than its declared length",
            ));
        }
        self.root
            .add_file(path, length, &crate::fixed(digest.finish().as_ref()))
    }

    fn finish(self) -> Result<[u8; DIGEST_LEN]> {
        let mut this = self;
        let digest = this.root.finish();
        let seq = this.seq.take()?;
        let aad = final_aad(this.file_count, seq);
        let mut buf = Zeroizing::new(digest.to_vec());
        this.key.seal_in_place(seq, &aad, &mut buf)?;
        this.out.write_all(&to_u32(buf.len())?.to_be_bytes())?;
        this.out.write_all(&buf)?;
        Ok(digest)
    }
}

fn truncated_or(err: io::Error, message: &'static str) -> CryptoError {
    if err.kind() == io::ErrorKind::UnexpectedEof {
        CryptoError::SealedArchive(message)
    } else {
        CryptoError::from(err)
    }
}

/// Seals a local weight directory into one archive. Returns the manifest digest in hex.
///
/// The archive is written to a temporary file with `O_EXCL` and mode `0o600`,
/// synced, and then published by hard link. The publish step fails when the
/// archive already exists, so an existing archive is never replaced.
///
/// # Errors
/// Returns [`CryptoError`] when the source tree is rejected, the DEK is
/// invalid, the archive already exists, or any write fails.
pub fn seal_weights_dir(
    source_dir: &Path,
    archive_path: &Path,
    provider: &dyn WeightKeyProvider,
) -> Result<String> {
    let dek = provider.load_dek()?;
    let mut files = Vec::new();
    collect_files(source_dir, "", &mut files)?;
    files.sort_by(|a, b| a.relative.as_bytes().cmp(b.relative.as_bytes()));

    let mut ledger = PathLedger::default();
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        ledger.admit(file.relative.as_bytes())?;
        entries.push(ArchiveEntry {
            path: file.relative.into_bytes(),
            source: EntrySource::Disk(file.absolute),
        });
    }
    validate_file_count(entries.len())?;

    let parent = parent_of(archive_path);
    let (temp_path, temp_file) = create_temp_next_to(archive_path)?;
    let digest = match write_archive_to_file(temp_file, &dek, &entries) {
        Ok(digest) => digest,
        Err(err) => {
            let _ = fs::remove_file(&temp_path);
            return Err(err);
        }
    };
    publish_without_overwrite(&temp_path, archive_path)?;
    File::open(parent)?.sync_all()?;
    Ok(hex::encode(digest))
}

fn write_archive_to_file(
    file: File,
    dek: &WeightDek,
    entries: &[ArchiveEntry],
) -> Result<[u8; DIGEST_LEN]> {
    let mut out = BufWriter::new(file);
    let digest = write_archive(&mut out, dek, entries)?;
    out.flush()?;
    let file = out
        .into_inner()
        .map_err(|err| CryptoError::from(err.into_error()))?;
    file.sync_all()?;
    Ok(digest)
}

fn parent_of(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn create_temp_next_to(archive_path: &Path) -> Result<(PathBuf, File)> {
    let name = archive_path
        .file_name()
        .ok_or(CryptoError::SealedArchive("archive path has no file name"))?;
    let mut suffix = [0u8; 8];
    rand::fill(&mut suffix).map_err(|_| CryptoError::Random)?;
    let temp_name = format!(".{}.{}.tmp", name.to_string_lossy(), hex::encode(suffix));
    let temp_path = parent_of(archive_path).join(temp_name);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp_path)?;
    Ok((temp_path, file))
}

fn publish_without_overwrite(temp_path: &Path, archive_path: &Path) -> Result<()> {
    let linked = fs::hard_link(temp_path, archive_path);
    let _ = fs::remove_file(temp_path);
    match linked {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Err(
            CryptoError::SealedArchiveExists(archive_path.display().to_string()),
        ),
        Err(err) => Err(err.into()),
    }
}

/// Unseals an archive into an empty `0o700` directory on Linux `ramfs`.
///
/// On success the files live under [`RamWeightsGuard::weights_path`]. The
/// guard removes them on drop. On any error the staging directory is removed.
///
/// # Errors
/// Returns [`CryptoError`] when the RAM directory is not an empty `ramfs`
/// directory, the DEK is invalid, a chunk fails authentication, the archive
/// is malformed, or the digest does not match `expected_sha256`. Off Linux
/// this always returns [`CryptoError::UnsupportedPlatform`].
pub fn unseal_weights_to_ram(
    archive_path: &Path,
    ram_dir: &Path,
    key_provider: &dyn WeightKeyProvider,
    expected_sha256: &str,
) -> Result<RamWeightsGuard> {
    unseal_into(archive_path, ram_dir, key_provider, expected_sha256, true)
}

/// Test-only unseal that skips the `ramfs` check, so unit tests run on ordinary tempdirs.
#[cfg(test)]
pub(crate) fn unseal_weights_unchecked_for_test(
    archive_path: &Path,
    ram_dir: &Path,
    key_provider: &dyn WeightKeyProvider,
    expected_sha256: &str,
) -> Result<RamWeightsGuard> {
    unseal_into(archive_path, ram_dir, key_provider, expected_sha256, false)
}

fn unseal_into(
    archive_path: &Path,
    ram_dir: &Path,
    key_provider: &dyn WeightKeyProvider,
    expected_sha256: &str,
    ramfs_required: bool,
) -> Result<RamWeightsGuard> {
    unseal_reader(
        open_archive(archive_path)?,
        ram_dir,
        key_provider,
        expected_sha256,
        ramfs_required,
    )
}

/// Reads a bounded sealed adapter exactly once, then authenticates and extracts that buffer.
///
/// # Errors
/// Rejects nonregular archives, digest mismatches, non-ramfs destinations and invalid contents.
pub fn unseal_lora_to_ram(
    path: &Path,
    ram_dir: &Path,
    provider: &dyn WeightKeyProvider,
    archive_hash: &str,
    weights_hash: &str,
) -> Result<RamWeightsGuard> {
    const CAP: u64 = 1024 * 1024 * 1024;
    let file = open_archive(path)?;
    let size = file.metadata()?.len();
    if size > CAP {
        return Err(CryptoError::SealedArchive("adapter exceeds 1 GiB"));
    }
    let mut bytes = Zeroizing::new(Vec::new());
    bytes
        .try_reserve_exact(to_usize(size)?)
        .map_err(|_| CryptoError::SealedArchive("adapter allocation failed"))?;
    file.take(size.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() != to_usize(size)? || crate::sha256_hex(&bytes) != archive_hash {
        return Err(CryptoError::WeightsDigestMismatch);
    }
    let guard = unseal_reader(bytes.as_slice(), ram_dir, provider, weights_hash, true)?;
    crate::weights::verify_weights_path_ramfs(&guard.weights_path(), weights_hash)?;
    Ok(guard)
}

fn unseal_reader(
    archive: impl Read,
    ram_dir: &Path,
    key_provider: &dyn WeightKeyProvider,
    expected_sha256: &str,
    ramfs_required: bool,
) -> Result<RamWeightsGuard> {
    let expected = parse_expected_digest(expected_sha256)?;
    let ram_fd = open_ram_dir(ram_dir, ramfs_required)?;
    let dek = key_provider.load_dek()?;
    mkdirat(&ram_fd, STAGING_DIR, Mode::RWXU)?;
    match extract_and_publish(archive, &dek, &ram_fd, expected) {
        Ok(verified) => Ok(RamWeightsGuard {
            dir: ram_fd,
            ram_dir: ram_dir.to_path_buf(),
            verified,
            removed: false,
        }),
        Err(err) => {
            let _ = remove_tree_at(&ram_fd, STAGING_DIR);
            Err(err)
        }
    }
}

fn extract_and_publish(
    archive: impl Read,
    dek: &WeightDek,
    ram_fd: &OwnedFd,
    expected: [u8; DIGEST_LEN],
) -> Result<VerifiedWeights> {
    let staging = openat(
        ram_fd,
        STAGING_DIR,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let mut input = BufReader::new(archive);
    let extracted = extract_archive(&mut input, dek, &staging)?;
    let computed = hash_extracted(&staging, &extracted.listing)?;
    if extracted.final_digest != expected {
        return Err(CryptoError::WeightsDigestMismatch);
    }
    if computed != extracted.final_digest {
        return Err(CryptoError::SealedManifestMismatch);
    }
    drop(staging);
    renameat(ram_fd, STAGING_DIR, ram_fd, PUBLISHED_DIR)?;
    Ok(VerifiedWeights::new(
        hex::encode(computed),
        WeightVerificationMode::RamOnlyUnsealed,
    ))
}

fn open_archive(path: &Path) -> Result<File> {
    let fd = open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| match err {
        Errno::LOOP => CryptoError::SealedArchive("archive symlink refused"),
        other => CryptoError::from(other),
    })?;
    if FileType::from_raw_mode(fstat(&fd)?.st_mode) != FileType::RegularFile {
        return Err(CryptoError::SealedArchive("archive is not a regular file"));
    }
    Ok(File::from(fd))
}

fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
}

fn open_ram_dir(ram_dir: &Path, ramfs_required: bool) -> Result<OwnedFd> {
    let fd = open(
        ram_dir,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| match err {
        Errno::LOOP => CryptoError::RamDir("symlink refused"),
        // macOS reports a refused symlink as ENOTDIR when O_DIRECTORY is set.
        Errno::NOTDIR if is_symlink(ram_dir) => CryptoError::RamDir("symlink refused"),
        Errno::NOTDIR => CryptoError::RamDir("not a directory"),
        other => CryptoError::from(other),
    })?;
    let stat = fstat(&fd)?;
    if stat.st_uid != geteuid().as_raw() {
        return Err(CryptoError::RamDir("not owned by the effective user"));
    }
    if (stat.st_mode & 0o7777) != 0o700 {
        return Err(CryptoError::RamDir("mode must be 0700"));
    }
    if dir_has_entries(&fd)? {
        return Err(CryptoError::RamDir("directory is not empty"));
    }
    if ramfs_required {
        require_ramfs(&fd)?;
    }
    Ok(fd)
}

#[cfg(target_os = "linux")]
fn require_ramfs(fd: &OwnedFd) -> Result<()> {
    let stat = fstatfs(fd)?;
    if i128::from(stat.f_type) == RAMFS_MAGIC {
        Ok(())
    } else {
        Err(CryptoError::RamDirNotRamfs)
    }
}

#[cfg(not(target_os = "linux"))]
fn require_ramfs(fd: &OwnedFd) -> Result<()> {
    let _ = fd;
    Err(CryptoError::UnsupportedPlatform)
}

fn is_dot_entry(name: &std::ffi::CStr) -> bool {
    let bytes = name.to_bytes();
    bytes == b"." || bytes == b".."
}

fn dir_has_entries(dir: &OwnedFd) -> Result<bool> {
    for entry in Dir::read_from(dir)? {
        if !is_dot_entry(entry?.file_name()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn list_names(dir: &OwnedFd) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in Dir::read_from(dir)? {
        let entry = entry?;
        if is_dot_entry(entry.file_name()) {
            continue;
        }
        let text = entry
            .file_name()
            .to_str()
            .map_err(|_| CryptoError::SealedPath("non-UTF-8 name on disk"))?;
        names.push(text.to_owned());
    }
    Ok(names)
}

/// Removes a directory tree relative to `parent` without following symlinks.
fn remove_tree_at(parent: &OwnedFd, name: &str) -> Result<()> {
    let dir = openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    for child in list_names(&dir)? {
        let stat = statat(&dir, child.as_str(), AtFlags::SYMLINK_NOFOLLOW)?;
        if FileType::from_raw_mode(stat.st_mode) == FileType::Directory {
            remove_tree_at(&dir, &child)?;
        } else {
            unlinkat(&dir, child.as_str(), AtFlags::empty())?;
        }
    }
    unlinkat(parent, name, AtFlags::REMOVEDIR)?;
    Ok(())
}

/// Opens a leaf under `root`. Writes create missing parents and the leaf with `O_EXCL`.
fn open_leaf(root: &OwnedFd, relative: &str, create: bool) -> Result<OwnedFd> {
    let segments: Vec<&str> = relative.split('/').collect();
    let (leaf, parents) = segments
        .split_last()
        .ok_or(CryptoError::SealedPath("empty path"))?;
    let mut dir = root.try_clone()?;
    for parent in parents {
        if create {
            match mkdirat(&dir, *parent, Mode::RWXU) {
                Ok(()) | Err(Errno::EXIST) => {}
                Err(err) => return Err(err.into()),
            }
        }
        dir = openat(
            &dir,
            *parent,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?;
    }
    if create {
        Ok(openat(
            &dir,
            *leaf,
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        )?)
    } else {
        Ok(openat(
            &dir,
            *leaf,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?)
    }
}

struct Extracted {
    final_digest: [u8; DIGEST_LEN],
    listing: Vec<(String, u64)>,
}

struct Extractor {
    key: ArchiveKey,
    seq: ChunkSeq,
    file_count: u32,
}

fn read_array<const N: usize, R: Read>(input: &mut R) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    input
        .read_exact(&mut buf)
        .map_err(|err| truncated_or(err, "truncated archive"))?;
    Ok(buf)
}

fn read_vec<R: Read>(input: &mut R, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    input
        .read_exact(&mut buf)
        .map_err(|err| truncated_or(err, "truncated archive"))?;
    Ok(buf)
}

/// Streams the archive into `staging`, checks every chunk, and reads the final record.
fn extract_archive<R: Read>(
    input: &mut R,
    dek: &WeightDek,
    staging: &OwnedFd,
) -> Result<Extracted> {
    if read_array::<8, _>(input)? != *ARCHIVE_MAGIC {
        return Err(CryptoError::SealedArchive("bad magic"));
    }
    let salt = read_array::<SALT_LEN, _>(input)?;
    let file_count = u32::from_be_bytes(read_array::<4, _>(input)?);
    if file_count == 0 || file_count > MAX_FILE_COUNT {
        return Err(CryptoError::SealedArchive("file count must be 1 to 65536"));
    }
    let mut extractor = Extractor {
        key: ArchiveKey::derive(dek, &salt)?,
        seq: ChunkSeq(0),
        file_count,
    };
    let mut ledger = PathLedger::default();
    let mut listing = Vec::new();
    let mut total: u64 = 0;
    for file_index in 0..file_count {
        let path_len = to_usize(u64::from(u32::from_be_bytes(read_array::<4, _>(input)?)))?;
        if path_len == 0 || path_len > MAX_PATH_BYTES {
            return Err(CryptoError::SealedPath("length must be 1 to 512 bytes"));
        }
        let path_bytes = read_vec(input, path_len)?;
        let relative = ledger.admit(&path_bytes)?;
        let length = u64::from_be_bytes(read_array::<8, _>(input)?);
        total = total
            .checked_add(length)
            .filter(|sum| *sum <= MAX_TOTAL_PLAIN_BYTES)
            .ok_or(CryptoError::SealedArchive("total size exceeds the cap"))?;

        let mut file = File::from(open_leaf(staging, &relative, true)?);
        extractor.extract_file(input, &mut file, file_index, &path_bytes, length)?;
        listing.push((relative, length));
    }

    if read_array::<4, _>(input)? != to_u32(FINAL_CT_LEN)?.to_be_bytes() {
        return Err(CryptoError::SealedArchive(
            "final record has the wrong length",
        ));
    }
    let mut ct = Zeroizing::new(read_vec(input, FINAL_CT_LEN)?);
    let seq = extractor.seq.take()?;
    let aad = final_aad(file_count, seq);
    let plain_len = extractor.key.open_in_place(seq, &aad, ct.as_mut_slice())?;
    if plain_len != DIGEST_LEN {
        return Err(CryptoError::SealedArchive(
            "final record has the wrong size",
        ));
    }
    let final_digest = ct
        .get(..DIGEST_LEN)
        .and_then(|digest| <[u8; DIGEST_LEN]>::try_from(digest).ok())
        .ok_or(CryptoError::SealedArchive(
            "final record has the wrong size",
        ))?;

    let mut probe = [0u8; 1];
    if input.read(&mut probe)? != 0 {
        return Err(CryptoError::SealedArchive(
            "trailing bytes after final record",
        ));
    }
    Ok(Extracted {
        final_digest,
        listing,
    })
}

impl Extractor {
    fn extract_file<R: Read>(
        &mut self,
        input: &mut R,
        file: &mut File,
        file_index: u32,
        path: &[u8],
        length: u64,
    ) -> Result<()> {
        let mut remaining = length;
        loop {
            let ct_len = to_usize(u64::from(u32::from_be_bytes(read_array::<4, _>(input)?)))?;
            let plain_chunk = ct_len
                .checked_sub(TAG_LEN)
                .filter(|len| *len <= CHUNK_BYTES)
                .ok_or(CryptoError::SealedArchive("chunk length out of range"))?;
            let plain_chunk_u64 = to_u64(plain_chunk)?;
            if plain_chunk_u64 > remaining {
                return Err(CryptoError::SealedArchive("chunk exceeds declared length"));
            }
            let is_final = plain_chunk_u64 == remaining;
            if !is_final && plain_chunk != CHUNK_BYTES {
                return Err(CryptoError::SealedArchive(
                    "short chunk before the end of a file",
                ));
            }

            let mut buf = Zeroizing::new(read_vec(input, ct_len)?);
            let seq = self.seq.take()?;
            let aad = chunk_aad(self.file_count, file_index, length, seq, is_final, path)?;
            let opened = self.key.open_in_place(seq, &aad, buf.as_mut_slice())?;
            if opened != plain_chunk {
                return Err(CryptoError::SealedArchive("chunk plaintext size mismatch"));
            }
            buf.truncate(opened);
            file.write_all(&buf)?;

            remaining = remaining
                .checked_sub(plain_chunk_u64)
                .ok_or(CryptoError::SealedArchive("chunk exceeds declared length"))?;
            if remaining == 0 {
                return Ok(());
            }
        }
    }
}

/// Re-reads every extracted file and returns the canonical root digest over the bytes on disk.
fn hash_extracted(staging: &OwnedFd, listing: &[(String, u64)]) -> Result<[u8; DIGEST_LEN]> {
    let mut root = ManifestFolder::new();
    for (relative, expected_len) in listing {
        let file = File::from(open_leaf(staging, relative, false)?);
        let (digest, length) = stream_sha256(file)?;
        if length != *expected_len {
            return Err(CryptoError::SealedArchive("extracted length differs"));
        }
        root.add_file(relative.as_bytes(), length, &digest)?;
    }
    Ok(root.finish())
}

/// Holds unsealed weights in RAM. Dropping the guard removes them.
#[derive(Debug)]
pub struct RamWeightsGuard {
    dir: OwnedFd,
    ram_dir: PathBuf,
    verified: VerifiedWeights,
    removed: bool,
}

impl RamWeightsGuard {
    /// Returns the directory that holds the unsealed weight files.
    #[must_use]
    pub fn weights_path(&self) -> PathBuf {
        self.ram_dir.join(PUBLISHED_DIR)
    }

    /// Returns the verified directory descriptor of the parent RAM workspace.
    #[must_use]
    pub fn ram_dir_fd(&self) -> std::os::unix::io::BorrowedFd<'_> {
        use std::os::unix::io::AsFd;
        self.dir.as_fd()
    }

    /// Returns the verified digest and mode, `RamOnlyUnsealed`.
    #[must_use]
    pub const fn verified(&self) -> &VerifiedWeights {
        &self.verified
    }

    /// Removes the unsealed files now and reports any error. `Drop` retries if removal failed.
    ///
    /// # Errors
    /// Returns [`CryptoError`] when a file or directory cannot be removed.
    pub fn cleanup(mut self) -> Result<()> {
        remove_tree_at(&self.dir, PUBLISHED_DIR)?;
        self.removed = true;
        Ok(())
    }
}

impl Drop for RamWeightsGuard {
    fn drop(&mut self) {
        if !self.removed {
            let _ = remove_tree_at(&self.dir, PUBLISHED_DIR);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::os::unix::fs::{symlink, PermissionsExt};

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    const DEK_BYTES: [u8; 32] = [7u8; 32];

    /// Test key source that returns a fixed DEK.
    struct FixedKey([u8; 32]);

    impl WeightKeyProvider for FixedKey {
        fn load_dek(&self) -> Result<WeightDek> {
            WeightDek::from_slice(&self.0)
        }
    }

    fn write_tree(root: &Path, files: &[(&str, Vec<u8>)]) -> std::io::Result<()> {
        for (relative, bytes) in files {
            let path = root.join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, bytes)?;
        }
        Ok(())
    }

    fn sample_tree(root: &Path) -> std::io::Result<()> {
        let big: Vec<u8> = (0..200_000usize)
            .map(|i| u8::try_from(i % 251).unwrap_or(0))
            .collect();
        write_tree(
            root,
            &[
                ("empty.bin", Vec::new()),
                ("a/b/c.bin", b"c".to_vec()),
                ("a/exact.bin", vec![1u8; CHUNK_BYTES]),
                ("a/over.bin", vec![2u8; CHUNK_BYTES + 1]),
                ("z/big.bin", big),
            ],
        )
    }

    fn make_ram_dir(root: &Path) -> std::io::Result<PathBuf> {
        fresh_dir(&root.join("ram"))
    }

    fn fresh_dir(path: &Path) -> std::io::Result<PathBuf> {
        fs::create_dir_all(path)?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
        Ok(path.to_path_buf())
    }

    fn ram_is_empty(ram: &Path) -> std::io::Result<bool> {
        Ok(fs::read_dir(ram)?.next().is_none())
    }

    fn seal(src: &Path, archive: &Path) -> Result<String> {
        seal_weights_dir(src, archive, &FixedKey(DEK_BYTES))
    }

    fn unseal_test(
        archive: &Path,
        ram: &Path,
        key: [u8; 32],
        expected: &str,
    ) -> Result<RamWeightsGuard> {
        unseal_weights_unchecked_for_test(archive, ram, &FixedKey(key), expected)
    }

    /// Builds a valid archive for one 10-byte file named `w.bin`. Its layout is fixed:
    ///
    /// ```text
    /// magic 0..8 | salt 8..40 | count 40..44 | path_len 44..48 | path 48..53
    /// plain_len 53..61 | ct_len 61..65 | ciphertext 65..91
    /// final ct_len 91..95 | final ciphertext 95..143
    /// ```
    fn one_file_archive(root: &Path) -> std::result::Result<(PathBuf, String), Box<dyn Error>> {
        let src = root.join("src");
        write_tree(&src, &[("w.bin", b"0123456789".to_vec())])?;
        let archive = root.join("one.blstw");
        let digest = seal(&src, &archive)?;
        Ok((archive, digest))
    }

    fn entries_from(list: &[(&str, &[u8])]) -> Vec<ArchiveEntry> {
        list.iter()
            .map(|(path, bytes)| ArchiveEntry {
                path: path.as_bytes().to_vec(),
                source: EntrySource::Memory(bytes.to_vec()),
            })
            .collect()
    }

    fn write_raw_archive(
        path: &Path,
        entries: &[ArchiveEntry],
    ) -> std::result::Result<(), Box<dyn Error>> {
        let mut bytes = Vec::new();
        write_archive(&mut bytes, &WeightDek::from_slice(&DEK_BYTES)?, entries)?;
        fs::write(path, bytes)?;
        Ok(())
    }

    #[test]
    fn round_trip_matches_manifest_including_empty_and_boundary_files() -> TestResult {
        let root = tempfile::tempdir()?;
        let src = root.path().join("src");
        sample_tree(&src)?;
        let expected = verify_weights_path_digest(&src)?;

        let archive = root.path().join("model.blstw");
        assert_eq!(seal(&src, &archive)?, expected);

        let ram = make_ram_dir(root.path())?;
        let guard = unseal_test(&archive, &ram, DEK_BYTES, &expected)?;
        assert_eq!(guard.verified().manifest_sha256(), expected);
        assert_eq!(
            guard.verified().verification_mode(),
            WeightVerificationMode::RamOnlyUnsealed
        );
        assert_eq!(verify_weights_path_digest(&guard.weights_path())?, expected);
        assert_eq!(fs::read(guard.weights_path().join("empty.bin"))?.len(), 0);
        assert_eq!(
            fs::read(guard.weights_path().join("z").join("big.bin"))?,
            fs::read(src.join("z").join("big.bin"))?
        );
        Ok(())
    }

    fn verify_weights_path_digest(path: &Path) -> std::result::Result<String, Box<dyn Error>> {
        Ok(crate::weights::verify_weights_path(path, None)?
            .manifest_sha256()
            .to_owned())
    }

    #[test]
    fn single_empty_file_round_trips() -> TestResult {
        let root = tempfile::tempdir()?;
        let src = root.path().join("src");
        write_tree(&src, &[("only.bin", Vec::new())])?;
        let archive = root.path().join("empty.blstw");
        let expected = seal(&src, &archive)?;
        let ram = make_ram_dir(root.path())?;
        let guard = unseal_test(&archive, &ram, DEK_BYTES, &expected)?;
        assert_eq!(
            fs::metadata(guard.weights_path().join("only.bin"))?.len(),
            0
        );
        Ok(())
    }

    #[test]
    fn distinct_archives_with_same_dek_differ_in_salt_and_ciphertext() -> TestResult {
        let root = tempfile::tempdir()?;
        let src = root.path().join("src");
        write_tree(&src, &[("w.bin", b"same bytes".to_vec())])?;
        let first = root.path().join("first.blstw");
        let second = root.path().join("second.blstw");
        seal(&src, &first)?;
        seal(&src, &second)?;
        let a = fs::read(&first)?;
        let b = fs::read(&second)?;
        assert_ne!(a.get(8..40), b.get(8..40));
        assert_ne!(a.get(65..), b.get(65..));
        Ok(())
    }

    #[test]
    fn seal_refuses_to_overwrite_and_leaves_no_temp_file() -> TestResult {
        let root = tempfile::tempdir()?;
        let src = root.path().join("src");
        write_tree(&src, &[("w.bin", b"x".to_vec())])?;
        let archive = root.path().join("model.blstw");
        seal(&src, &archive)?;
        let before = fs::read(&archive)?;
        assert!(matches!(
            seal(&src, &archive),
            Err(CryptoError::SealedArchiveExists(_))
        ));
        assert_eq!(fs::read(&archive)?, before);
        let names: Vec<String> = fs::read_dir(root.path())?
            .map(|entry| entry.map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect::<std::io::Result<_>>()?;
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(sorted, vec!["model.blstw".to_owned(), "src".to_owned()]);
        Ok(())
    }

    #[test]
    fn seal_rejects_symlink_and_empty_source() -> TestResult {
        let root = tempfile::tempdir()?;
        let src = root.path().join("src");
        write_tree(&src, &[("w.bin", b"x".to_vec())])?;
        symlink(src.join("w.bin"), src.join("link.bin"))?;
        assert!(matches!(
            seal(&src, &root.path().join("a.blstw")),
            Err(CryptoError::WeightsSymlink(_))
        ));
        let empty = root.path().join("empty");
        fs::create_dir(&empty)?;
        assert!(matches!(
            seal(&empty, &root.path().join("b.blstw")),
            Err(CryptoError::WeightsEmptyDirectory(_))
        ));
        Ok(())
    }

    #[test]
    fn wrong_dek_fails_authentication_and_cleans_up() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let ram = make_ram_dir(root.path())?;
        assert!(matches!(
            unseal_test(&archive, &ram, [8u8; 32], &digest),
            Err(CryptoError::SealedAuthentication)
        ));
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }

    #[test]
    fn digest_pin_mismatch_fails_and_cleans_up() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, _) = one_file_archive(root.path())?;
        let ram = make_ram_dir(root.path())?;
        assert!(matches!(
            unseal_test(&archive, &ram, DEK_BYTES, &"0".repeat(64)),
            Err(CryptoError::WeightsDigestMismatch)
        ));
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }

    #[test]
    fn any_single_byte_flip_fails_closed_and_cleans_up() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let original = fs::read(&archive)?;
        assert_eq!(original.len(), 143);
        let offsets = [0usize, 8, 43, 49, 60, 64, 70, 90, 92, 100, 142];
        for offset in offsets {
            let mut tampered = original.clone();
            let byte = tampered.get_mut(offset).ok_or("offset outside archive")?;
            *byte ^= 0x01;
            let bad = root.path().join(format!("bad-{offset}.blstw"));
            fs::write(&bad, &tampered)?;
            let ram = fresh_dir(&root.path().join(format!("ram-{offset}")))?;
            assert!(
                unseal_test(&bad, &ram, DEK_BYTES, &digest).is_err(),
                "flip at offset {offset} was accepted"
            );
            assert!(ram_is_empty(&ram)?, "offset {offset} left files behind");
        }
        Ok(())
    }

    #[test]
    fn truncated_and_trailing_archives_fail_closed() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let original = fs::read(&archive)?;
        for cut in [0usize, 10, 50, 100, 142] {
            let short = root.path().join(format!("short-{cut}.blstw"));
            fs::write(&short, original.get(..cut).ok_or("cut")?)?;
            let ram = fresh_dir(&root.path().join(format!("ram-short-{cut}")))?;
            assert!(unseal_test(&short, &ram, DEK_BYTES, &digest).is_err());
            assert!(ram_is_empty(&ram)?);
        }
        let mut extra = original.clone();
        extra.push(0);
        let long = root.path().join("long.blstw");
        fs::write(&long, &extra)?;
        let ram = fresh_dir(&root.path().join("tail-ram"))?;
        assert!(matches!(
            unseal_test(&long, &ram, DEK_BYTES, &digest),
            Err(CryptoError::SealedArchive(
                "trailing bytes after final record"
            ))
        ));
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }

    #[test]
    fn header_file_count_bounds_are_enforced() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let original = fs::read(&archive)?;
        for count in [0u32, MAX_FILE_COUNT + 1] {
            let mut tampered = original.clone();
            tampered
                .get_mut(40..44)
                .ok_or("count bytes")?
                .copy_from_slice(&count.to_be_bytes());
            let bad = root.path().join(format!("count-{count}.blstw"));
            fs::write(&bad, &tampered)?;
            let ram = fresh_dir(&root.path().join(format!("ram-count-{count}")))?;
            assert!(matches!(
                unseal_test(&bad, &ram, DEK_BYTES, &digest),
                Err(CryptoError::SealedArchive("file count must be 1 to 65536"))
            ));
        }
        Ok(())
    }

    #[test]
    fn hostile_paths_are_rejected_before_any_write() -> TestResult {
        let root = tempfile::tempdir()?;
        let deep_ok = format!("{}f", "d/".repeat(15));
        let too_deep = format!("{}f", "d/".repeat(16));
        let too_long = "p".repeat(MAX_PATH_BYTES + 1);
        let cases: Vec<&str> = vec![
            "../escape",
            "a/../b",
            "./x",
            "a//b",
            "/abs",
            "trail/",
            "a/./b",
            "back\\slash",
            "nul\u{0}byte",
            "",
            too_long.as_str(),
            too_deep.as_str(),
        ];
        for (index, path) in cases.iter().enumerate() {
            let archive = root.path().join(format!("hostile-{index}.blstw"));
            write_raw_archive(&archive, &entries_from(&[(*path, b"x".as_slice())]))?;
            let ram = fresh_dir(&root.path().join(format!("ram-hostile-{index}")))?;
            let digest = "0".repeat(64);
            assert!(
                matches!(
                    unseal_test(&archive, &ram, DEK_BYTES, &digest),
                    Err(CryptoError::SealedPath(_))
                ),
                "path {path:?} was not rejected"
            );
            assert!(ram_is_empty(&ram)?);
        }
        assert!(!root.path().join("escape").exists());

        let ok_archive = root.path().join("deep.blstw");
        write_raw_archive(
            &ok_archive,
            &entries_from(&[(deep_ok.as_str(), b"x".as_slice())]),
        )?;
        let ram = fresh_dir(&root.path().join("ram-deep"))?;
        let mut digest_source = ManifestFolder::new();
        digest_source.add_file(deep_ok.as_bytes(), 1, &crate::sha256(b"x"))?;
        let expected = hex::encode(digest_source.finish());
        let guard = unseal_test(&ok_archive, &ram, DEK_BYTES, &expected)?;
        assert!(guard.weights_path().join(&deep_ok).is_file());
        Ok(())
    }

    #[test]
    fn ordering_and_collisions_are_rejected() -> TestResult {
        let root = tempfile::tempdir()?;
        let cases: Vec<Vec<(&str, &[u8])>> = vec![
            vec![("b.bin", b"1".as_slice()), ("a.bin", b"2".as_slice())],
            vec![("a", b"1".as_slice()), ("a", b"2".as_slice())],
            vec![("a", b"1".as_slice()), ("a/b", b"2".as_slice())],
            vec![("a/b", b"1".as_slice()), ("a", b"2".as_slice())],
        ];
        for (index, list) in cases.iter().enumerate() {
            let archive = root.path().join(format!("order-{index}.blstw"));
            write_raw_archive(&archive, &entries_from(list))?;
            let ram = fresh_dir(&root.path().join(format!("ram-order-{index}")))?;
            assert!(
                matches!(
                    unseal_test(&archive, &ram, DEK_BYTES, &"0".repeat(64)),
                    Err(CryptoError::SealedPath(_))
                ),
                "case {index} was not rejected"
            );
            assert!(ram_is_empty(&ram)?);
        }
        Ok(())
    }

    #[test]
    fn seal_side_applies_the_same_path_rules() {
        let mut ledger = PathLedger::default();
        assert!(ledger.admit(b"a").is_ok());
        assert!(matches!(
            ledger.admit(b"a/b"),
            Err(CryptoError::SealedPath(_))
        ));
        let mut ledger = PathLedger::default();
        assert!(ledger.admit(b"a/b").is_ok());
        assert!(matches!(
            ledger.admit(b"a"),
            Err(CryptoError::SealedPath(_))
        ));
    }

    #[test]
    fn non_empty_ram_dir_is_refused_and_no_staging_remains() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let ram = make_ram_dir(root.path())?;
        fs::write(ram.join("leftover"), b"x")?;
        assert!(matches!(
            unseal_test(&archive, &ram, DEK_BYTES, &digest),
            Err(CryptoError::RamDir("directory is not empty"))
        ));
        assert!(!ram.join(STAGING_DIR).exists());
        Ok(())
    }

    #[test]
    fn ram_dir_mode_and_symlink_are_refused() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let loose = root.path().join("loose");
        fs::create_dir(&loose)?;
        fs::set_permissions(&loose, fs::Permissions::from_mode(0o755))?;
        assert!(matches!(
            unseal_test(&archive, &loose, DEK_BYTES, &digest),
            Err(CryptoError::RamDir("mode must be 0700"))
        ));
        let real = make_ram_dir(&root.path().join("real-parent"))?;
        let link = root.path().join("link");
        symlink(&real, &link)?;
        assert!(matches!(
            unseal_test(&archive, &link, DEK_BYTES, &digest),
            Err(CryptoError::RamDir("symlink refused"))
        ));
        Ok(())
    }

    #[test]
    fn archive_symlink_is_refused() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let link = root.path().join("link.blstw");
        symlink(&archive, &link)?;
        let ram = make_ram_dir(root.path())?;
        assert!(matches!(
            unseal_test(&link, &ram, DEK_BYTES, &digest),
            Err(CryptoError::SealedArchive("archive symlink refused"))
        ));
        Ok(())
    }

    #[test]
    fn guard_removes_files_on_drop_and_cleanup_reports_success() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let ram = make_ram_dir(root.path())?;
        let guard = unseal_test(&archive, &ram, DEK_BYTES, &digest)?;
        assert!(guard.weights_path().join("w.bin").is_file());
        drop(guard);
        assert!(ram_is_empty(&ram)?);

        let guard = unseal_test(&archive, &ram, DEK_BYTES, &digest)?;
        guard.cleanup()?;
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }

    #[test]
    fn dek_file_must_be_exact_mode_length_and_not_a_symlink() -> TestResult {
        let root = tempfile::tempdir()?;
        let good = root.path().join("dek.bin");
        fs::write(&good, DEK_BYTES)?;
        fs::set_permissions(&good, fs::Permissions::from_mode(0o600))?;
        assert_eq!(FileWeightKeyProvider::new(&good).load_dek()?.0, DEK_BYTES);

        let loose = root.path().join("loose.bin");
        fs::write(&loose, DEK_BYTES)?;
        fs::set_permissions(&loose, fs::Permissions::from_mode(0o644))?;
        assert!(matches!(
            FileWeightKeyProvider::new(&loose).load_dek(),
            Err(CryptoError::WeightKeyFile("mode must be 0600"))
        ));

        for len in [31usize, 33] {
            let short = root.path().join(format!("len-{len}.bin"));
            fs::write(&short, vec![1u8; len])?;
            fs::set_permissions(&short, fs::Permissions::from_mode(0o600))?;
            assert!(matches!(
                FileWeightKeyProvider::new(&short).load_dek(),
                Err(CryptoError::WeightKeyFile(_))
            ));
        }

        let link = root.path().join("dek-link.bin");
        symlink(&good, &link)?;
        assert!(matches!(
            FileWeightKeyProvider::new(&link).load_dek(),
            Err(CryptoError::WeightKeyFile("symlink refused"))
        ));
        Ok(())
    }

    #[test]
    fn weight_dek_debug_is_redacted() -> TestResult {
        let dek = WeightDek::from_slice(&DEK_BYTES)?;
        assert_eq!(format!("{dek:?}"), "WeightDek([REDACTED])");
        assert!(WeightDek::from_slice(&[0u8; 31]).is_err());
        Ok(())
    }

    #[test]
    fn depth_and_length_boundaries_are_accepted_at_the_limit() {
        let at_limit_len = format!("{}{}", "x".repeat(MAX_PATH_BYTES - 2), "/y");
        assert!(validate_path(at_limit_len.as_bytes()).is_ok());
        let depth_16 = format!("{}f", "d/".repeat(15));
        assert!(validate_path(depth_16.as_bytes()).is_ok());
    }

    #[test]
    fn sealed_adapter_checks_buffer_before_key_release() -> TestResult {
        struct NoRelease;
        impl WeightKeyProvider for NoRelease {
            fn load_dek(&self) -> Result<WeightDek> {
                Err(CryptoError::WeightKeyFile("unexpected release"))
            }
        }
        let tmp = tempfile::tempdir()?;
        let (archive, expected) = one_file_archive(tmp.path())?;
        let ram = make_ram_dir(tmp.path())?;
        let wrong = "a".repeat(64);
        assert!(matches!(
            unseal_lora_to_ram(&archive, &ram, &NoRelease, &wrong, &expected),
            Err(CryptoError::WeightsDigestMismatch)
        ));
        let hash = crate::sha256_hex(&std::fs::read(&archive)?);
        let result = unseal_lora_to_ram(&archive, &ram, &NoRelease, &hash, &expected);
        #[cfg(not(target_os = "linux"))]
        assert!(matches!(result, Err(CryptoError::UnsupportedPlatform)));
        #[cfg(target_os = "linux")]
        assert!(matches!(result, Err(CryptoError::RamDirNotRamfs)));
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }

    #[test]
    fn production_unseal_refuses_non_ramfs_targets() -> TestResult {
        let root = tempfile::tempdir()?;
        let (archive, digest) = one_file_archive(root.path())?;
        let ram = make_ram_dir(root.path())?;
        let result = unseal_weights_to_ram(&archive, &ram, &FixedKey(DEK_BYTES), &digest);
        #[cfg(not(target_os = "linux"))]
        assert!(matches!(result, Err(CryptoError::UnsupportedPlatform)));
        #[cfg(target_os = "linux")]
        assert!(matches!(result, Err(CryptoError::RamDirNotRamfs)));
        assert!(ram_is_empty(&ram)?);
        Ok(())
    }
}
