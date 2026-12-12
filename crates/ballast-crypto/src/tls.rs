// SPDX-License-Identifier: Apache-2.0

//! TLS 1.3-only server configuration on `aws-lc-rs`, with FIPS status read from rustls.

use std::fmt;
use std::io::Read as _;
use std::path::Path;
use std::sync::{Arc, RwLock};

use rustls::crypto::{CryptoProvider, SupportedKxGroup};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::{ClientHello, NoServerSessionStorage, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls::{NamedGroup, ServerConfig};
use zeroize::Zeroizing;

use crate::{constant_time_eq, sha256, CryptoError, Result};

/// Maximum TLS certificate chain or private key PEM file size (`256 KiB`).
pub const MAX_TLS_PEM_BYTES: usize = 256 * 1024;

/// Proof that `ServerConfig::fips()` returned `true` for a config built in this crate.
///
/// Only [`server_config_with_resolver`] and [`build_tls_server_config`] create this token.
/// External crates cannot construct it because the field is private.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedFips(());

impl VerifiedFips {
    /// Creates the token after rustls confirmed FIPS mode.
    pub(crate) const fn new() -> Self {
        Self(())
    }
}

/// Post-quantum key exchange policy for TLS 1.3 clients and servers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PqTlsPolicy {
    /// Keep the provider's key exchange groups and offer `X25519MLKEM768` first when present.
    #[default]
    PreferPq,
    /// Accept only `X25519MLKEM768`. Session resumption, tickets, and early data are off.
    RequirePq,
    /// Accept only `MLKEM1024`.
    RequirePqL5,
}

/// Key exchange group negotiated on a TLS connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsKexSummary {
    /// IANA TLS group name as spelled by rustls, for example `X25519MLKEM768`.
    pub group_name: &'static str,
    /// `true` when the group includes an ML-KEM component.
    pub is_post_quantum: bool,
}

/// Returns the negotiated key exchange group, or `None` before the server selects one.
#[must_use]
pub fn tls_kex_summary(conn: &rustls::ServerConnection) -> Option<TlsKexSummary> {
    let group = conn.negotiated_key_exchange_group()?.name();
    Some(TlsKexSummary {
        group_name: group.as_str().unwrap_or("unknown"),
        is_post_quantum: is_post_quantum_group(group),
    })
}

const fn is_post_quantum_group(group: NamedGroup) -> bool {
    matches!(
        group,
        NamedGroup::X25519MLKEM768
            | NamedGroup::secp256r1MLKEM768
            | NamedGroup::MLKEM512
            | NamedGroup::MLKEM768
            | NamedGroup::MLKEM1024
    )
}

/// Returns the key exchange groups that `policy` allows from `provider`.
fn kx_groups_for_policy(
    provider: &CryptoProvider,
    policy: PqTlsPolicy,
) -> Vec<&'static dyn SupportedKxGroup> {
    match policy {
        PqTlsPolicy::PreferPq => {
            let mut groups = provider.kx_groups.clone();
            if let Some(position) = groups
                .iter()
                .position(|group| group.name() == NamedGroup::X25519MLKEM768)
            {
                let hybrid = groups.remove(position);
                groups.insert(0, hybrid);
            }
            groups
        }
        PqTlsPolicy::RequirePqL5 => vec![rustls::crypto::aws_lc_rs::kx_group::MLKEM1024],
        PqTlsPolicy::RequirePq => vec![rustls::crypto::aws_lc_rs::kx_group::X25519MLKEM768],
    }
}

/// Builds a client provider with the requested TLS key exchange groups.
/// Prefer the hybrid group and offer level 5 before classical fallbacks.
#[must_use]
pub fn client_crypto_provider_for_policy(policy: PqTlsPolicy) -> CryptoProvider {
    use rustls::crypto::aws_lc_rs::kx_group;
    let mut provider = rustls::crypto::aws_lc_rs::default_provider();
    if policy == PqTlsPolicy::PreferPq {
        provider.kx_groups.retain(|group| {
            !matches!(
                group.name(),
                NamedGroup::X25519MLKEM768 | NamedGroup::MLKEM1024
            )
        });
        provider.kx_groups.insert(0, kx_group::MLKEM1024);
        provider.kx_groups.insert(0, kx_group::X25519MLKEM768);
    } else {
        provider.kx_groups = kx_groups_for_policy(&provider, policy);
    }
    provider
}

/// Opaque validated TLS certificate chain and matching private key staged for swap.
///
/// Can only be constructed by [`ReloadableCertResolver::stage_tls_reload`] or
/// [`ReloadableCertResolver::stage_tls_reload_pem`], which verify key/cert consistency and
/// SPKI equality with the boot leaf certificate.
pub struct StagedTlsCert {
    certified: Arc<CertifiedKey>,
}

impl fmt::Debug for StagedTlsCert {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StagedTlsCert").finish_non_exhaustive()
    }
}

/// Runtime-reloadable TLS 1.3 leaf certificate resolver that pins the boot SPKI digest.
///
/// A reload swaps the [`CertifiedKey`] only after verifying that the new leaf certificate's
/// `SubjectPublicKeyInfo` SHA-256 equals `boot_spki_sha256` in constant time, keeping
/// `AttestationService` and `tls_spki_sha256` immutable for the lifetime of the boot.
pub struct ReloadableCertResolver {
    current: Arc<RwLock<Arc<CertifiedKey>>>,
    boot_spki_sha256: String,
    provider: Arc<CryptoProvider>,
}

impl ReloadableCertResolver {
    /// Parses a PEM certificate chain and private key and constructs a pinned resolver.
    ///
    /// # Errors
    /// Returns [`CryptoError`] if PEM parsing fails, the leaf certificate has an invalid SPKI,
    /// or `provider` rejects the key/certificate pair.
    pub fn from_pem(
        cert_pem: &[u8],
        key_pem: &[u8],
        provider: Arc<CryptoProvider>,
    ) -> Result<Self> {
        let (certified, boot_spki_sha256) =
            build_certified_key_from_pem(cert_pem, key_pem, &provider)?;
        Ok(Self {
            current: Arc::new(RwLock::new(Arc::new(certified))),
            boot_spki_sha256,
            provider,
        })
    }

    /// Returns the immutable lowercase hex SHA-256 of the boot leaf SPKI.
    #[must_use]
    pub fn boot_spki_sha256(&self) -> &str {
        &self.boot_spki_sha256
    }

    /// Reads, parses, and validates a candidate TLS certificate chain and private key from disk
    /// without mutating the active resolver.
    ///
    /// Reads the certificate chain via a single non-symlink open and the private key via a strict
    /// `0o600` euid-owned non-symlink open (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` on Unix) into a
    /// pre-allocated zeroizing buffer capped at [`MAX_TLS_PEM_BYTES`] (`256 KiB`), verifies the
    /// private key matches the leaf certificate, and requires `constant_time_eq(new_spki, boot_spki)`.
    ///
    /// # Errors
    /// Returns [`CryptoError::TlsSpkiMismatch`] if the leaf public key changed, or another
    /// [`CryptoError`] if file reading, `0o600`/owner checks, PEM parsing, or key/cert
    /// verification fails.
    pub fn stage_tls_reload(&self, cert_path: &Path, key_path: &Path) -> Result<StagedTlsCert> {
        let cert_pem = read_regular_file_zeroizing(cert_path, MAX_TLS_PEM_BYTES)?;
        let key_pem = read_private_0600_file_zeroizing(key_path, MAX_TLS_PEM_BYTES)?;
        self.stage_tls_reload_pem(&cert_pem, &key_pem)
    }

    /// Parses and validates an in-memory candidate TLS certificate chain and private key against
    /// [`Self::boot_spki_sha256`] without mutating the active resolver.
    ///
    /// # Errors
    /// Returns [`CryptoError::TlsSpkiMismatch`] if the leaf public key changed, or another
    /// [`CryptoError`] if PEM parsing, size bounds, or key/cert verification fails.
    pub fn stage_tls_reload_pem(&self, cert_pem: &[u8], key_pem: &[u8]) -> Result<StagedTlsCert> {
        if cert_pem.len() > MAX_TLS_PEM_BYTES || key_pem.len() > MAX_TLS_PEM_BYTES {
            return Err(CryptoError::PrivateFile("TLS PEM input exceeds 256 KiB"));
        }
        let certs = parse_certificates(cert_pem)?;
        let leaf = certs
            .first()
            .ok_or(CryptoError::InvalidPem("no certificate found"))?;
        let new_spki = compute_spki_sha256_from_der(leaf.as_ref())?;
        if !constant_time_eq(new_spki.as_bytes(), self.boot_spki_sha256.as_bytes()) {
            return Err(CryptoError::TlsSpkiMismatch);
        }
        let key = parse_private_key(key_pem)?;
        let certified = CertifiedKey::from_der(certs, key, &self.provider)
            .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
        certified
            .keys_match()
            .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
        Ok(StagedTlsCert {
            certified: Arc::new(certified),
        })
    }

    /// Atomically swaps in a staged [`StagedTlsCert`] after re-verifying its leaf SPKI and
    /// key/certificate consistency.
    ///
    /// # Errors
    /// Returns [`CryptoError::TlsSpkiMismatch`] if the leaf SPKI does not match, or
    /// [`CryptoError::TlsConfig`] if the certificate chain is empty, keys mismatch, or the lock
    /// is poisoned.
    pub fn swap(&self, staged: StagedTlsCert) -> Result<()> {
        let leaf = staged
            .certified
            .cert
            .first()
            .ok_or(CryptoError::InvalidPem("no certificate found"))?;
        let spki = compute_spki_sha256_from_der(leaf.as_ref())?;
        if !constant_time_eq(spki.as_bytes(), self.boot_spki_sha256.as_bytes()) {
            return Err(CryptoError::TlsSpkiMismatch);
        }
        staged
            .certified
            .keys_match()
            .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
        let mut guard = self.current.write().map_err(|_| {
            CryptoError::TlsConfig("TLS certificate resolver lock poisoned".to_owned())
        })?;
        *guard = staged.certified;
        Ok(())
    }

    /// Returns the DER bytes of the currently active leaf certificate.
    ///
    /// # Errors
    /// Returns [`CryptoError`] if the resolver lock is poisoned or no leaf certificate is present.
    pub fn current_leaf_cert_der(&self) -> Result<Vec<u8>> {
        let guard = self.current.read().map_err(|_| {
            CryptoError::TlsConfig("TLS certificate resolver lock poisoned".to_owned())
        })?;
        let leaf = guard
            .cert
            .first()
            .ok_or(CryptoError::InvalidPem("no certificate found"))?;
        Ok(leaf.as_ref().to_vec())
    }
}

impl ResolvesServerCert for ReloadableCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.current.read().ok().map(|guard| Arc::clone(&*guard))
    }
}

impl fmt::Debug for ReloadableCertResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReloadableCertResolver")
            .field("boot_spki_sha256", &self.boot_spki_sha256)
            .finish_non_exhaustive()
    }
}

fn build_certified_key_from_pem(
    cert_pem: &[u8],
    key_pem: &[u8],
    provider: &CryptoProvider,
) -> Result<(CertifiedKey, String)> {
    let certs = parse_certificates(cert_pem)?;
    let leaf = certs
        .first()
        .ok_or(CryptoError::InvalidPem("no certificate found"))?;
    let spki_sha256 = compute_spki_sha256_from_der(leaf.as_ref())?;
    let key = parse_private_key(key_pem)?;
    let certified = CertifiedKey::from_der(certs, key, provider)
        .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
    certified
        .keys_match()
        .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
    Ok((certified, spki_sha256))
}

/// Built TLS server configuration with its honest FIPS status and leaf SPKI digest.
///
/// Fields are private. Read them through the getters, so callers cannot pair a
/// config with a FIPS token or SPKI digest that the build did not produce.
#[derive(Clone)]
pub struct TlsServerConfig {
    config: Arc<ServerConfig>,
    fips: Option<VerifiedFips>,
    tls_spki_sha256: String,
    resolver: Arc<ReloadableCertResolver>,
    pq_policy: PqTlsPolicy,
}

impl TlsServerConfig {
    /// Enables HTTP/2 negotiation with HTTP/1.1 fallback on the inference listener.
    #[must_use]
    pub fn with_http2(mut self, enabled: bool) -> Self {
        Arc::make_mut(&mut self.config).alpn_protocols = if enabled {
            vec![b"h2".to_vec(), b"http/1.1".to_vec()]
        } else {
            Vec::new()
        };
        self
    }

    /// Reports whether the listener advertises HTTP/2.
    #[must_use]
    pub fn http2_enabled(&self) -> bool {
        self.config.alpn_protocols.iter().any(|p| p == b"h2")
    }

    /// Returns the shared rustls configuration that allows only TLS 1.3.
    #[must_use]
    pub fn config(&self) -> &Arc<ServerConfig> {
        &self.config
    }

    /// Returns the FIPS token, or `None` when rustls reports FIPS mode inactive.
    #[must_use]
    pub fn fips(&self) -> Option<&VerifiedFips> {
        self.fips.as_ref()
    }

    /// Returns `true` only when rustls reports FIPS mode on [`Self::config`].
    #[must_use]
    pub fn fips_active(&self) -> bool {
        self.fips.is_some()
    }

    /// Returns the lowercase hex SHA-256 of the leaf certificate `SubjectPublicKeyInfo` DER.
    #[must_use]
    pub fn spki_sha256(&self) -> &str {
        &self.tls_spki_sha256
    }

    /// Returns the runtime-reloadable certificate resolver attached to this TLS config.
    #[must_use]
    pub fn resolver(&self) -> &Arc<ReloadableCertResolver> {
        &self.resolver
    }

    /// Returns the post-quantum key exchange policy applied to [`Self::config`].
    #[must_use]
    pub const fn pq_policy(&self) -> PqTlsPolicy {
        self.pq_policy
    }
}

impl fmt::Debug for TlsServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsServerConfig")
            .field("fips", &self.fips)
            .field("tls_spki_sha256", &self.tls_spki_sha256)
            .field("pq_policy", &self.pq_policy)
            .finish_non_exhaustive()
    }
}

/// Builds a TLS 1.3-only server configuration backed by [`ReloadableCertResolver`] under
/// [`PqTlsPolicy::PreferPq`].
///
/// When `require_fips` is `true`, the call fails unless `ServerConfig::fips()`
/// reports FIPS mode on the built config.
///
/// # Errors
/// Returns [`CryptoError`] when rustls rejects the configuration or `require_fips` is set and
/// rustls reports FIPS mode inactive.
pub fn server_config_with_resolver(
    resolver: Arc<ReloadableCertResolver>,
    require_fips: bool,
) -> Result<TlsServerConfig> {
    server_config_with_resolver_with_pq_policy(resolver, require_fips, PqTlsPolicy::PreferPq)
}

/// Builds a TLS 1.3-only server configuration backed by [`ReloadableCertResolver`] under
/// `pq_policy`.
///
/// The FIPS check runs on the final config, after key exchange group selection, so a policy
/// that leaves only non-approved groups cannot pass `require_fips`.
///
/// # Errors
/// Returns [`CryptoError`] when rustls rejects the configuration or `require_fips` is set and
/// rustls reports FIPS mode inactive.
pub fn server_config_with_resolver_with_pq_policy(
    resolver: Arc<ReloadableCertResolver>,
    require_fips: bool,
    pq_policy: PqTlsPolicy,
) -> Result<TlsServerConfig> {
    server_config_with_client_trust(resolver, require_fips, pq_policy, None, None)
}

/// Builds a TLS 1.3 configuration with optional mandatory client authentication.
///
/// # Errors
/// Rejects unreadable, empty or invalid trust material and unsupported TLS policies.
pub fn server_config_with_client_trust(
    resolver: Arc<ReloadableCertResolver>,
    require_fips: bool,
    pq_policy: PqTlsPolicy,
    ca: Option<&Path>,
    crl: Option<&Path>,
) -> Result<TlsServerConfig> {
    let mut provider = (*resolver.provider).clone();
    provider.kx_groups = kx_groups_for_policy(&provider, pq_policy);
    let cert_resolver: Arc<dyn ResolvesServerCert> =
        Arc::<ReloadableCertResolver>::clone(&resolver);
    let provider = Arc::new(provider);
    let builder = ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|err| CryptoError::TlsConfig(err.to_string()))?;
    let invalid = || CryptoError::TlsConfig("invalid client trust material".into());
    let auth = if let Some(path) = ca {
        let bytes = read_regular_file_zeroizing(&path.canonicalize()?, MAX_TLS_PEM_BYTES)?;
        let mut roots = rustls::RootCertStore::empty();
        for cert in rustls_pemfile::certs(&mut bytes.as_slice()) {
            roots.add(cert?).map_err(|_| invalid())?;
        }
        let mut verifier =
            rustls::server::WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider);
        if let Some(path) = crl {
            let bytes = read_regular_file_zeroizing(&path.canonicalize()?, MAX_TLS_PEM_BYTES)?;
            let crls =
                rustls_pemfile::crls(&mut bytes.as_slice()).collect::<std::io::Result<Vec<_>>>()?;
            if crls.is_empty() {
                return Err(invalid());
            }
            verifier = verifier.with_crls(crls).enforce_revocation_expiration();
        }
        builder.with_client_cert_verifier(verifier.build().map_err(|_| invalid())?)
    } else {
        if crl.is_some() {
            return Err(invalid());
        }
        builder.with_no_client_auth()
    };
    let mut config = auth.with_cert_resolver(cert_resolver);
    if ca.is_some() || pq_policy != PqTlsPolicy::PreferPq {
        // A resumed session would bypass a fresh hybrid key exchange.
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
        config.max_early_data_size = 0;
    }

    let fips = config.fips().then(VerifiedFips::new);
    if require_fips && fips.is_none() {
        return Err(CryptoError::FipsNotActive);
    }
    let tls_spki_sha256 = resolver.boot_spki_sha256.clone();
    Ok(TlsServerConfig {
        config: Arc::new(config),
        fips,
        tls_spki_sha256,
        resolver,
        pq_policy,
    })
}

/// Builds a TLS 1.3-only server configuration from PEM certificate chain and key.
///
/// When `require_fips` is `true`, the call fails unless `ServerConfig::fips()`
/// reports FIPS mode on the built config.
///
/// # Errors
/// Returns [`CryptoError`] when PEM parsing fails, rustls rejects the material,
/// or `require_fips` is set and rustls reports FIPS mode inactive.
pub fn build_tls_server_config(
    cert_pem: &[u8],
    key_pem: &[u8],
    require_fips: bool,
) -> Result<TlsServerConfig> {
    build_tls_server_config_with_pq_policy(cert_pem, key_pem, require_fips, PqTlsPolicy::PreferPq)
}

/// Builds a TLS 1.3-only server configuration from PEM certificate chain and key under
/// `pq_policy`.
///
/// # Errors
/// Returns [`CryptoError`] when PEM parsing fails, rustls rejects the material,
/// or `require_fips` is set and rustls reports FIPS mode inactive on the final config.
pub fn build_tls_server_config_with_pq_policy(
    cert_pem: &[u8],
    key_pem: &[u8],
    require_fips: bool,
    pq_policy: PqTlsPolicy,
) -> Result<TlsServerConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let resolver = Arc::new(ReloadableCertResolver::from_pem(
        cert_pem, key_pem, provider,
    )?);
    server_config_with_resolver_with_pq_policy(resolver, require_fips, pq_policy)
}

/// Reads a regular, non-symlink file capped at `max_bytes` into a zeroizing buffer via a single
/// `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` open on Unix.
///
/// # Errors
/// Returns [`CryptoError`] when the path is a symlink, not a regular file, exceeds `max_bytes`,
/// or fails I/O.
#[cfg(unix)]
pub fn read_regular_file_zeroizing(path: &Path, max_bytes: usize) -> Result<Zeroizing<Vec<u8>>> {
    read_unix_file_zeroizing(path, max_bytes, false)
}

/// Reads a regular, non-symlink file capped at `max_bytes` into a zeroizing buffer.
///
/// # Errors
/// Returns [`CryptoError`] when the path is a symlink, not a regular file, exceeds `max_bytes`,
/// or fails I/O.
#[cfg(not(unix))]
pub fn read_regular_file_zeroizing(path: &Path, max_bytes: usize) -> Result<Zeroizing<Vec<u8>>> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CryptoError::PrivateFile(
            "path must be a regular non-symlink file",
        ));
    }
    let mut file = std::fs::File::open(path)?;
    read_capped_zeroizing(&mut file, max_bytes)
}

/// Reads a `0o600` regular, non-symlink file owned by the effective UID capped at
/// `max_bytes` into a zeroizing buffer via a single `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` open.
///
/// # Errors
/// Returns [`CryptoError`] when the path is a symlink, not a regular file, has wrong ownership or
/// mode (must be exact `0o600`), exceeds `max_bytes`, or fails I/O.
#[cfg(unix)]
pub fn read_private_0600_file_zeroizing(
    path: &Path,
    max_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    read_unix_file_zeroizing(path, max_bytes, true)
}

/// Rejects `0o600`-enforced credential files on non-Unix platforms.
///
/// # Errors
/// Always returns [`CryptoError::UnsupportedPlatform`].
#[cfg(not(unix))]
pub fn read_private_0600_file_zeroizing(
    _path: &Path,
    _max_bytes: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    Err(CryptoError::UnsupportedPlatform)
}

#[cfg(unix)]
fn read_unix_file_zeroizing(
    path: &Path,
    max_bytes: usize,
    require_private_0600: bool,
) -> Result<Zeroizing<Vec<u8>>> {
    use rustix::fs::{fstat, open, FileType, Mode, OFlags};
    use rustix::process::geteuid;

    let fd = open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let stat = fstat(&fd)?;
    if !FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(CryptoError::PrivateFile("path is not a regular file"));
    }
    if require_private_0600 {
        if stat.st_uid != geteuid().as_raw() {
            return Err(CryptoError::PrivateFile(
                "file is not owned by the effective user",
            ));
        }
        let mode = stat.st_mode & 0o7777;
        if mode != 0o600 {
            return Err(CryptoError::PrivateFile("file must have mode 0o600"));
        }
    }
    let mut file = std::fs::File::from(fd);
    read_capped_zeroizing(&mut file, max_bytes)
}

fn read_capped_zeroizing(file: &mut std::fs::File, max_bytes: usize) -> Result<Zeroizing<Vec<u8>>> {
    use zeroize::Zeroize as _;

    let mut buf = Zeroizing::new(vec![0u8; max_bytes]);
    let mut filled = 0usize;
    while filled < max_bytes {
        let window = buf
            .get_mut(filled..)
            .ok_or(CryptoError::PrivateFile("read window"))?;
        match file.read(window) {
            Ok(0) => break,
            Ok(count) => filled = filled.saturating_add(count),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
    if filled == max_bytes {
        let mut extra = [0u8; 1];
        loop {
            match file.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => {
                    extra.zeroize();
                    return Err(CryptoError::PrivateFile("file exceeds maximum byte limit"));
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err.into()),
            }
        }
    }
    buf.truncate(filled);
    Ok(buf)
}

/// Computes the SHA-256 digest of a certificate's `SubjectPublicKeyInfo` DER.
///
/// The digest covers the complete SPKI structure exactly as encoded in the certificate.
///
/// # Errors
/// Returns [`CryptoError::Certificate`] when the input is not one DER certificate.
pub fn compute_spki_sha256_from_der(cert_der: &[u8]) -> Result<String> {
    let (rest, cert) = x509_parser::parse_x509_certificate(cert_der)
        .map_err(|err| CryptoError::Certificate(err.to_string()))?;
    if !rest.is_empty() {
        return Err(CryptoError::Certificate(
            "trailing bytes after certificate".to_owned(),
        ));
    }
    Ok(hex::encode(sha256(cert.tbs_certificate.subject_pki.raw)))
}

fn parse_certificates(cert_pem: &[u8]) -> Result<Vec<CertificateDer<'static>>> {
    let mut reader = cert_pem;
    let certs = rustls_pemfile::certs(&mut reader)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| CryptoError::InvalidPem("malformed certificate block"))?;
    if certs.is_empty() {
        return Err(CryptoError::InvalidPem("no certificate found"));
    }
    Ok(certs)
}

fn parse_private_key(key_pem: &[u8]) -> Result<PrivateKeyDer<'static>> {
    let mut reader = key_pem;
    rustls_pemfile::private_key(&mut reader)
        .map_err(|_| CryptoError::InvalidPem("malformed private key block"))?
        .ok_or(CryptoError::InvalidPem("no private key found"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::client::ClientConnection;
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, RootCertStore, ServerConnection};
    use std::error::Error;

    const CA_PEM: &[u8] = include_bytes!("../tests/fixtures/test-ca-cert.pem");
    const LEAF_PEM: &[u8] = include_bytes!("../tests/fixtures/test-leaf-cert.pem");
    const LEAF_KEY_PEM: &[u8] = include_bytes!("../tests/fixtures/test-leaf-key.pem");

    /// `openssl x509 -pubkey | openssl pkey -pubin -outform DER | openssl dgst -sha256`
    const LEAF_SPKI_SHA256: &str =
        "8b3d82147e3072feb733bcf14273f6534b70d1a52e6ea17d8e27f7b7df52f52d";

    #[test]
    fn spki_digest_matches_openssl_reference() -> std::result::Result<(), Box<dyn Error>> {
        let certs = parse_certificates(LEAF_PEM)?;
        let leaf = certs.first().ok_or("missing leaf")?;
        assert_eq!(
            compute_spki_sha256_from_der(leaf.as_ref())?,
            LEAF_SPKI_SHA256
        );
        Ok(())
    }

    #[test]
    fn spki_digest_rejects_trailing_bytes_and_garbage() -> std::result::Result<(), Box<dyn Error>> {
        let certs = parse_certificates(LEAF_PEM)?;
        let leaf = certs.first().ok_or("missing leaf")?;
        let mut with_trailer = leaf.as_ref().to_vec();
        with_trailer.push(0);
        assert!(compute_spki_sha256_from_der(&with_trailer).is_err());
        assert!(compute_spki_sha256_from_der(b"not a certificate").is_err());
        Ok(())
    }

    #[test]
    #[cfg_attr(feature = "fips", allow(clippy::unnecessary_wraps))]
    fn non_fips_config_reports_no_fips_token_when_not_required(
    ) -> std::result::Result<(), Box<dyn Error>> {
        #[cfg(not(feature = "fips"))]
        {
            let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
            assert!(built.fips().is_none());
            assert_eq!(built.spki_sha256(), LEAF_SPKI_SHA256);
        }
        Ok(())
    }

    #[test]
    fn getters_expose_the_built_material() -> std::result::Result<(), Box<dyn Error>> {
        let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        assert_eq!(built.spki_sha256(), LEAF_SPKI_SHA256);
        assert_eq!(built.fips_active(), built.fips().is_some());
        assert_eq!(built.fips_active(), built.config().fips());
        Ok(())
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn fips_required_fails_closed_without_fips_feature() {
        let result = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, true);
        assert_eq!(result.err(), Some(CryptoError::FipsNotActive));
    }

    #[cfg(feature = "fips")]
    #[test]
    fn fips_mode_active_when_enabled() -> std::result::Result<(), Box<dyn Error>> {
        let built = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, true)?;
        assert!(built.fips().is_some());
        assert!(built.config().fips());
        Ok(())
    }

    #[test]
    fn mandatory_client_auth_rejects_anonymous_tls13() -> std::result::Result<(), Box<dyn Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ca.pem");
        std::fs::write(&path, CA_PEM)?;
        let base = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let build = |crl| {
            server_config_with_client_trust(
                base.resolver().clone(),
                false,
                PqTlsPolicy::PreferPq,
                Some(&path),
                crl,
            )
        };
        let cfg = build(None)?;
        assert_eq!(cfg.config().send_tls13_tickets, 0);
        assert_eq!(cfg.config().max_early_data_size, 0);
        assert!(build(Some(&path)).is_err());
        let mut client = ClientConnection::new(
            client_config(&[&rustls::version::TLS13])?,
            ServerName::try_from("localhost")?,
        )?;
        let mut server = ServerConnection::new(cfg.config().clone())?;
        assert!(pump_handshake(&mut client, &mut server).is_err());
        Ok(())
    }

    #[test]
    fn tls13_client_completes_handshake() -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let client_cfg = client_config(&[&rustls::version::TLS13])?;
        let mut client = ClientConnection::new(client_cfg, ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        pump_handshake(&mut client, &mut server)?;
        assert_eq!(
            client.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        Ok(())
    }

    #[test]
    fn tls12_only_client_is_rejected() -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let client_cfg = client_config(&[&rustls::version::TLS12])?;
        let mut client = ClientConnection::new(client_cfg, ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        assert!(pump_handshake(&mut client, &mut server).is_err());
        Ok(())
    }

    fn client_config_with_groups(
        groups: Vec<&'static dyn SupportedKxGroup>,
    ) -> std::result::Result<Arc<ClientConfig>, Box<dyn Error>> {
        let mut roots = RootCertStore::empty();
        for ca in parse_certificates(CA_PEM)? {
            roots.add(ca)?;
        }
        let mut provider = rustls::crypto::aws_lc_rs::default_provider();
        provider.kx_groups = groups;
        let cfg = ClientConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok(Arc::new(cfg))
    }

    /// Runs one full in-memory handshake, including post-handshake tickets.
    fn connect(
        client_cfg: &Arc<ClientConfig>,
        server_cfg: &TlsServerConfig,
    ) -> std::result::Result<(ClientConnection, ServerConnection), Box<dyn Error>> {
        let mut client =
            ClientConnection::new(Arc::clone(client_cfg), ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        pump_handshake(&mut client, &mut server)?;
        Ok((client, server))
    }

    #[test]
    fn prefer_pq_negotiates_x25519mlkem768_with_default_client(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        assert_eq!(server_cfg.pq_policy(), PqTlsPolicy::PreferPq);
        let groups = &server_cfg.config().crypto_provider().kx_groups;
        assert_eq!(
            groups.first().map(|group| group.name()),
            Some(NamedGroup::X25519MLKEM768)
        );
        let (_, server) = connect(&client_config(&[&rustls::version::TLS13])?, &server_cfg)?;
        assert_eq!(
            tls_kex_summary(&server),
            Some(TlsKexSummary {
                group_name: "X25519MLKEM768",
                is_post_quantum: true,
            })
        );
        Ok(())
    }

    #[test]
    fn prefer_pq_keeps_provider_groups_and_accepts_classical_client(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let server_cfg = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            false,
            PqTlsPolicy::PreferPq,
        )?;
        let mut expected: Vec<NamedGroup> = rustls::crypto::aws_lc_rs::default_provider()
            .kx_groups
            .iter()
            .map(|group| group.name())
            .collect();
        expected.sort_by_key(|group| u16::from(*group));
        let mut actual: Vec<NamedGroup> = server_cfg
            .config()
            .crypto_provider()
            .kx_groups
            .iter()
            .map(|group| group.name())
            .collect();
        actual.sort_by_key(|group| u16::from(*group));
        assert_eq!(actual, expected);

        let classical =
            client_config_with_groups(vec![rustls::crypto::aws_lc_rs::kx_group::SECP256R1])?;
        let (_, server) = connect(&classical, &server_cfg)?;
        assert_eq!(
            tls_kex_summary(&server),
            Some(TlsKexSummary {
                group_name: "secp256r1",
                is_post_quantum: false,
            })
        );
        Ok(())
    }

    #[test]
    fn client_policy_limits_key_exchange() -> std::result::Result<(), Box<dyn Error>> {
        use rustls::crypto::aws_lc_rs::kx_group;
        let preferred = client_crypto_provider_for_policy(PqTlsPolicy::PreferPq);
        assert_eq!(
            preferred.kx_groups.first().map(|g| g.name()),
            Some(NamedGroup::X25519MLKEM768)
        );
        let strict = client_crypto_provider_for_policy(PqTlsPolicy::RequirePqL5);
        let l5 = client_config_with_groups(strict.kx_groups)?;
        let hybrid = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            false,
            PqTlsPolicy::RequirePq,
        )?;
        assert!(connect(&l5, &hybrid).is_err());

        let mut classical = rustls::crypto::aws_lc_rs::default_provider();
        classical.kx_groups = vec![kx_group::SECP256R1];
        let resolver =
            ReloadableCertResolver::from_pem(LEAF_PEM, LEAF_KEY_PEM, Arc::new(classical))?;
        let server = server_config_with_resolver(Arc::new(resolver), false)?;
        assert!(connect(&l5, &server).is_err());
        let default_client = client_config_with_groups(preferred.kx_groups)?;
        connect(&default_client, &server)?;
        connect(&default_client, &hybrid)?;
        Ok(())
    }

    #[test]
    fn l5_only_accepts_mlkem1024() -> std::result::Result<(), Box<dyn Error>> {
        use rustls::crypto::aws_lc_rs::kx_group;
        let server = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            false,
            PqTlsPolicy::RequirePqL5,
        )?;
        assert_eq!(server.config().send_tls13_tickets, 0);
        assert_eq!(server.config().max_early_data_size, 0);
        let (_, conn) = connect(
            &client_config_with_groups(vec![kx_group::MLKEM1024])?,
            &server,
        )?;
        assert_eq!(
            tls_kex_summary(&conn).map(|s| s.group_name),
            Some("MLKEM1024")
        );
        let other = client_config_with_groups(vec![kx_group::X25519MLKEM768, kx_group::X25519])?;
        assert!(connect(&other, &server).is_err());
        Ok(())
    }
    #[test]
    fn require_pq_accepts_hybrid_client_and_rejects_classical_client(
    ) -> std::result::Result<(), Box<dyn Error>> {
        use rustls::crypto::aws_lc_rs::kx_group;

        let server_cfg = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            false,
            PqTlsPolicy::RequirePq,
        )?;
        let groups: Vec<NamedGroup> = server_cfg
            .config()
            .crypto_provider()
            .kx_groups
            .iter()
            .map(|group| group.name())
            .collect();
        assert_eq!(groups, vec![NamedGroup::X25519MLKEM768]);

        let hybrid = client_config_with_groups(vec![kx_group::X25519MLKEM768])?;
        let (client, server) = connect(&hybrid, &server_cfg)?;
        assert_eq!(
            client.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        assert_eq!(
            tls_kex_summary(&server),
            Some(TlsKexSummary {
                group_name: "X25519MLKEM768",
                is_post_quantum: true,
            })
        );

        // A client that offers X25519 first still lands on the hybrid group.
        let mixed = client_config_with_groups(vec![kx_group::X25519, kx_group::X25519MLKEM768])?;
        let (_, server) = connect(&mixed, &server_cfg)?;
        assert_eq!(
            tls_kex_summary(&server).map(|summary| summary.is_post_quantum),
            Some(true)
        );

        for classical in [
            vec![kx_group::X25519],
            vec![kx_group::X25519, kx_group::SECP256R1, kx_group::SECP384R1],
        ] {
            let client_cfg = client_config_with_groups(classical)?;
            assert!(connect(&client_cfg, &server_cfg).is_err());
        }
        Ok(())
    }

    #[test]
    fn require_pq_sends_no_tickets_and_refuses_resumption(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let client_cfg = client_config(&[&rustls::version::TLS13])?;

        // Control: the default policy issues tickets and resumes, so the probe can see both.
        let prefer = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let (first, _) = connect(&client_cfg, &prefer)?;
        assert!(first.tls13_tickets_received() > 0);
        let (second, _) = connect(&client_cfg, &prefer)?;
        assert_eq!(
            second.handshake_kind(),
            Some(rustls::HandshakeKind::Resumed)
        );

        let require = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            false,
            PqTlsPolicy::RequirePq,
        )?;
        assert_eq!(require.config().send_tls13_tickets, 0);
        assert_eq!(require.config().max_early_data_size, 0);
        let fresh_client = client_config(&[&rustls::version::TLS13])?;
        let (first, _) = connect(&fresh_client, &require)?;
        assert_eq!(first.tls13_tickets_received(), 0);
        let (second, _) = connect(&fresh_client, &require)?;
        assert_eq!(second.handshake_kind(), Some(rustls::HandshakeKind::Full));

        // A ticket from a PreferPq server does not resume on a RequirePq server.
        let (resumed_attempt, _) = connect(&client_cfg, &require)?;
        assert_eq!(
            resumed_attempt.handshake_kind(),
            Some(rustls::HandshakeKind::Full)
        );
        Ok(())
    }

    #[cfg(not(feature = "fips"))]
    #[test]
    fn require_pq_with_fips_required_fails_closed_without_fips_feature() {
        let result = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            true,
            PqTlsPolicy::RequirePq,
        );
        assert_eq!(result.err(), Some(CryptoError::FipsNotActive));
    }

    #[cfg(feature = "fips")]
    #[test]
    fn require_pq_config_reports_fips_after_group_selection(
    ) -> std::result::Result<(), Box<dyn Error>> {
        let built = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            true,
            PqTlsPolicy::RequirePq,
        )?;
        assert!(built.config().fips());
        let prefer = build_tls_server_config_with_pq_policy(
            LEAF_PEM,
            LEAF_KEY_PEM,
            true,
            PqTlsPolicy::PreferPq,
        )?;
        assert!(prefer.config().fips());
        Ok(())
    }

    fn client_config(
        versions: &[&'static rustls::SupportedProtocolVersion],
    ) -> std::result::Result<Arc<ClientConfig>, Box<dyn Error>> {
        let mut roots = RootCertStore::empty();
        for ca in parse_certificates(CA_PEM)? {
            roots.add(ca)?;
        }
        let cfg = ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_protocol_versions(versions)?
        .with_root_certificates(roots)
        .with_no_client_auth();
        Ok(Arc::new(cfg))
    }

    /// Moves handshake bytes between two in-memory endpoints until both finish or one fails.
    fn pump_handshake(
        client: &mut ClientConnection,
        server: &mut ServerConnection,
    ) -> std::result::Result<(), Box<dyn Error>> {
        for _ in 0..32 {
            while client.wants_write() {
                let mut wire = Vec::new();
                client.write_tls(&mut wire)?;
                server.read_tls(&mut wire.as_slice())?;
                server.process_new_packets()?;
            }
            while server.wants_write() {
                let mut wire = Vec::new();
                server.write_tls(&mut wire)?;
                client.read_tls(&mut wire.as_slice())?;
                client.process_new_packets()?;
            }
            if !client.is_handshaking() && !server.is_handshaking() {
                return Ok(());
            }
        }
        Err("handshake did not finish".into())
    }

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let len = content.len();
        if len < 128 {
            out.push(u8::try_from(len).unwrap_or(0));
        } else if len < 256 {
            out.push(0x81);
            out.push(u8::try_from(len).unwrap_or(0));
        } else {
            out.push(0x82);
            out.push(u8::try_from((len >> 8) & 0xff).unwrap_or(0));
            out.push(u8::try_from(len & 0xff).unwrap_or(0));
        }
        out.extend_from_slice(content);
        out
    }

    fn der_seq(parts: &[&[u8]]) -> Vec<u8> {
        let mut body = Vec::new();
        for p in parts {
            body.extend_from_slice(p);
        }
        der_tlv(0x30, &body)
    }

    fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(bytes.len().saturating_add(1));
        body.push(0);
        body.extend_from_slice(bytes);
        der_tlv(0x03, &body)
    }

    fn pem_encode(label: &str, der: &[u8]) -> Vec<u8> {
        use base64::engine::general_purpose::STANDARD;
        use base64::Engine as _;

        format!(
            "-----BEGIN {label}-----\n{}\n-----END {label}-----\n",
            STANDARD.encode(der)
        )
        .into_bytes()
    }

    fn build_p256_self_signed_cert_pem(
        keypair: &aws_lc_rs::signature::EcdsaKeyPair,
        serial: u8,
        cn: &str,
    ) -> std::result::Result<Vec<u8>, Box<dyn Error>> {
        use aws_lc_rs::signature::KeyPair as _;

        let oid_ec_pub = der_tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01]);
        let oid_p256 = der_tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07]);
        let oid_ecdsa_sha256 = der_tlv(0x06, &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02]);
        let sig_alg = der_seq(&[&oid_ecdsa_sha256]);
        let spki = der_seq(&[
            &der_seq(&[&oid_ec_pub, &oid_p256]),
            &der_bit_string(keypair.public_key().as_ref()),
        ]);

        let oid_cn = der_tlv(0x06, &[0x55, 0x04, 0x03]);
        let cn_val = der_tlv(0x0c, cn.as_bytes());
        let name = der_seq(&[&der_tlv(0x31, &der_seq(&[&oid_cn, &cn_val]))]);

        let not_before = der_tlv(0x17, b"250101000000Z");
        let not_after = der_tlv(0x17, b"350101000000Z");
        let validity = der_seq(&[&not_before, &not_after]);

        let version = der_tlv(0xa0, &der_tlv(0x02, &[2]));
        let serial_der = der_tlv(0x02, &[serial]);

        let san_dns = der_tlv(0x82, b"localhost");
        let san_ext = der_seq(&[
            &der_tlv(0x06, &[0x55, 0x1d, 0x11]),
            &der_tlv(0x04, &der_seq(&[&san_dns])),
        ]);
        let extensions = der_tlv(0xa3, &der_seq(&[&san_ext]));

        let tbs = der_seq(&[
            &version,
            &serial_der,
            &sig_alg,
            &name,
            &validity,
            &name,
            &spki,
            &extensions,
        ]);
        let sig = keypair
            .sign(&aws_lc_rs::rand::SystemRandom::new(), &tbs)
            .map_err(|_| "sign failed")?;
        let cert_der = der_seq(&[&tbs, &sig_alg, &der_bit_string(sig.as_ref())]);
        Ok(pem_encode("CERTIFICATE", &cert_der))
    }

    #[test]
    fn same_key_tls_reload_succeeds_and_updates_served_certificate(
    ) -> std::result::Result<(), Box<dyn Error>> {
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{EcdsaKeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};

        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
            .map_err(|_| "keygen failed")?;
        let kp = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref())
            .map_err(|_| "parse pkcs8 failed")?;
        let key_pem = pem_encode("PRIVATE KEY", pkcs8.as_ref());
        let cert_v1 = build_p256_self_signed_cert_pem(&kp, 1, "localhost")?;
        let cert_v2 = build_p256_self_signed_cert_pem(&kp, 2, "localhost")?;

        let server_cfg = build_tls_server_config(&cert_v1, &key_pem, false)?;
        let initial_spki = server_cfg.spki_sha256().to_owned();
        let der_v1 = parse_certificates(&cert_v1)?
            .first()
            .ok_or("missing v1")?
            .as_ref()
            .to_vec();
        let der_v2 = parse_certificates(&cert_v2)?
            .first()
            .ok_or("missing v2")?
            .as_ref()
            .to_vec();
        assert_ne!(der_v1, der_v2);

        let dir = tempfile::tempdir()?;
        let cert_path = dir.path().join("leaf.pem");
        let key_path = dir.path().join("leaf.key");
        std::fs::write(&cert_path, &cert_v2)?;
        std::fs::write(&key_path, &key_pem)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))?;
        }

        let staged = server_cfg
            .resolver()
            .stage_tls_reload(&cert_path, &key_path)?;
        server_cfg.resolver().swap(staged)?;
        assert_eq!(server_cfg.resolver().boot_spki_sha256(), initial_spki);
        assert_eq!(server_cfg.resolver().current_leaf_cert_der()?, der_v2);

        // Handshake sees the renewed certificate.
        let mut roots = RootCertStore::empty();
        for ca in parse_certificates(&cert_v2)? {
            roots.add(ca)?;
        }
        let client_cfg = Arc::new(
            ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_root_certificates(roots)
            .with_no_client_auth(),
        );
        let mut client = ClientConnection::new(client_cfg, ServerName::try_from("localhost")?)?;
        let mut server = ServerConnection::new(Arc::clone(server_cfg.config()))?;
        pump_handshake(&mut client, &mut server)?;
        let presented = client
            .peer_certificates()
            .and_then(|chain| chain.first())
            .ok_or("missing peer cert")?;
        assert_eq!(presented.as_ref(), der_v2.as_slice());
        Ok(())
    }

    #[test]
    fn spki_changing_tls_reload_is_rejected_fail_closed() -> std::result::Result<(), Box<dyn Error>>
    {
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{EcdsaKeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};

        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let before_der = server_cfg.resolver().current_leaf_cert_der()?;

        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
            .map_err(|_| "keygen failed")?;
        let kp = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref())
            .map_err(|_| "parse pkcs8 failed")?;
        let other_key_pem = pem_encode("PRIVATE KEY", pkcs8.as_ref());
        let other_cert_pem = build_p256_self_signed_cert_pem(&kp, 7, "localhost")?;

        let err = server_cfg
            .resolver()
            .stage_tls_reload_pem(&other_cert_pem, &other_key_pem)
            .err();
        assert_eq!(err, Some(CryptoError::TlsSpkiMismatch));
        // Active certificate remains completely unchanged.
        assert_eq!(server_cfg.resolver().current_leaf_cert_der()?, before_der);

        // Mismatched key for existing leaf cert is also rejected.
        let mismatch = server_cfg
            .resolver()
            .stage_tls_reload_pem(LEAF_PEM, &other_key_pem);
        assert!(mismatch.is_err());

        // Oversized PEM (> 256 KiB) is rejected.
        let oversized = vec![b'A'; MAX_TLS_PEM_BYTES.saturating_add(1)];
        let oversized_err = server_cfg
            .resolver()
            .stage_tls_reload_pem(&oversized, LEAF_KEY_PEM)
            .err();
        assert!(matches!(oversized_err, Some(CryptoError::PrivateFile(_))));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn tls_reload_rejects_symlinks_and_private_reader_enforces_0600(
    ) -> std::result::Result<(), Box<dyn Error>> {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let server_cfg = build_tls_server_config(LEAF_PEM, LEAF_KEY_PEM, false)?;
        let dir = tempfile::tempdir()?;
        let real_cert = dir.path().join("real.pem");
        let real_key = dir.path().join("real.key");
        let link_cert = dir.path().join("link.pem");
        std::fs::write(&real_cert, LEAF_PEM)?;
        std::fs::write(&real_key, LEAF_KEY_PEM)?;
        std::fs::set_permissions(&real_key, std::fs::Permissions::from_mode(0o600))?;
        symlink(&real_cert, &link_cert)?;

        assert!(server_cfg
            .resolver()
            .stage_tls_reload(&link_cert, &real_key)
            .is_err());

        for bad_mode in [0o644, 0o400, 0o700] {
            std::fs::set_permissions(&real_key, std::fs::Permissions::from_mode(bad_mode))?;
            assert!(matches!(
                server_cfg
                    .resolver()
                    .stage_tls_reload(&real_cert, &real_key),
                Err(CryptoError::PrivateFile(_))
            ));
        }

        let secret = dir.path().join("secret.json");
        std::fs::write(&secret, b"{}")?;
        for bad_mode in [0o644, 0o400, 0o700] {
            std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(bad_mode))?;
            assert!(matches!(
                read_private_0600_file_zeroizing(&secret, 1024),
                Err(CryptoError::PrivateFile(_))
            ));
        }
        std::fs::set_permissions(&secret, std::fs::Permissions::from_mode(0o600))?;
        assert_eq!(
            read_private_0600_file_zeroizing(&secret, 1024)?.as_slice(),
            b"{}"
        );
        Ok(())
    }
}
