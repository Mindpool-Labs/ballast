// SPDX-License-Identifier: Apache-2.0

//! Fail-closed upstream endpoint validation for `0o600` Unix domain sockets and loopback TCP.

use crate::AssuranceTier;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Validated upstream inference backend transport endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "target", rename_all = "kebab-case")]
pub enum BackendEndpoint {
    /// Local Unix domain socket with `0o700` euid-owned parent directory and `0o600` euid-owned socket.
    UnixSocket(PathBuf),
    /// Loopback-only TCP address (`127.0.0.1` or `::1`), permitted only on `sovereign-local` with explicit opt-in.
    LoopbackTcp(SocketAddr),
}

/// Fail-closed upstream endpoint validation errors.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EndpointError {
    #[error("loopback TCP upstream is forbidden in confidential assurance tiers")]
    LoopbackForbiddenInConfidentialTier,
    #[error("loopback TCP upstream requires explicit --allow-loopback-upstream opt-in")]
    LoopbackOptInRequired,
    #[error("upstream TCP address must be strictly loopback (127.0.0.1 or ::1)")]
    NonLoopbackAddress,
    #[error("upstream Unix socket path must be absolute and have a parent directory")]
    InvalidUnixSocketPath,
    #[error("upstream Unix socket path does not exist")]
    SocketNotFound,
    #[error("upstream Unix socket validation failed: {0}")]
    UnixSocketIo(String),
    #[error("upstream Unix socket parent directory must not be a symlink")]
    ParentIsSymlink,
    #[error(
        "upstream Unix socket parent directory must be owned by effective UID with mode 0o700"
    )]
    InsecureParentDirectory,
    #[error("upstream Unix socket must not be a symlink")]
    SocketIsSymlink,
    #[error("upstream Unix socket path is not a Unix socket")]
    NotAUnixSocket,
    #[error("upstream Unix socket must be owned by effective UID with mode 0o600")]
    InsecureSocketPermissions,
    #[error("Unix domain sockets are not supported on this platform")]
    UnixSocketsUnsupported,
}

/// Returns `true` only for strict IPv4 (`127.0.0.0/8` non-zero) or strict IPv6 (`::1`) loopback addresses.
/// Rejects IPv4-mapped IPv6 addresses (`::ffff:127.0.0.1`) and unspecified addresses (`0.0.0.0`, `::`).
#[must_use]
pub const fn is_strict_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

/// Validates a [`BackendEndpoint`] fail-closed against the active [`AssuranceTier`].
///
/// # Errors
/// Returns [`EndpointError`] if transport policy, loopback restriction, or Unix socket ownership/mode
/// invariants are violated.
pub fn validate_endpoint(
    endpoint: &BackendEndpoint,
    tier: AssuranceTier,
    allow_loopback_upstream: bool,
) -> Result<(), EndpointError> {
    match endpoint {
        BackendEndpoint::LoopbackTcp(addr) => {
            if tier != AssuranceTier::SovereignLocal {
                return Err(EndpointError::LoopbackForbiddenInConfidentialTier);
            }
            if !allow_loopback_upstream {
                return Err(EndpointError::LoopbackOptInRequired);
            }
            if !is_strict_loopback(addr.ip()) || addr.port() == 0 {
                return Err(EndpointError::NonLoopbackAddress);
            }
            Ok(())
        }
        BackendEndpoint::UnixSocket(path) => validate_unix_socket_path(path),
    }
}

/// Validates a [`BackendEndpoint`] prior to spawning a supervised local backend.
///
/// For `LoopbackTcp`, enforces the exact same rules as [`validate_endpoint`]. For `UnixSocket`,
/// validates the `0o700` euid-owned parent directory and rejects existing symlinks, non-sockets,
/// or sockets owned by another UID, without requiring the socket file to already exist.
///
/// # Errors
/// Returns [`EndpointError`] if transport policy or pre-spawn Unix socket directory/file
/// invariants are violated.
pub fn validate_endpoint_pre_spawn(
    endpoint: &BackendEndpoint,
    tier: AssuranceTier,
    allow_loopback_upstream: bool,
) -> Result<(), EndpointError> {
    match endpoint {
        BackendEndpoint::LoopbackTcp(_) => {
            validate_endpoint(endpoint, tier, allow_loopback_upstream)
        }
        BackendEndpoint::UnixSocket(path) => validate_unix_socket_pre_spawn(path),
    }
}

/// Validates a Unix socket's `0o700` parent directory and any existing stale socket prior to spawn.
///
/// # Errors
/// Returns [`EndpointError`] if the parent directory is invalid or an existing path is a symlink,
/// non-socket, or owned by another UID.
#[cfg(unix)]
pub fn validate_unix_socket_pre_spawn(path: &Path) -> Result<(), EndpointError> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let euid = validate_unix_socket_parent(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(sock_meta) => {
            if sock_meta.file_type().is_symlink() {
                return Err(EndpointError::SocketIsSymlink);
            }
            if !sock_meta.file_type().is_socket() {
                return Err(EndpointError::NotAUnixSocket);
            }
            if sock_meta.uid() != euid {
                return Err(EndpointError::InsecureSocketPermissions);
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(EndpointError::UnixSocketIo(err.to_string())),
    }
}

/// Non-Unix stub: fails closed.
///
/// # Errors
/// Always returns [`EndpointError::UnixSocketsUnsupported`].
#[cfg(not(unix))]
pub fn validate_unix_socket_pre_spawn(_path: &Path) -> Result<(), EndpointError> {
    Err(EndpointError::UnixSocketsUnsupported)
}

#[cfg(unix)]
fn validate_unix_socket_parent(path: &Path) -> Result<u32, EndpointError> {
    use std::os::unix::fs::MetadataExt;

    if !path.is_absolute() {
        return Err(EndpointError::InvalidUnixSocketPath);
    }
    let Some(parent) = path.parent() else {
        return Err(EndpointError::InvalidUnixSocketPath);
    };

    let euid = rustix::process::geteuid().as_raw();

    let parent_meta = std::fs::symlink_metadata(parent)
        .map_err(|err| EndpointError::UnixSocketIo(err.to_string()))?;
    if parent_meta.file_type().is_symlink() {
        return Err(EndpointError::ParentIsSymlink);
    }
    let parent_mode = parent_meta.mode() & 0o777;
    if !parent_meta.file_type().is_dir() || parent_meta.uid() != euid || parent_mode != 0o700 {
        return Err(EndpointError::InsecureParentDirectory);
    }
    Ok(euid)
}

/// Re-validates a Unix domain socket path immediately before connect (mitigating path-swap races).
///
/// # Errors
/// Returns [`EndpointError`] if the parent directory is not `0o700` euid-owned or the socket is
/// missing, a symlink, not a socket, wrong owner, or not `0o600`.
#[cfg(unix)]
pub fn validate_unix_socket_path(path: &Path) -> Result<(), EndpointError> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let euid = validate_unix_socket_parent(path)?;

    let sock_meta = std::fs::symlink_metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            EndpointError::SocketNotFound
        } else {
            EndpointError::UnixSocketIo(err.to_string())
        }
    })?;
    if sock_meta.file_type().is_symlink() {
        return Err(EndpointError::SocketIsSymlink);
    }
    if !sock_meta.file_type().is_socket() {
        return Err(EndpointError::NotAUnixSocket);
    }
    let sock_mode = sock_meta.mode() & 0o777;
    if sock_meta.uid() != euid || sock_mode != 0o600 {
        return Err(EndpointError::InsecureSocketPermissions);
    }

    Ok(())
}

/// Non-Unix stub: fails closed.
///
/// # Errors
/// Always returns [`EndpointError::UnixSocketsUnsupported`].
#[cfg(not(unix))]
pub fn validate_unix_socket_path(_path: &Path) -> Result<(), EndpointError> {
    Err(EndpointError::UnixSocketsUnsupported)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    #[test]
    fn loopback_rules_enforce_tier_opt_in_and_strict_ip() {
        let lo_v4 =
            BackendEndpoint::LoopbackTcp(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000));
        let lo_v6 =
            BackendEndpoint::LoopbackTcp(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 8000));
        let wildcard =
            BackendEndpoint::LoopbackTcp(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8000));
        let mapped = BackendEndpoint::LoopbackTcp(SocketAddr::new(
            IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped()),
            8000,
        ));

        assert_eq!(
            validate_endpoint(&lo_v4, AssuranceTier::SovereignLocal, false),
            Err(EndpointError::LoopbackOptInRequired)
        );
        assert_eq!(
            validate_endpoint(&lo_v4, AssuranceTier::SovereignLocal, true),
            Ok(())
        );
        assert_eq!(
            validate_endpoint(&lo_v6, AssuranceTier::SovereignLocal, true),
            Ok(())
        );
        assert_eq!(
            validate_endpoint(&wildcard, AssuranceTier::SovereignLocal, true),
            Err(EndpointError::NonLoopbackAddress)
        );
        assert_eq!(
            validate_endpoint(&mapped, AssuranceTier::SovereignLocal, true),
            Err(EndpointError::NonLoopbackAddress)
        );
        assert_eq!(
            validate_endpoint(&lo_v4, AssuranceTier::ConfidentialCpu, true),
            Err(EndpointError::LoopbackForbiddenInConfidentialTier)
        );
        assert_eq!(
            validate_endpoint(&lo_v4, AssuranceTier::ConfidentialGpu, true),
            Err(EndpointError::LoopbackForbiddenInConfidentialTier)
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_socket_validation_enforces_0700_dir_0600_socket_and_no_symlinks(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::{symlink, PermissionsExt};
        use std::os::unix::net::UnixListener;

        let tmp = tempfile::tempdir()?;
        let sock_dir = tmp.path().join("run");
        std::fs::create_dir(&sock_dir)?;
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o755))?;

        let sock_path = sock_dir.join("vllm.sock");
        let _listener = UnixListener::bind(&sock_path)?;
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;

        // Parent dir 0o755 must fail closed.
        assert_eq!(
            validate_endpoint(
                &BackendEndpoint::UnixSocket(sock_path.clone()),
                AssuranceTier::SovereignLocal,
                false
            ),
            Err(EndpointError::InsecureParentDirectory)
        );

        // Fix parent dir to 0o700 -> should pass.
        std::fs::set_permissions(&sock_dir, std::fs::Permissions::from_mode(0o700))?;
        assert_eq!(
            validate_endpoint(
                &BackendEndpoint::UnixSocket(sock_path.clone()),
                AssuranceTier::SovereignLocal,
                false
            ),
            Ok(())
        );

        // Relax socket mode to 0o644 -> must fail.
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o644))?;
        assert_eq!(
            validate_endpoint(
                &BackendEndpoint::UnixSocket(sock_path.clone()),
                AssuranceTier::SovereignLocal,
                false
            ),
            Err(EndpointError::InsecureSocketPermissions)
        );

        // Symlink to socket -> must fail.
        std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))?;
        let link_path = sock_dir.join("link.sock");
        symlink(&sock_path, &link_path)?;
        assert_eq!(
            validate_endpoint(
                &BackendEndpoint::UnixSocket(link_path),
                AssuranceTier::SovereignLocal,
                false
            ),
            Err(EndpointError::SocketIsSymlink)
        );

        // Regular file -> must fail.
        let reg_path = sock_dir.join("not-a-sock");
        std::fs::write(&reg_path, b"hello")?;
        std::fs::set_permissions(&reg_path, std::fs::Permissions::from_mode(0o600))?;
        assert_eq!(
            validate_endpoint(
                &BackendEndpoint::UnixSocket(reg_path),
                AssuranceTier::SovereignLocal,
                false
            ),
            Err(EndpointError::NotAUnixSocket)
        );

        Ok(())
    }
}
