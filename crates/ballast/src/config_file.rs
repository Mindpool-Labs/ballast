// SPDX-License-Identifier: Apache-2.0

//! A flat TOML schema for serve options. Pass file values through the same
//! parsers, option groups and conflict checks as explicit command arguments.

use crate::Cli;
use clap::{parser::ValueSource, CommandFactory, Parser};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
};

const LIMIT: u64 = 256 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    restriction_clearance_file: Option<String>,
    restriction_clearance_key: Option<String>,
    sealed_lora_adapters: Option<Vec<String>>,
    lora_kms_url: Option<String>,
    lora_kms_ca_cert: Option<String>,
    lora_kms_pin_spki: Option<String>,
    probe_listen: Option<String>,
    client_ca_file: Option<String>,
    client_crl_file: Option<String>,
    restriction_snapshot_file: Option<String>,
    pq_tls_policy: Option<String>,
    hybrid_signing: Option<bool>,
    allow_plaintext: Option<bool>,
    max_request_bytes: Option<usize>,
    hpke_policy: Option<String>,
    shutdown_drain_secs: Option<u64>,
    upstream_health_grace_secs: Option<u64>,
    http2: Option<bool>,
    upstream_cb_failures: Option<u32>,
    upstream_cb_cooldown_secs: Option<u64>,
    tenant_rpm: Option<u32>,
    tenant_tpm: Option<u64>,
    tenant_max_concurrency: Option<usize>,
    listen: Option<String>,
    tls_cert: Option<String>,
    tls_key: Option<String>,
    backend: Option<String>,
    upstream_uds: Option<String>,
    upstream_loopback: Option<String>,
    allow_loopback_upstream: Option<bool>,
    model_id: Option<String>,
    weights_path: Option<String>,
    expected_weight_sha256: Option<String>,
    lora_adapters: Option<Vec<String>>,
    assurance_tier: Option<String>,
    require_fips: Option<bool>,
    enable_hpke: Option<bool>,
    require_hpke: Option<bool>,
    sealed_weights_archive: Option<String>,
    ram_weights_dir: Option<String>,
    weight_dek_file: Option<String>,
    weight_kms_url: Option<String>,
    weight_kms_ca_cert: Option<String>,
    weight_kms_pin_spki: Option<String>,
    oags_issuer_id: Option<String>,
    oags_issuer_pubkey: Option<String>,
    oags_issuer_keys_file: Option<String>,
    revoked_grants_file: Option<String>,
    fail_closed_on_reload_error: Option<bool>,
    max_concurrency: Option<usize>,
    receipt_log_dir: Option<String>,
    receipt_segment_max_bytes: Option<u64>,
    oips_export_url: Option<String>,
    oips_ca_cert: Option<String>,
    oips_pin_spki: Option<String>,
    oags_receipt_export_url: Option<String>,
    oags_receipt_ca_cert: Option<String>,
    oags_receipt_pin_spki: Option<String>,
    gpu_attest_socket: Option<String>,
    gpu_root_pem: Option<String>,
    amd_ark_pem: Option<String>,
    cpu_cert_chain_pem: Option<String>,
    intel_root_pem: Option<String>,
    crl_pem: Option<String>,
    intel_tcb_info_json: Option<String>,
    intel_qe_identity_json: Option<String>,
    intel_tcb_signing_chain_pem: Option<String>,
    policy_file: Option<String>,
    accept_unevaluated_revocation: Option<bool>,
    accept_unevaluated_tcb: Option<bool>,
    enable_embeddings: Option<bool>,
    metrics_token_file: Option<String>,
    spawn_bin: Option<String>,
    spawn_arg: Option<Vec<String>>,
    spawn_env: Option<Vec<String>>,
    spawn_ready_timeout_secs: Option<u64>,
}

fn invalid() -> clap::Error {
    clap::Error::raw(
        clap::error::ErrorKind::InvalidValue,
        "invalid or unreadable serve configuration",
    )
}

fn trusted_owner(owner: u32, effective_uid: u32) -> bool {
    owner == 0 || owner == effective_uid
}

fn load(path: &Path) -> Result<Settings, clap::Error> {
    use rustix::fs::{fstat, open, FileType, Mode, OFlags};
    let resolved = std::fs::canonicalize(path).map_err(|_| invalid())?;
    let fd = open(
        resolved,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|_| invalid())?;
    let stat = fstat(&fd).map_err(|_| invalid())?;
    if !FileType::from_raw_mode(stat.st_mode).is_file()
        || stat.st_mode & 0o022 != 0
        || !trusted_owner(stat.st_uid, rustix::process::geteuid().as_raw())
    {
        return Err(invalid());
    }
    let mut data = zeroize::Zeroizing::new(String::new());
    std::fs::File::from(fd)
        .take(LIMIT + 1)
        .read_to_string(&mut data)
        .map_err(|_| invalid())?;
    if data.len() > 256 * 1024 {
        return Err(invalid());
    }
    toml::from_str(&data).map_err(|_| invalid())
}

pub fn parse(mut args: Vec<OsString>) -> Result<Cli, clap::Error> {
    // Defer required options until the file has supplied its values.
    let cmd = Cli::command();
    let matches = cmd
        .clone()
        .ignore_errors(true)
        .try_get_matches_from(&args)?;
    let Some(serve) = matches.subcommand_matches("serve") else {
        return Cli::try_parse_from(args);
    };
    let Some(path) = serve.get_one::<PathBuf>("config") else {
        return Cli::try_parse_from(args);
    };
    let settings = toml::Table::try_from(load(path)?).map_err(|_| invalid())?;
    let schema = cmd.find_subcommand("serve").ok_or_else(invalid)?;
    for arg in schema.get_arguments() {
        let id = arg.get_id().as_str();
        if serve.value_source(id) == Some(ValueSource::CommandLine) {
            continue;
        }
        let Some(value) = settings.get(id) else {
            continue;
        };
        let flag = arg.get_long().ok_or_else(invalid)?;
        match value {
            toml::Value::Boolean(true) => args.push(format!("--{flag}").into()),
            toml::Value::Boolean(false) => {}
            toml::Value::String(v) => args.push(format!("--{flag}={v}").into()),
            toml::Value::Integer(v) => args.push(format!("--{flag}={v}").into()),
            toml::Value::Array(items) => {
                for item in items {
                    let v = item.as_str().ok_or_else(invalid)?;
                    args.push(format!("--{flag}={v}").into());
                }
            }
            _ => return Err(invalid()),
        }
    }
    // Keep configuration values out of diagnostics, even for parser errors.
    Cli::try_parse_from(args).map_err(|err| match err.kind() {
        clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => err,
        kind => clap::Error::raw(
            kind,
            format!("invalid serve options after configuration merge ({kind})"),
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Commands;
    type TestResult = Result<(), Box<dyn std::error::Error>>;
    #[test]
    fn config_accepts_only_root_or_effective_user() {
        assert!(trusted_owner(0, 501));
        assert!(trusted_owner(501, 501));
        assert!(!trusted_owner(502, 501));
        assert!(!trusted_owner(501, 0));
    }

    #[test]
    fn audit_config_permissions() -> TestResult {
        use std::os::unix::fs::PermissionsExt;
        let file = tempfile::NamedTempFile::new()?;
        for mode in [0o664, 0o646, 0o644, 0o600] {
            file.as_file()
                .set_permissions(std::fs::Permissions::from_mode(mode))?;
            assert_eq!(load(file.path()).is_ok(), mode & 0o022 == 0, "{mode:o}");
        }
        Ok(())
    }

    #[test]
    fn config_map_and_cli_precedence() -> TestResult {
        let dir = tempfile::tempdir()?;
        let version = dir.path().join("v1");
        std::fs::create_dir(&version)?;
        std::fs::write(
            version.join("serve.toml"),
            include_str!("../../../deploy/ballast.example.toml"),
        )?;
        std::os::unix::fs::symlink("v1", dir.path().join("..data"))?;
        let path = dir.path().join("serve.toml");
        std::os::unix::fs::symlink("..data/serve.toml", &path)?;
        let cli = parse(vec![
            "ballast".into(),
            "serve".into(),
            "--config".into(),
            path.clone().into(),
            "--tenant-rpm".into(),
            "0".into(),
        ])?;
        let Commands::Serve(args) = cli.command else {
            return Err("serve command".into());
        };
        assert_eq!(args.tenant_rpm, 0);
        assert_eq!(args.tenant_tpm, 60000);
        assert!(args.http2);
        assert_eq!(args.shutdown_drain_secs, 60);
        let cli = parse(vec![
            "ballast".into(),
            "serve".into(),
            "--http2=false".into(),
            "--config".into(),
            path.into(),
            "--enable-embeddings".into(),
        ])?;
        let Commands::Serve(args) = cli.command else {
            return Err("serve command".into());
        };
        assert!(!args.http2);
        assert!(args.enable_embeddings);
        Ok(())
    }
    #[test]
    fn rejects_unknown_nonregular_and_oversized() -> TestResult {
        let dir = tempfile::tempdir()?;
        assert!(load(dir.path()).is_err());
        let file = dir.path().join("serve.toml");
        for bad in ["unknown=1", "[tenant]\nunknown=1", "http2='yes'"] {
            std::fs::write(&file, bad)?;
            assert!(load(&file).is_err());
        }
        std::fs::write(&file, vec![b' '; 256 * 1024])?;
        load(&file)?;
        std::fs::write(&file, vec![b' '; 256 * 1024 + 1])?;
        assert!(load(&file).is_err());
        Ok(())
    }
}
