// SPDX-License-Identifier: Apache-2.0

//! Supervisor tests. A supervised child is this test binary, re-entered through the ignored
//! `mock_backend_child` test. That test serves `GET /v1/models` over a Unix socket or loopback TCP
//! and reproduces the failure modes the lifecycle must handle.

use super::*;
use crate::commands::{
    build_proxy_config, build_spawn_plan, sovereign_local_test_args, CliAssuranceTier, CliError,
    ServeArgs,
};
use clap::Parser;
use std::error::Error;
use std::net::{Ipv4Addr, TcpListener as StdTcpListener};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::net::UnixListener as StdUnixListener;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::mpsc;

type TestResult = Result<(), Box<dyn Error>>;

const MODEL: &str = "mock-model";

/// Serializes tests that fork a backend with tests that hold the upstream lock. A child that has
/// forked but not yet exec'd briefly holds every descriptor of its parent, including a `flock`.
static FORK_GUARD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Fixture {
    _dir: tempfile::TempDir,
    root: PathBuf,
    sock: PathBuf,
    weights: PathBuf,
}

fn fixture() -> Result<Fixture, Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let root = std::fs::canonicalize(dir.path())?;
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
    let run = root.join("run");
    std::fs::create_dir(&run)?;
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o700))?;
    let weights = root.join("weights");
    std::fs::create_dir(&weights)?;
    std::fs::write(weights.join("model.safetensors"), b"weights")?;
    Ok(Fixture {
        sock: run.join("b.sock"),
        _dir: dir,
        root,
        weights,
    })
}

fn free_addr() -> Result<SocketAddr, Box<dyn Error>> {
    let listener = StdTcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(listener.local_addr()?)
}

fn mock_pairs(mode: &str, extra: &[(&str, String)]) -> Vec<(String, String)> {
    let mut pairs = vec![
        ("MOCK_BACKEND_MODE".to_owned(), mode.to_owned()),
        ("MOCK_BACKEND_MODEL".to_owned(), MODEL.to_owned()),
    ];
    pairs.extend(
        extra
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone())),
    );
    pairs
}

fn mock_plan(
    pairs: &[(String, String)],
    ready_timeout: Duration,
) -> Result<SpawnPlan, Box<dyn Error>> {
    let bin = std::fs::canonicalize(std::env::current_exe()?)?;
    let args = [
        "--exact",
        "supervisor::tests::mock_backend_child",
        "--include-ignored",
        "--nocapture",
    ]
    .iter()
    .map(|arg| (*arg).to_owned())
    .collect();
    Ok(SpawnPlan {
        bin,
        args,
        env_names: pairs.iter().map(|(key, _)| key.clone()).collect(),
        ready_timeout,
    })
}

fn lookup_for(pairs: &[(String, String)]) -> impl Fn(&str) -> Option<OsString> + '_ {
    move |key: &str| {
        pairs
            .iter()
            .find(|(name, _)| name.as_str() == key)
            .map(|(_, value)| OsString::from(value.as_str()))
    }
}

async fn wait_for_listener(addr: SocketAddr) -> bool {
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .is_ok()
}

#[test]
fn placeholder_substitution_is_deterministic_and_fails_closed() -> TestResult {
    let weights = Path::new("/srv/weights");
    let uds = Path::new("/run/b/x.sock");
    let loopback: SocketAddr = "127.0.0.1:9000".parse()?;
    let templates = vec![
        "--socket={BALLAST_UPSTREAM_UDS}".to_owned(),
        "--addr={BALLAST_UPSTREAM_LOOPBACK}".to_owned(),
        "--weights={BALLAST_WEIGHTS_DIR}".to_owned(),
        "--literal={NOT_A_PLACEHOLDER}".to_owned(),
    ];
    let expanded = expand_args(&templates, Some(uds), Some(loopback), weights)?;
    assert_eq!(
        expanded,
        vec![
            "--socket=/run/b/x.sock",
            "--addr=127.0.0.1:9000",
            "--weights=/srv/weights",
            "--literal={NOT_A_PLACEHOLDER}",
        ]
    );
    assert_eq!(
        expand_args(&templates, Some(uds), Some(loopback), weights)?,
        expanded
    );
    assert!(matches!(
        expand_args(&templates, None, Some(loopback), weights),
        Err(SupervisorError::PlaceholderUnavailable)
    ));
    assert!(matches!(
        expand_args(&templates, Some(uds), None, weights),
        Err(SupervisorError::PlaceholderUnavailable)
    ));
    assert!(validate_placeholder_availability(&templates, true, false).is_err());
    assert!(validate_placeholder_availability(&templates, true, true).is_ok());
    Ok(())
}

#[test]
fn backend_environment_is_rebuilt_from_an_allowlist() {
    let parent = [
        ("HOME", "/home/op"),
        ("TMPDIR", "/tmp/op"),
        ("LANG", "C.UTF-8"),
        ("SECRET_TOKEN", "leak"),
        ("PATH", "/evil"),
        ("LD_PRELOAD", "/evil.so"),
        ("CUDA_VISIBLE_DEVICES", "0"),
    ];
    let lookup = |key: &str| {
        parent
            .iter()
            .find(|(name, _)| *name == key)
            .map(|(_, value)| OsString::from(*value))
    };
    let env = build_child_env(&["CUDA_VISIBLE_DEVICES".to_owned()], &lookup);
    let get = |key: &str| {
        env.iter()
            .find(|(name, _)| name.as_os_str() == OsStr::new(key))
            .map(|(_, value)| value.clone())
    };
    assert_eq!(get("PATH"), Some(OsString::from(TRUSTED_PATH)));
    assert_eq!(get("HOME"), Some(OsString::from("/home/op")));
    assert_eq!(get("TMPDIR"), Some(OsString::from("/tmp/op")));
    assert_eq!(get("LANG"), Some(OsString::from("C.UTF-8")));
    assert_eq!(get("CUDA_VISIBLE_DEVICES"), Some(OsString::from("0")));
    assert_eq!(get("SECRET_TOKEN"), None);
    assert_eq!(get("LD_PRELOAD"), None);
    assert_eq!(env.len(), 5);
}

#[test]
fn denied_spawn_env_names_are_rejected() {
    for name in [
        "PATH",
        "path",
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "BALLAST_KEY",
        "OAGS_TOKEN",
        "GCONV_PATH",
        "IFS",
        "ENV",
        "BASH_ENV",
    ] {
        assert!(
            matches!(validate_env_name(name), Err(SupervisorError::DeniedEnvName)),
            "{name} must be denied"
        );
    }
    assert!(validate_env_name("CUDA_VISIBLE_DEVICES").is_ok());
    assert!(matches!(
        validate_env_name("A=B"),
        Err(SupervisorError::InvalidEnvName)
    ));
    assert!(matches!(
        validate_env_name(""),
        Err(SupervisorError::InvalidEnvName)
    ));
}

#[test]
fn verify_executable_accepts_a_safe_binary_and_rejects_unsafe_forms() -> TestResult {
    let fx = fixture()?;
    let script = fx.root.join("backend.sh");
    std::fs::write(&script, "#!/bin/sh\nexit 0\n")?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))?;
    assert!(verify_executable(&script).is_ok());

    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o775))?;
    assert!(matches!(
        verify_executable(&script),
        Err(SupervisorError::InvalidExecutable)
    ));

    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o644))?;
    assert!(matches!(
        verify_executable(&script),
        Err(SupervisorError::InvalidExecutable)
    ));

    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))?;
    let link = fx.root.join("link.sh");
    symlink(&script, &link)?;
    assert!(
        verify_executable(&link).is_err(),
        "symlink leaf must be refused"
    );
    assert!(matches!(
        verify_executable(Path::new("backend.sh")),
        Err(SupervisorError::InvalidExecutable)
    ));

    std::fs::set_permissions(&fx.root, std::fs::Permissions::from_mode(0o770))?;
    let group_writable_parent = verify_executable(&script);
    std::fs::set_permissions(&fx.root, std::fs::Permissions::from_mode(0o700))?;
    assert!(matches!(
        group_writable_parent,
        Err(SupervisorError::InvalidExecutable)
    ));
    Ok(())
}

#[test]
fn verify_executable_refuses_a_fifo_leaf_without_blocking() -> TestResult {
    let fx = fixture()?;
    let fifo = fx.root.join("backend-fifo");
    let made = std::process::Command::new("mkfifo").arg(&fifo).status()?;
    assert!(made.success(), "mkfifo must create the test FIFO");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(verify_executable(&fifo).map(|_| ()));
    });
    // A FIFO with no writer blocks a plain open. The leaf open must return at once instead.
    let outcome = rx.recv_timeout(Duration::from_secs(10))?;
    assert!(matches!(outcome, Err(SupervisorError::InvalidExecutable)));
    Ok(())
}

#[test]
fn upstream_lock_file_with_foreign_mode_is_refused() -> TestResult {
    let fx = fixture()?;
    let lock = fx.root.join("run").join(LOCK_FILE_NAME);
    std::fs::write(&lock, b"")?;
    std::fs::set_permissions(&lock, std::fs::Permissions::from_mode(0o644))?;
    assert!(matches!(
        acquire_upstream_lock(&fx.sock),
        Err(SupervisorError::UnsafeLockFile)
    ));
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[test]
fn exec_program_refuses_a_binary_replaced_after_verification() -> TestResult {
    let fx = fixture()?;
    let script = fx.root.join("backend.sh");
    std::fs::write(&script, "#!/bin/sh\nexit 0\n")?;
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))?;
    let verified = verify_executable(&script)?;
    assert_eq!(exec_program(&verified, &script)?, script);

    let swapped = fx.root.join("swapped.sh");
    std::fs::write(&swapped, "#!/bin/sh\nexit 1\n")?;
    std::fs::set_permissions(&swapped, std::fs::Permissions::from_mode(0o755))?;
    std::fs::rename(&swapped, &script)?;
    assert!(matches!(
        exec_program(&verified, &script),
        Err(SupervisorError::InvalidExecutable)
    ));
    Ok(())
}

#[tokio::test]
async fn upstream_lock_is_exclusive_and_never_inherited() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let first = acquire_upstream_lock(&fx.sock)?;
    assert!(matches!(
        acquire_upstream_lock(&fx.sock),
        Err(SupervisorError::LockHeld)
    ));
    let flags = rustix::io::fcntl_getfd(&first)?;
    assert!(flags.contains(rustix::io::FdFlags::CLOEXEC));
    drop(first);
    let _again = acquire_upstream_lock(&fx.sock)?;
    Ok(())
}

#[tokio::test]
async fn stale_socket_is_removed_and_live_socket_is_refused() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    drop(StdUnixListener::bind(&fx.sock)?);
    clear_stale_socket(&fx.sock).await?;
    assert!(!fx.sock.exists());

    let live = StdUnixListener::bind(&fx.sock)?;
    assert!(matches!(
        clear_stale_socket(&fx.sock).await,
        Err(SupervisorError::LiveSocket)
    ));
    assert!(fx.sock.exists());
    drop(live);
    Ok(())
}

#[test]
fn spawn_flags_fail_closed_on_confidential_tiers() -> TestResult {
    let fx = fixture()?;
    for tier in [
        CliAssuranceTier::ConfidentialCpu,
        CliAssuranceTier::ConfidentialGpu,
    ] {
        let mut args = sovereign_local_test_args(
            free_addr()?,
            Some(fx.sock.clone()),
            None,
            fx.weights.clone(),
            MODEL,
        )?;
        args.assurance_tier = tier;
        args.spawn_bin = Some(PathBuf::from("/usr/bin/true"));
        assert!(matches!(
            build_spawn_plan(&args),
            Err(CliError::InvalidArgument(_))
        ));
        args.spawn_bin = None;
        args.spawn_env = vec!["CUDA_VISIBLE_DEVICES".to_owned()];
        assert!(matches!(
            build_spawn_plan(&args),
            Err(CliError::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn dependent_spawn_flags_require_spawn_bin() -> TestResult {
    let fx = fixture()?;
    let mut args = sovereign_local_test_args(
        free_addr()?,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    assert!(matches!(build_spawn_plan(&args), Ok(None)));
    args.spawn_arg = vec!["--x".to_owned()];
    assert!(matches!(
        build_spawn_plan(&args),
        Err(CliError::InvalidArgument(_))
    ));
    args.spawn_arg.clear();
    args.spawn_env = vec!["CUDA_VISIBLE_DEVICES".to_owned()];
    assert!(matches!(
        build_spawn_plan(&args),
        Err(CliError::InvalidArgument(_))
    ));
    args.spawn_env.clear();
    args.spawn_ready_timeout_secs = Some(5);
    assert!(matches!(
        build_spawn_plan(&args),
        Err(CliError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn spawn_plan_rejects_denied_env_and_missing_placeholder_endpoint() -> TestResult {
    let fx = fixture()?;
    let mut args = sovereign_local_test_args(
        free_addr()?,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    args.spawn_bin = Some(PathBuf::from("/usr/bin/true"));
    let plan = build_spawn_plan(&args)?.ok_or("plan expected")?;
    assert_eq!(
        plan.ready_timeout,
        Duration::from_secs(DEFAULT_READY_TIMEOUT_SECS)
    );

    args.spawn_env = vec!["LD_PRELOAD".to_owned()];
    assert!(matches!(
        build_spawn_plan(&args),
        Err(CliError::Supervisor(SupervisorError::DeniedEnvName))
    ));
    args.spawn_env.clear();

    args.upstream_uds = None;
    args.upstream_loopback = Some(free_addr()?);
    args.allow_loopback_upstream = true;
    args.spawn_arg = vec!["--sock={BALLAST_UPSTREAM_UDS}".to_owned()];
    assert!(matches!(
        build_spawn_plan(&args),
        Err(CliError::Supervisor(
            SupervisorError::PlaceholderUnavailable
        ))
    ));
    Ok(())
}

#[derive(Parser)]
struct ServeCli {
    #[command(flatten)]
    serve: ServeArgs,
}

fn parse_serve(extra: &[&str]) -> Result<ServeArgs, clap::Error> {
    let mut argv = vec![
        "ballast",
        "--listen",
        "127.0.0.1:8443",
        "--tls-cert",
        "cert.pem",
        "--tls-key",
        "key.pem",
        "--backend",
        "vllm",
        "--upstream-uds",
        "/run/b.sock",
        "--model-id",
        "m",
        "--oags-issuer-id",
        "issuer",
        "--oags-issuer-pubkey",
        "key",
    ];
    argv.extend_from_slice(extra);
    ServeCli::try_parse_from(argv).map(|cli| cli.serve)
}

#[test]
fn spawn_ready_timeout_is_range_checked_and_hyphen_args_pass_through() -> TestResult {
    assert!(parse_serve(&[
        "--spawn-bin",
        "/usr/bin/true",
        "--spawn-ready-timeout-secs",
        "0"
    ])
    .is_err());
    assert!(parse_serve(&[
        "--spawn-bin",
        "/usr/bin/true",
        "--spawn-ready-timeout-secs",
        "601"
    ])
    .is_err());
    assert_eq!(
        parse_serve(&[
            "--spawn-bin",
            "/usr/bin/true",
            "--spawn-ready-timeout-secs",
            "1"
        ])?
        .spawn_ready_timeout_secs,
        Some(1)
    );
    assert_eq!(
        parse_serve(&[
            "--spawn-bin",
            "/usr/bin/true",
            "--spawn-ready-timeout-secs",
            "600"
        ])?
        .spawn_ready_timeout_secs,
        Some(600)
    );
    let args = parse_serve(&["--spawn-bin", "/usr/bin/true", "--spawn-arg", "--port"])?;
    assert_eq!(args.spawn_arg, vec!["--port".to_owned()]);
    Ok(())
}

/// Runs the supervised lifecycle with a real child for the UDS endpoint.
#[tokio::test]
async fn uds_backend_serves_then_shuts_down_and_removes_socket() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pairs = mock_pairs(
        "serve",
        &[("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned())],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let driver = async {
        let serving = wait_for_listener(listen).await;
        let _ = tx.send(());
        serving
    };
    let (result, serving) = tokio::join!(
        run_supervised_serve(cfg, &plan, listen, &mut signals, &lookup),
        driver
    );
    assert!(serving, "proxy listener never came up");
    result?;
    assert!(!fx.sock.exists(), "upstream socket must be unlinked");
    Ok(())
}

#[tokio::test]
async fn loopback_backend_serves_then_shuts_down() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let backend = free_addr()?;
    let args = sovereign_local_test_args(listen, None, Some(backend), fx.weights.clone(), MODEL)?;
    let pairs = mock_pairs("serve", &[("MOCK_BACKEND_TCP", backend.to_string())]);
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let driver = async {
        let serving = wait_for_listener(listen).await;
        let _ = tx.send(());
        serving
    };
    let (result, serving) = tokio::join!(
        run_supervised_serve(cfg, &plan, listen, &mut signals, &lookup),
        driver
    );
    assert!(serving, "proxy listener never came up");
    result?;
    Ok(())
}

#[tokio::test]
async fn backend_exit_before_ready_fails_closed() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pid_file = fx.root.join("worker.pid");
    let pairs = mock_pairs(
        "exit-early",
        &[
            ("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned()),
            (
                "MOCK_BACKEND_PID_FILE",
                pid_file.to_string_lossy().into_owned(),
            ),
        ],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (_tx, rx) = mpsc::unbounded_channel::<()>();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let result = Box::pin(run_supervised_serve(
        cfg,
        &plan,
        listen,
        &mut signals,
        &lookup,
    ))
    .await;
    assert!(matches!(result, Err(SupervisorError::ExitedBeforeReady)));
    assert!(!fx.sock.exists());
    assert_worker_gone(&pid_file).await
}

#[tokio::test]
async fn ready_timeout_terminates_the_backend_group() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pid_file = fx.root.join("worker.pid");
    let pairs = mock_pairs(
        "never-ready",
        &[
            ("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned()),
            (
                "MOCK_BACKEND_PID_FILE",
                pid_file.to_string_lossy().into_owned(),
            ),
        ],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(3))?;
    let (_tx, rx) = mpsc::unbounded_channel::<()>();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let result = Box::pin(run_supervised_serve(
        cfg,
        &plan,
        listen,
        &mut signals,
        &lookup,
    ))
    .await;
    assert!(matches!(result, Err(SupervisorError::ReadyTimeout)));
    assert!(!fx.sock.exists());
    assert_worker_gone(&pid_file).await
}

#[tokio::test]
async fn sigint_during_readiness_wait_shuts_down_cleanly() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pairs = mock_pairs(
        "never-ready",
        &[("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned())],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let driver = async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let _ = tx.send(());
    };
    let (result, ()) = tokio::join!(
        run_supervised_serve(cfg, &plan, listen, &mut signals, &lookup),
        driver
    );
    result?;
    assert!(!fx.sock.exists());
    Ok(())
}

#[tokio::test]
async fn unexpected_backend_crash_while_serving_fails_closed() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pairs = mock_pairs(
        "crash-after-models",
        &[("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned())],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (_tx, rx) = mpsc::unbounded_channel::<()>();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let result = Box::pin(run_supervised_serve(
        cfg,
        &plan,
        listen,
        &mut signals,
        &lookup,
    ))
    .await;
    assert!(matches!(result, Err(SupervisorError::ExitedUnexpectedly)));
    assert!(!fx.sock.exists());
    Ok(())
}

#[tokio::test]
async fn orphaned_worker_is_reaped_with_the_backend_group() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pid_file = fx.root.join("worker.pid");
    let pairs = mock_pairs(
        "orphan",
        &[
            ("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned()),
            (
                "MOCK_BACKEND_PID_FILE",
                pid_file.to_string_lossy().into_owned(),
            ),
        ],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let driver = async {
        let serving = wait_for_listener(listen).await;
        let _ = tx.send(());
        serving
    };
    let (result, serving) = tokio::join!(
        run_supervised_serve(cfg, &plan, listen, &mut signals, &lookup),
        driver
    );
    assert!(serving, "proxy listener never came up");
    result?;
    assert_worker_gone(&pid_file).await
}

/// A shutdown request that arrives during a long backend startup must end the run cleanly.
/// The client stream is accepted before the request, so the stream closes on shutdown.
#[tokio::test]
async fn shutdown_cuts_an_open_client_stream() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pairs = mock_pairs(
        "serve",
        &[("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned())],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    let driver = async {
        if !wait_for_listener(listen).await {
            return None;
        }
        let Ok(mut held) = tokio::net::TcpStream::connect(listen).await else {
            return None;
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = tx.send(());
        let mut byte = [0_u8; 1];
        let read = tokio::time::timeout(Duration::from_secs(15), held.read(&mut byte)).await;
        // Either a clean end of stream or a reset counts as cut. A timeout does not.
        Some(matches!(read, Ok(Ok(0) | Err(_))))
    };
    let (result, cut) = tokio::join!(
        run_supervised_serve(cfg, &plan, listen, &mut signals, &lookup),
        driver
    );
    assert_eq!(cut, Some(true), "open client stream was not closed");
    result?;
    assert!(!fx.sock.exists(), "upstream socket must be unlinked");
    Ok(())
}

/// A shutdown request queued before startup must stop the run before any backend is spawned.
#[tokio::test]
async fn shutdown_queued_before_spawn_never_starts_the_backend() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let fx = fixture()?;
    let listen = free_addr()?;
    let args = sovereign_local_test_args(
        listen,
        Some(fx.sock.clone()),
        None,
        fx.weights.clone(),
        MODEL,
    )?;
    let pid_file = fx.root.join("worker.pid");
    let pairs = mock_pairs(
        "serve",
        &[
            ("MOCK_BACKEND_UDS", fx.sock.to_string_lossy().into_owned()),
            (
                "MOCK_BACKEND_PID_FILE",
                pid_file.to_string_lossy().into_owned(),
            ),
        ],
    );
    let plan = mock_plan(&pairs, Duration::from_secs(60))?;
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(())?;
    let mut signals = ShutdownSignals::Injected(rx);
    let cfg = build_proxy_config(&args)?;
    let lookup = lookup_for(&pairs);
    Box::pin(run_supervised_serve(
        cfg,
        &plan,
        listen,
        &mut signals,
        &lookup,
    ))
    .await?;
    assert!(
        !pid_file.exists(),
        "backend must not start after shutdown was requested"
    );
    assert!(!fx.sock.exists());
    Ok(())
}

/// A leader that is no longer this process's child makes `waitid` fail with `ECHILD`. Teardown must
/// return that error and send no signal, because the group id may belong to someone else now.
#[tokio::test]
async fn unreadable_leader_state_fails_closed_without_signalling() -> TestResult {
    let _fork_guard = FORK_GUARD.lock().await;
    let mut child = tokio::process::Command::new("/bin/sh")
        .args(["-c", "exit 0"])
        .spawn()?;
    let raw = i32::try_from(child.id().ok_or("child pid expected")?)?;
    child.wait().await?;
    let pgid = Pid::from_raw(raw).ok_or("pgid expected")?;
    let mut backend = Backend { child, pgid };
    assert!(matches!(
        backend.terminate(Duration::from_secs(1)).await,
        Err(SupervisorError::Sys(_))
    ));
    Ok(())
}

/// Delivers real `SIGINT` and `SIGTERM` to this process and checks the registered streams see them.
#[tokio::test]
async fn real_unix_signals_reach_the_shutdown_streams() -> TestResult {
    for signal_number in [Signal::TERM, Signal::INT] {
        let mut signals = ShutdownSignals::register()?;
        rustix::process::kill_process(rustix::process::getpid(), signal_number)?;
        tokio::time::timeout(Duration::from_secs(10), signals.recv()).await?;
    }
    Ok(())
}

/// Asserts that the worker the mock backend forked into its process group no longer exists.
async fn assert_worker_gone(pid_file: &Path) -> TestResult {
    let worker: i32 = std::fs::read_to_string(pid_file)?.trim().parse()?;
    let worker = Pid::from_raw(worker).ok_or("worker pid is invalid")?;
    let gone = tokio::time::timeout(Duration::from_secs(10), async {
        while rustix::process::test_kill_process(worker).is_ok() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .is_ok();
    assert!(gone, "orphaned worker survived process-group teardown");
    Ok(())
}

/// Mock backend entry point. Runs only when re-executed by a supervisor test.
#[test]
#[ignore = "mock backend entry point, run only as a supervised child by the supervisor tests"]
fn mock_backend_child() -> TestResult {
    let Some(mode) = std::env::var_os("MOCK_BACKEND_MODE") else {
        return Ok(());
    };
    let mode = mode.to_string_lossy().into_owned();
    if let Some(pid_path) = std::env::var_os("MOCK_BACKEND_PID_FILE") {
        let mut worker = std::process::Command::new("/bin/sleep")
            .arg("600")
            .spawn()?;
        std::fs::write(pid_path, worker.id().to_string())?;
        std::thread::spawn(move || {
            let _ = worker.wait();
        });
    }
    match mode.as_str() {
        "exit-early" => std::process::exit(3),
        "never-ready" => loop {
            std::thread::sleep(Duration::from_secs(60));
        },
        _ => {}
    }
    let model = std::env::var("MOCK_BACKEND_MODEL").unwrap_or_else(|_| MODEL.to_owned());
    let crash_after_models = mode == "crash-after-models";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(mock_serve(model, crash_after_models))
}

async fn mock_serve(model: String, crash_after_models: bool) -> TestResult {
    if let Some(path) = std::env::var_os("MOCK_BACKEND_UDS") {
        let listener = tokio::net::UnixListener::bind(path)?;
        loop {
            let (stream, _) = listener.accept().await?;
            tokio::spawn(handle_mock_connection(
                stream,
                model.clone(),
                crash_after_models,
            ));
        }
    }
    let addr: SocketAddr = std::env::var("MOCK_BACKEND_TCP")?.parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    loop {
        let (stream, _) = listener.accept().await?;
        tokio::spawn(handle_mock_connection(
            stream,
            model.clone(),
            crash_after_models,
        ));
    }
}

async fn handle_mock_connection<S>(mut stream: S, model: String, crash_after_models: bool)
where
    S: AsyncRead + AsyncWrite + Unpin + Send,
{
    let mut head: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(count) => count,
        };
        let Some(bytes) = chunk.get(..read) else {
            return;
        };
        head.extend_from_slice(bytes);
        if head.len() > 8192 {
            return;
        }
    }
    let models = head.starts_with(b"GET /v1/models ");
    let (status, body) = if models {
        (
            "200 OK",
            format!(r#"{{"object":"list","data":[{{"id":"{model}"}}]}}"#),
        )
    } else {
        ("404 Not Found", "{}".to_owned())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
    if models && crash_after_models {
        tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            std::process::exit(3);
        });
    }
}
