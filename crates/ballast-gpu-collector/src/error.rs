// SPDX-License-Identifier: Apache-2.0

//! Fixed diagnostic codes for the GPU collector.
//!
//! Every variant carries only static text or static codes. No variant carries helper output,
//! parser messages, request bytes, or filesystem paths.

use ballast_core::schema::SchemaError;
use thiserror::Error;

/// Failure reported by the GPU collector library or binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CollectorError {
    /// The host is not Linux, so no hardware TEE can back the collector.
    #[error("hardware TEE unavailable")]
    HardwareTeeUnavailable,
    /// Another collector instance holds the socket directory lock or a live socket.
    #[error("collector already running")]
    AlreadyRunning,
    /// A configuration value failed validation. The code names the rule.
    #[error("invalid configuration: {0}")]
    Config(&'static str),
    /// A directory, lock, or socket failed a security check. The code names the check.
    #[error("insecure filesystem state: {0}")]
    Insecure(&'static str),
    /// The helper executable failed a pin or execution check. The code names the check.
    #[error("helper rejected: {0}")]
    Helper(&'static str),
    /// The helper did not finish before its deadline.
    #[error("helper timed out")]
    HelperTimeout,
    /// The helper exited with a non-zero status.
    #[error("helper exited with failure")]
    HelperFailed,
    /// The helper output failed parsing, size, or schema checks. The code names the stage.
    #[error("helper output invalid: {0}")]
    HelperOutput(&'static str),
    /// A client request frame failed framing or schema checks. The code names the stage.
    #[error("invalid request: {0}")]
    InvalidRequest(&'static str),
    /// The request deadline passed before the work finished.
    #[error("deadline exceeded")]
    DeadlineExceeded,
    /// A local I/O operation failed. The code names the operation.
    #[error("I/O failure: {0}")]
    Io(&'static str),
}

/// Maps a wire schema error to a fixed static code. The schema message text is never kept.
#[must_use]
pub const fn schema_code(err: &SchemaError) -> &'static str {
    match err {
        SchemaError::Json(_) => "json",
        SchemaError::DuplicateKey(_) => "duplicate_key",
        SchemaError::InvalidSchemaVersion { .. } => "schema_version",
        SchemaError::InvalidField { .. } => "invalid_field",
        SchemaError::IntegerOutOfRange { .. } => "integer_range",
    }
}
