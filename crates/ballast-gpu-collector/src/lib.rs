// SPDX-License-Identifier: Apache-2.0

//! Reference Linux GPU Confidential Computing attestation collector over `0o600` Unix domain sockets.
//!
//! The collector serves the `NvidiaCcSocketCollector` wire protocol from `ballast-attest`. It runs
//! one pinned helper per request and returns the helper's batch when it validates.

#![forbid(unsafe_code)]

pub mod error;
pub mod server;
pub mod transport;

pub use error::CollectorError;
pub use server::{serve_uds, serve_uds_with_shutdown, COLLECT_CONNECTION_DEADLINE};
pub use transport::{CommandBridgeTransport, GpuSpdmTransport};
