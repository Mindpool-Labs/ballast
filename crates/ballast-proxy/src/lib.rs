// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible TLS 1.3 proxy perimeter with OAGS enforcement and content-free OIPS signals.
//!
//! The perimeter terminates TLS 1.3 and admits a request only with a valid `X-OAGS-Grant`.
//! It forwards a strictly allowlisted request to a local backend over a `0o600` Unix socket or
//! loopback TCP, and returns a sanitized response with a signed, hash-chained receipt.

mod chat;
mod config;
mod error;
mod grant;
mod ledger;
mod receipt;
mod router;
mod server;
mod sse;
mod state;
mod upstream;

pub use config::ProxyConfig;
pub use error::ProxyError;
pub use router::build_router;
pub use server::serve_tls;
pub use state::ProxyState;
pub use upstream::verify_upstream_model;
