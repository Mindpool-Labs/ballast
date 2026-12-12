// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! OpenAI-compatible TLS 1.3 proxy perimeter with OAGS enforcement and content-free OIPS signals.
//!
//! The perimeter terminates TLS 1.3 and admits a request only with a valid `X-OAGS-Grant`.
//! It forwards a strictly allowlisted request to a local backend over a `0o600` Unix socket or
//! loopback TCP, and returns a sanitized response with a signed, hash-chained receipt.
//!
//! With `HpkeMode` enabled, the request and response bodies travel as RFC 9180 HPKE envelopes.
//! Chat, text completions, and embeddings share one admission path. Streams may be plaintext or
//! HPKE-encrypted SSE with a durable signed receipt.

mod apps;
mod chat;
mod circuit;
mod completions;
mod config;
mod embeddings;
mod envelope;
mod error;
pub mod export;
mod grant;
mod hpke_stream;
mod images;
mod json_guard;
pub mod kms;
mod ledger;
mod metrics;
mod ratelimit;
mod receipt;
pub mod reload;
mod replay;
mod responses;
mod restrictions;
mod route;
mod router;
mod server;
mod sse;
mod state;
mod stream;
mod trace;
mod upstream;

#[cfg(test)]
mod adversarial_tests;

pub use config::{HpkeMode, ProxyConfig, SealedLoraAdapter, WeightSource};
pub use error::ProxyError;
pub use export::{spawn_exporters, ExportHandles, SinkConfig};
pub use kms::KmsConfig;
pub use reload::{reload_from_disk, IssuerKeyring, PolicySnapshot, ReloadError, RevocationSet};
pub use router::build_router;
pub use server::serve_tls;
pub use sse::{clean_delta, has_tool_delta};
pub use state::{PendingProxyState, ProxyState};
pub use upstream::verify_upstream_model;
