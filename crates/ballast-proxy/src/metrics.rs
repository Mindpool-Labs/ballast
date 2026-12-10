// SPDX-License-Identifier: Apache-2.0

//! Content-free lock-free operational metrics rendered in Prometheus text exposition format.
//!
//! No prompt content, response text, tenant identifier, grant identifier, or model weight path
//! ever appears in a metric name or label.

use crate::route::Route;
use ballast_core::schema::{assurance_tier_str, ReceiptOutcome};
use ballast_core::{AssuranceTier, BackendKind};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const fn backend_kind_str(backend: BackendKind) -> &'static str {
    match backend {
        BackendKind::Vllm => "vllm",
        BackendKind::Sglang => "sglang",
        BackendKind::Mlx => "mlx",
        BackendKind::LlamaCpp => "llama-cpp",
    }
}

/// Content-Type header for Prometheus text exposition format 0.0.4.
pub(crate) const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Lock-free per-boot operational counters.
#[derive(Debug, Default)]
pub(crate) struct ProxyMetrics {
    grants_rejected: AtomicU64,
    requests_chat_hpke: AtomicU64,
    requests_chat_plaintext: AtomicU64,
    requests_completions_hpke: AtomicU64,
    requests_completions_plaintext: AtomicU64,
    requests_embeddings_hpke: AtomicU64,
    requests_embeddings_plaintext: AtomicU64,
    requests_responses_hpke: AtomicU64,
    requests_responses_plaintext: AtomicU64,
    receipts_succeeded: AtomicU64,
    receipts_upstream_error: AtomicU64,
    receipts_client_aborted: AtomicU64,
    receipts_budget_exhausted: AtomicU64,
    receipts_usage_unknown: AtomicU64,
    receipts_failed: AtomicU64,
    tokens_prompt_total: AtomicU64,
    tokens_completion_total: AtomicU64,
    policy_generation: AtomicU64,
    admission_paused: AtomicU64,
    config_reloads_ok: AtomicU64,
    config_reloads_error: AtomicU64,
}

impl ProxyMetrics {
    pub(crate) fn inc_grant_rejected(&self) {
        self.grants_rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn inc_request(&self, route: Route, hpke: bool) {
        let counter = match (route, hpke) {
            (Route::Chat, true) => &self.requests_chat_hpke,
            (Route::Chat, false) => &self.requests_chat_plaintext,
            (Route::Completions, true) => &self.requests_completions_hpke,
            (Route::Completions, false) => &self.requests_completions_plaintext,
            (Route::Embeddings, true) => &self.requests_embeddings_hpke,
            (Route::Embeddings, false) => &self.requests_embeddings_plaintext,
            (Route::Responses, true) => &self.requests_responses_hpke,
            (Route::Responses, false) => &self.requests_responses_plaintext,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_receipt(
        &self,
        outcome: ReceiptOutcome,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
    ) {
        let counter = match outcome {
            ReceiptOutcome::Succeeded => &self.receipts_succeeded,
            ReceiptOutcome::UpstreamError => &self.receipts_upstream_error,
            ReceiptOutcome::ClientAborted => &self.receipts_client_aborted,
            ReceiptOutcome::BudgetExhausted => &self.receipts_budget_exhausted,
            ReceiptOutcome::UsageUnknown => &self.receipts_usage_unknown,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        if let Some(tokens) = prompt_tokens {
            self.tokens_prompt_total
                .fetch_add(tokens, Ordering::Relaxed);
        }
        if let Some(tokens) = completion_tokens {
            self.tokens_completion_total
                .fetch_add(tokens, Ordering::Relaxed);
        }
    }

    pub(crate) fn inc_receipt_failed(&self) {
        self.receipts_failed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_reload_ok(&self, generation: u64) {
        self.policy_generation.store(generation, Ordering::Release);
        self.admission_paused.store(0, Ordering::Release);
        self.config_reloads_ok.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_reload_error(&self, generation: u64, paused: bool) {
        self.policy_generation.store(generation, Ordering::Release);
        self.admission_paused
            .store(u64::from(paused), Ordering::Release);
        self.config_reloads_error.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_reload_error_poisoned(&self) {
        self.admission_paused.store(1, Ordering::Release);
        self.config_reloads_error.fetch_add(1, Ordering::Relaxed);
    }

    /// Renders all counters and gauges in Prometheus text exposition format 0.0.4.
    #[must_use]
    pub(crate) fn render_prometheus(
        &self,
        assurance_tier: AssuranceTier,
        backend: BackendKind,
        fips_mode: bool,
        inflight: usize,
        max_concurrency: usize,
    ) -> String {
        let mut out = String::with_capacity(1536);
        self.write_posture_and_load(
            &mut out,
            assurance_tier,
            backend,
            fips_mode,
            inflight,
            max_concurrency,
        );
        self.write_request_and_receipt_counters(&mut out);
        out
    }

    fn write_posture_and_load(
        &self,
        out: &mut String,
        assurance_tier: AssuranceTier,
        backend: BackendKind,
        fips_mode: bool,
        inflight: usize,
        max_concurrency: usize,
    ) {
        let tier = assurance_tier_str(assurance_tier);
        let backend_name = backend_kind_str(backend);
        let fips = if fips_mode { "true" } else { "false" };
        let _ = writeln!(
            out,
            "# HELP ballast_info Static boot posture of this Ballast instance."
        );
        let _ = writeln!(out, "# TYPE ballast_info gauge");
        let _ = writeln!(
            out,
            "ballast_info{{assurance_tier=\"{tier}\",backend=\"{backend_name}\",fips_mode=\"{fips}\"}} 1"
        );
        let _ = writeln!(
            out,
            "# HELP ballast_inflight_requests Current in-flight inference requests."
        );
        let _ = writeln!(out, "# TYPE ballast_inflight_requests gauge");
        let _ = writeln!(out, "ballast_inflight_requests {inflight}");
        let _ = writeln!(
            out,
            "# HELP ballast_max_concurrency Configured maximum concurrent inference requests."
        );
        let _ = writeln!(out, "# TYPE ballast_max_concurrency gauge");
        let _ = writeln!(out, "ballast_max_concurrency {max_concurrency}");
        let _ = writeln!(out, "# HELP ballast_grants_rejected_total Total OAGS grant authentication or authorization rejections.");
        let _ = writeln!(out, "# TYPE ballast_grants_rejected_total counter");
        let _ = writeln!(
            out,
            "ballast_grants_rejected_total {}",
            self.grants_rejected.load(Ordering::Relaxed)
        );
    }

    fn write_request_and_receipt_counters(&self, out: &mut String) {
        let _ = writeln!(out, "# HELP ballast_requests_total Total admitted inference requests by route and transport body mode.");
        let _ = writeln!(out, "# TYPE ballast_requests_total counter");
        for (route, mode, counter) in [
            ("chat", "hpke", &self.requests_chat_hpke),
            ("chat", "plaintext", &self.requests_chat_plaintext),
            ("completions", "hpke", &self.requests_completions_hpke),
            (
                "completions",
                "plaintext",
                &self.requests_completions_plaintext,
            ),
            ("embeddings", "hpke", &self.requests_embeddings_hpke),
            (
                "embeddings",
                "plaintext",
                &self.requests_embeddings_plaintext,
            ),
            ("responses", "hpke", &self.requests_responses_hpke),
            ("responses", "plaintext", &self.requests_responses_plaintext),
        ] {
            let _ = writeln!(
                out,
                "ballast_requests_total{{route=\"{route}\",mode=\"{mode}\"}} {}",
                counter.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(out, "# HELP ballast_receipts_issued_total Total signed OAGS inference receipts issued by outcome.");
        let _ = writeln!(out, "# TYPE ballast_receipts_issued_total counter");
        for (outcome, counter) in [
            ("succeeded", &self.receipts_succeeded),
            ("upstream_error", &self.receipts_upstream_error),
            ("client_aborted", &self.receipts_client_aborted),
            ("budget_exhausted", &self.receipts_budget_exhausted),
            ("usage_unknown", &self.receipts_usage_unknown),
        ] {
            let _ = writeln!(
                out,
                "ballast_receipts_issued_total{{outcome=\"{outcome}\"}} {}",
                counter.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(out, "# HELP ballast_receipts_failed_total Total receipt signing or durable ledger write failures.");
        let _ = writeln!(out, "# TYPE ballast_receipts_failed_total counter");
        let _ = writeln!(
            out,
            "ballast_receipts_failed_total {}",
            self.receipts_failed.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP ballast_tokens_prompt_total Aggregate prompt tokens recorded on issued receipts.");
        let _ = writeln!(out, "# TYPE ballast_tokens_prompt_total counter");
        let _ = writeln!(
            out,
            "ballast_tokens_prompt_total {}",
            self.tokens_prompt_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP ballast_tokens_completion_total Aggregate completion tokens recorded on issued receipts.");
        let _ = writeln!(out, "# TYPE ballast_tokens_completion_total counter");
        let _ = writeln!(
            out,
            "ballast_tokens_completion_total {}",
            self.tokens_completion_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP ballast_policy_generation Current active policy generation counter."
        );
        let _ = writeln!(out, "# TYPE ballast_policy_generation gauge");
        let _ = writeln!(
            out,
            "ballast_policy_generation {}",
            self.policy_generation.load(Ordering::Acquire)
        );
        let _ = writeln!(
            out,
            "# HELP ballast_admission_paused Whether new OAGS grant admissions are paused fail-closed (1 = paused, 0 = active)."
        );
        let _ = writeln!(out, "# TYPE ballast_admission_paused gauge");
        let _ = writeln!(
            out,
            "ballast_admission_paused {}",
            self.admission_paused.load(Ordering::Acquire)
        );
        let _ = writeln!(
            out,
            "# HELP ballast_config_reloads_total Total configuration reload attempts by outcome."
        );
        let _ = writeln!(out, "# TYPE ballast_config_reloads_total counter");
        let _ = writeln!(
            out,
            "ballast_config_reloads_total{{result=\"ok\"}} {}",
            self.config_reloads_ok.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "ballast_config_reloads_total{{result=\"error\"}} {}",
            self.config_reloads_error.load(Ordering::Relaxed)
        );
    }
}
