// SPDX-License-Identifier: Apache-2.0

//! Content-free operational metrics rendered in Prometheus text exposition format.
//!
//! No prompt content, response text, tenant identifier, grant identifier, or model weight path
//! ever appears in a metric name or label.

use crate::route::Route;
use ballast_core::schema::{assurance_tier_str, ReceiptOutcome};
use ballast_core::{AssuranceTier, BackendKind};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const HISTOGRAM_BUCKET_COUNT: usize = 14;

/// Fixed latency histogram upper bounds in `(microseconds, Prometheus le label)` pairs.
const HISTOGRAM_BUCKETS: [(u64, &str); HISTOGRAM_BUCKET_COUNT] = [
    (10_000, "0.01"),
    (25_000, "0.025"),
    (50_000, "0.05"),
    (100_000, "0.1"),
    (250_000, "0.25"),
    (500_000, "0.5"),
    (1_000_000, "1"),
    (2_500_000, "2.5"),
    (5_000_000, "5"),
    (10_000_000, "10"),
    (30_000_000, "30"),
    (60_000_000, "60"),
    (120_000_000, "120"),
    (300_000_000, "300"),
];

const fn route_str(route: Route) -> &'static str {
    match route {
        Route::Chat => "chat",
        Route::Completions => "completions",
        Route::Embeddings => "embeddings",
        Route::Responses => "responses",
        Route::Messages => "messages",
        Route::Rerank => "rerank",
    }
}

const fn transport_str(hpke: bool) -> &'static str {
    if hpke {
        "hpke"
    } else {
        "plaintext"
    }
}

#[derive(Debug, Default)]
struct LatencyHistogram {
    buckets: [AtomicU64; HISTOGRAM_BUCKET_COUNT],
    inf_count: AtomicU64,
    sum_micros: AtomicU64,
}

fn saturating_fetch_add(atom: &AtomicU64, delta: u64) {
    let mut current = atom.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_add(delta);
        match atom.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

impl LatencyHistogram {
    fn observe(&self, duration: Duration) {
        let micros = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        saturating_fetch_add(&self.sum_micros, micros);
        for (bucket, (bound_micros, _)) in self.buckets.iter().zip(HISTOGRAM_BUCKETS.iter()) {
            if duration <= Duration::from_micros(*bound_micros) {
                saturating_fetch_add(bucket, 1);
            }
        }
        saturating_fetch_add(&self.inf_count, 1);
    }

    fn write_prometheus(&self, out: &mut String, metric_name: &str, route: Route, hpke: bool) {
        let route_label = route_str(route);
        let transport_label = transport_str(hpke);
        let inf_snapshot = self.inf_count.load(Ordering::Relaxed);
        let sum_micros = self.sum_micros.load(Ordering::Relaxed);

        let mut prev = 0_u64;
        for (bucket, (_, le)) in self.buckets.iter().zip(HISTOGRAM_BUCKETS.iter()) {
            // Read each finite bucket once and clamp monotonically into [prev, inf_snapshot]
            // so cumulative le monotonicity and bucket[+Inf] == _count hold under concurrency.
            let count = bucket.load(Ordering::Relaxed).max(prev).min(inf_snapshot);
            prev = count;
            let _ = writeln!(
                out,
                "{metric_name}_bucket{{route=\"{route_label}\",transport=\"{transport_label}\",le=\"{le}\"}} {count}"
            );
        }
        let _ = writeln!(
            out,
            "{metric_name}_bucket{{route=\"{route_label}\",transport=\"{transport_label}\",le=\"+Inf\"}} {inf_snapshot}"
        );
        let whole_secs = sum_micros.checked_div(1_000_000).unwrap_or(0);
        let rem_micros = sum_micros.checked_rem(1_000_000).unwrap_or(0);
        let _ = writeln!(
            out,
            "{metric_name}_sum{{route=\"{route_label}\",transport=\"{transport_label}\"}} {whole_secs}.{rem_micros:06}"
        );
        let _ = writeln!(
            out,
            "{metric_name}_count{{route=\"{route_label}\",transport=\"{transport_label}\"}} {inf_snapshot}"
        );
    }
}

#[derive(Debug, Default)]
struct RouteTransportHistograms {
    chat_hpke: LatencyHistogram,
    chat_plaintext: LatencyHistogram,
    completions_hpke: LatencyHistogram,
    completions_plaintext: LatencyHistogram,
    embeddings_hpke: LatencyHistogram,
    embeddings_plaintext: LatencyHistogram,
    responses_hpke: LatencyHistogram,
    messages_hpke: LatencyHistogram,
    rerank_hpke: LatencyHistogram,
    responses_plaintext: LatencyHistogram,
    messages_plaintext: LatencyHistogram,
    rerank_plaintext: LatencyHistogram,
}

impl RouteTransportHistograms {
    const fn get(&self, route: Route, hpke: bool) -> &LatencyHistogram {
        match (route, hpke) {
            (Route::Chat, true) => &self.chat_hpke,
            (Route::Chat, false) => &self.chat_plaintext,
            (Route::Completions, true) => &self.completions_hpke,
            (Route::Completions, false) => &self.completions_plaintext,
            (Route::Embeddings, true) => &self.embeddings_hpke,
            (Route::Embeddings, false) => &self.embeddings_plaintext,
            (Route::Responses, true) => &self.responses_hpke,
            (Route::Messages, true) => &self.messages_hpke,
            (Route::Rerank, true) => &self.rerank_hpke,
            (Route::Responses, false) => &self.responses_plaintext,
            (Route::Messages, false) => &self.messages_plaintext,
            (Route::Rerank, false) => &self.rerank_plaintext,
        }
    }

    fn write_prometheus(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "# HELP ballast_request_duration_seconds End-to-end inference request latency in seconds by route and transport."
        );
        let _ = writeln!(out, "# TYPE ballast_request_duration_seconds histogram");
        for (route, hpke) in [
            (Route::Chat, true),
            (Route::Chat, false),
            (Route::Completions, true),
            (Route::Completions, false),
            (Route::Embeddings, true),
            (Route::Embeddings, false),
            (Route::Responses, true),
            (Route::Messages, true),
            (Route::Rerank, true),
            (Route::Responses, false),
            (Route::Messages, false),
            (Route::Rerank, false),
        ] {
            self.get(route, hpke).write_prometheus(
                out,
                "ballast_request_duration_seconds",
                route,
                hpke,
            );
        }
    }
}

#[derive(Debug, Default)]
struct StreamingHistograms {
    chat_hpke: LatencyHistogram,
    chat_plaintext: LatencyHistogram,
    completions_hpke: LatencyHistogram,
    completions_plaintext: LatencyHistogram,
    responses_hpke: LatencyHistogram,
    messages_hpke: LatencyHistogram,
    responses_plaintext: LatencyHistogram,
    messages_plaintext: LatencyHistogram,
}

impl StreamingHistograms {
    const fn get(&self, route: Route, hpke: bool) -> Option<&LatencyHistogram> {
        match (route, hpke) {
            (Route::Chat, true) => Some(&self.chat_hpke),
            (Route::Chat, false) => Some(&self.chat_plaintext),
            (Route::Completions, true) => Some(&self.completions_hpke),
            (Route::Completions, false) => Some(&self.completions_plaintext),
            (Route::Responses, true) => Some(&self.responses_hpke),
            (Route::Messages, true) => Some(&self.messages_hpke),
            (Route::Responses, false) => Some(&self.responses_plaintext),
            (Route::Messages, false) => Some(&self.messages_plaintext),
            (Route::Embeddings | Route::Rerank, _) => None,
        }
    }

    fn write_prometheus(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "# HELP ballast_ttft_seconds Time to first sanitized SSE application frame in seconds by route and transport."
        );
        let _ = writeln!(out, "# TYPE ballast_ttft_seconds histogram");
        for (route, hpke) in [
            (Route::Chat, true),
            (Route::Chat, false),
            (Route::Completions, true),
            (Route::Completions, false),
            (Route::Responses, true),
            (Route::Messages, true),
            (Route::Responses, false),
            (Route::Messages, false),
        ] {
            if let Some(hist) = self.get(route, hpke) {
                hist.write_prometheus(out, "ballast_ttft_seconds", route, hpke);
            }
        }
    }
}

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
    pub progressive: AtomicU64,
    pub images: AtomicU64,
    pub xwing: AtomicU64,
    pub kem: AtomicU64,
    pub tls_hybrid: AtomicU64,
    pub tls_l5: AtomicU64,
    rejected: AtomicU64,
    grants_rejected: AtomicU64,
    requests_chat_hpke: AtomicU64,
    requests_chat_plaintext: AtomicU64,
    requests_completions_hpke: AtomicU64,
    requests_completions_plaintext: AtomicU64,
    requests_embeddings_hpke: AtomicU64,
    requests_embeddings_plaintext: AtomicU64,
    requests_responses_hpke: AtomicU64,
    requests_messages_hpke: AtomicU64,
    requests_rerank_hpke: AtomicU64,
    requests_responses_plaintext: AtomicU64,
    requests_messages_plaintext: AtomicU64,
    requests_rerank_plaintext: AtomicU64,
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
    request_duration: RouteTransportHistograms,
    ttft: StreamingHistograms,
}

impl ProxyMetrics {
    pub fn reject_limit(&self) {
        saturating_fetch_add(&self.rejected, 1);
    }
    pub fn write_limits(&self, out: &mut String, circuit: &crate::circuit::Circuit) {
        let (phase, trips) = circuit.snapshot();
        let _ = writeln!(
            out,
            "# TYPE ballast_upstream_circuit_state gauge\nballast_upstream_circuit_state {}",
            phase as u8
        );
        let _ = writeln!(out, "# TYPE ballast_upstream_circuit_trips_total counter");
        let _ = writeln!(out, "ballast_upstream_circuit_trips_total {trips}");
        let _ = writeln!(out, "# TYPE ballast_rate_limit_rejected_total counter");
        let _ = writeln!(
            out,
            "ballast_rate_limit_rejected_total {}",
            self.rejected.load(Ordering::Relaxed)
        );
    }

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
            (Route::Messages, true) => &self.requests_messages_hpke,
            (Route::Rerank, true) => &self.requests_rerank_hpke,
            (Route::Responses, false) => &self.requests_responses_plaintext,
            (Route::Messages, false) => &self.requests_messages_plaintext,
            (Route::Rerank, false) => &self.requests_rerank_plaintext,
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

    /// Records end-to-end request duration for `(route, hpke)`.
    pub(crate) fn observe_request_duration(&self, route: Route, hpke: bool, duration: Duration) {
        self.request_duration.get(route, hpke).observe(duration);
    }

    /// Records time-to-first-token (first sanitized SSE application frame) for streaming `(route, hpke)`.
    pub(crate) fn observe_ttft(&self, route: Route, hpke: bool, duration: Duration) {
        if let Some(hist) = self.ttft.get(route, hpke) {
            hist.observe(duration);
        }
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
        let mut out = String::with_capacity(16384);
        self.write_posture_and_load(
            &mut out,
            assurance_tier,
            backend,
            fips_mode,
            inflight,
            max_concurrency,
        );
        self.write_request_and_receipt_counters(&mut out);
        for name in [
            "ballast_progressive_stream_requests_total",
            "ballast_multimodal_requests_total",
            "ballast_pq_hpke_requests_total",
            "ballast_pq_tls_handshakes_total",
        ] {
            let _ = writeln!(out, "# TYPE {name} counter");
        }
        for (name, counter) in [
            (
                "ballast_progressive_stream_requests_total",
                &self.progressive,
            ),
            ("ballast_multimodal_requests_total", &self.images),
            (
                "ballast_pq_hpke_requests_total{suite=\"xwing-mlkem768-x25519\"}",
                &self.xwing,
            ),
            (
                "ballast_pq_hpke_requests_total{suite=\"ml-kem-1024\"}",
                &self.kem,
            ),
            (
                "ballast_pq_tls_handshakes_total{group=\"X25519MLKEM768\"}",
                &self.tls_hybrid,
            ),
            (
                "ballast_pq_tls_handshakes_total{group=\"MLKEM1024\"}",
                &self.tls_l5,
            ),
        ] {
            let _ = writeln!(out, "{name} {}", counter.load(Ordering::Relaxed));
        }
        self.write_latency_histograms(&mut out);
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
            ("messages", "hpke", &self.requests_messages_hpke),
            ("rerank", "hpke", &self.requests_rerank_hpke),
            ("responses", "plaintext", &self.requests_responses_plaintext),
            ("messages", "plaintext", &self.requests_messages_plaintext),
            ("rerank", "plaintext", &self.requests_rerank_plaintext),
        ] {
            let _ = writeln!(
                out,
                "ballast_requests_total{{route=\"{route}\",mode=\"{mode}\"}} {}",
                counter.load(Ordering::Relaxed)
            );
        }
        self.write_receipts(out);
    }
    fn write_receipts(&self, out: &mut String) {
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

    fn write_latency_histograms(&self, out: &mut String) {
        self.request_duration.write_prometheus(out);
        self.ttft.write_prometheus(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::sync::Arc;
    use std::thread;

    type TestResult = Result<(), Box<dyn Error>>;

    struct ParsedSeries {
        buckets: Vec<(String, u64)>,
        sum: String,
        count: u64,
    }

    fn parse_series(
        text: &str,
        metric: &str,
        route: &str,
        transport: &str,
    ) -> Result<ParsedSeries, String> {
        let label_prefix = format!("route=\"{route}\",transport=\"{transport}\"");
        let bucket_prefix = format!("{metric}_bucket{{{label_prefix},le=\"");
        let sum_prefix = format!("{metric}_sum{{{label_prefix}}} ");
        let count_prefix = format!("{metric}_count{{{label_prefix}}} ");

        let mut buckets = Vec::new();
        let mut sum = None;
        let mut count = None;

        for line in text.lines() {
            if let Some(rest) = line.strip_prefix(&bucket_prefix) {
                let (le, val_str) = rest
                    .split_once("\"} ")
                    .ok_or_else(|| format!("malformed bucket line: {line}"))?;
                let val: u64 = val_str
                    .parse()
                    .map_err(|err| format!("invalid bucket count {val_str}: {err}"))?;
                buckets.push((le.to_string(), val));
            } else if let Some(val_str) = line.strip_prefix(&sum_prefix) {
                sum = Some(val_str.to_string());
            } else if let Some(val_str) = line.strip_prefix(&count_prefix) {
                let parsed: u64 = val_str
                    .parse()
                    .map_err(|err| format!("invalid count {val_str}: {err}"))?;
                count = Some(parsed);
            }
        }

        let sum = sum.ok_or_else(|| format!("missing _sum for {metric} {label_prefix}"))?;
        let count = count.ok_or_else(|| format!("missing _count for {metric} {label_prefix}"))?;
        Ok(ParsedSeries {
            buckets,
            sum,
            count,
        })
    }

    fn assert_histogram_invariants(series: &ParsedSeries) -> Result<(), String> {
        let expected_les = [
            "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60",
            "120", "300", "+Inf",
        ];
        if series.buckets.len() != expected_les.len() {
            return Err(format!(
                "expected {} buckets, got {}",
                expected_les.len(),
                series.buckets.len()
            ));
        }
        let mut prev = 0_u64;
        for ((le, val), expected_le) in series.buckets.iter().zip(expected_les.iter()) {
            if le != expected_le {
                return Err(format!("expected le={expected_le}, got le={le}"));
            }
            if *val < prev {
                return Err(format!("non-monotonic bucket at le={le}: {val} < {prev}"));
            }
            prev = *val;
        }
        let inf = series
            .buckets
            .last()
            .map(|(_, v)| *v)
            .ok_or_else(|| "missing +Inf bucket".to_string())?;
        if inf != series.count {
            return Err(format!("le=\"+Inf\" ({inf}) != _count ({})", series.count));
        }
        Ok(())
    }

    #[test]
    fn histograms_render_all_routes_with_exact_buckets_and_sum() -> TestResult {
        let metrics = ProxyMetrics::default();

        // Exact 10ms boundary, sub-ms, 20ms, 300s boundary, and >300s overflow.
        metrics.observe_request_duration(Route::Chat, true, Duration::from_micros(500));
        metrics.observe_request_duration(Route::Chat, true, Duration::from_millis(10));
        metrics.observe_request_duration(Route::Chat, true, Duration::from_nanos(10_000_500));
        metrics.observe_request_duration(Route::Chat, true, Duration::from_secs(300));
        metrics.observe_request_duration(Route::Chat, true, Duration::from_secs(450));

        // Streaming TTFT on Responses plaintext, plus no-op on Embeddings.
        metrics.observe_ttft(Route::Responses, false, Duration::from_millis(42));
        metrics.observe_ttft(Route::Embeddings, true, Duration::from_millis(5));

        let rendered = metrics.render_prometheus(
            AssuranceTier::SovereignLocal,
            BackendKind::Vllm,
            false,
            1,
            8,
        );

        assert!(rendered.contains("# TYPE ballast_request_duration_seconds histogram"));
        assert!(rendered.contains("# TYPE ballast_ttft_seconds histogram"));
        assert!(!rendered.contains("ballast_ttft_seconds_bucket{route=\"embeddings\""));

        let chat_hpke = parse_series(
            &rendered,
            "ballast_request_duration_seconds",
            "chat",
            "hpke",
        )?;
        assert_histogram_invariants(&chat_hpke)?;
        assert_eq!(chat_hpke.count, 5);
        // 0.0005 + 0.010 + 0.0100005 (truncated to 0.010000 micros) + 300 + 450 = 750.020500s
        assert_eq!(chat_hpke.sum, "750.020500");
        assert_eq!(
            chat_hpke.buckets,
            vec![
                ("0.01".to_string(), 2),
                ("0.025".to_string(), 3),
                ("0.05".to_string(), 3),
                ("0.1".to_string(), 3),
                ("0.25".to_string(), 3),
                ("0.5".to_string(), 3),
                ("1".to_string(), 3),
                ("2.5".to_string(), 3),
                ("5".to_string(), 3),
                ("10".to_string(), 3),
                ("30".to_string(), 3),
                ("60".to_string(), 3),
                ("120".to_string(), 3),
                ("300".to_string(), 4),
                ("+Inf".to_string(), 5),
            ]
        );

        let resp_ttft = parse_series(&rendered, "ballast_ttft_seconds", "responses", "plaintext")?;
        assert_histogram_invariants(&resp_ttft)?;
        assert_eq!(resp_ttft.count, 1);
        assert_eq!(resp_ttft.sum, "0.042000");

        for (route, transport) in [
            ("chat", "hpke"),
            ("chat", "plaintext"),
            ("completions", "hpke"),
            ("completions", "plaintext"),
            ("embeddings", "hpke"),
            ("embeddings", "plaintext"),
            ("responses", "hpke"),
            ("responses", "plaintext"),
        ] {
            let s = parse_series(
                &rendered,
                "ballast_request_duration_seconds",
                route,
                transport,
            )?;
            assert_histogram_invariants(&s)?;
        }
        for (route, transport) in [
            ("chat", "hpke"),
            ("chat", "plaintext"),
            ("completions", "hpke"),
            ("completions", "plaintext"),
            ("responses", "hpke"),
            ("responses", "plaintext"),
        ] {
            let s = parse_series(&rendered, "ballast_ttft_seconds", route, transport)?;
            assert_histogram_invariants(&s)?;
        }

        // Canary check: zero tenant, model, prompt, or path strings in Prometheus output.
        for forbidden in [
            "tenant-secret",
            "model_id",
            "test-model",
            "/v1/",
            "lora_",
            "/weights/",
            "bearer",
        ] {
            assert!(
                !rendered.to_lowercase().contains(forbidden),
                "unexpected canary substring {forbidden} in /metrics output"
            );
        }
        Ok(())
    }

    #[test]
    fn concurrent_observers_and_readers_preserve_monotonicity_and_totals() -> TestResult {
        let metrics = Arc::new(ProxyMetrics::default());
        let writer_count = 6_u64;
        let samples_per_writer = 200_u64;

        let mut handles = Vec::new();
        for w in 0..writer_count {
            let m = Arc::clone(&metrics);
            handles.push(thread::spawn(move || {
                for i in 0..samples_per_writer {
                    let ms = i.saturating_mul(2).saturating_add(w).saturating_add(1);
                    m.observe_request_duration(
                        Route::Completions,
                        false,
                        Duration::from_millis(ms),
                    );
                    m.observe_ttft(Route::Completions, false, Duration::from_millis(ms));
                }
            }));
        }

        for _ in 0..2_usize {
            let m = Arc::clone(&metrics);
            handles.push(thread::spawn(move || {
                for _ in 0..100_usize {
                    let rendered = m.render_prometheus(
                        AssuranceTier::ConfidentialGpu,
                        BackendKind::Sglang,
                        true,
                        2,
                        16,
                    );
                    if let Ok(dur) = parse_series(
                        &rendered,
                        "ballast_request_duration_seconds",
                        "completions",
                        "plaintext",
                    ) {
                        assert_eq!(assert_histogram_invariants(&dur), Ok(()));
                    }
                    if let Ok(ttft) = parse_series(
                        &rendered,
                        "ballast_ttft_seconds",
                        "completions",
                        "plaintext",
                    ) {
                        assert_eq!(assert_histogram_invariants(&ttft), Ok(()));
                    }
                }
            }));
        }

        for handle in handles {
            handle
                .join()
                .map_err(|_| "worker thread panicked during concurrent histogram test")?;
        }

        let final_render = metrics.render_prometheus(
            AssuranceTier::ConfidentialGpu,
            BackendKind::Sglang,
            true,
            0,
            16,
        );
        let dur = parse_series(
            &final_render,
            "ballast_request_duration_seconds",
            "completions",
            "plaintext",
        )?;
        assert_histogram_invariants(&dur)?;
        let expected_count = writer_count.saturating_mul(samples_per_writer);
        assert_eq!(dur.count, expected_count);

        let ttft = parse_series(
            &final_render,
            "ballast_ttft_seconds",
            "completions",
            "plaintext",
        )?;
        assert_histogram_invariants(&ttft)?;
        assert_eq!(ttft.count, expected_count);

        // Compute exact expected sum in microseconds.
        let mut expected_micros = 0_u64;
        for w in 0..writer_count {
            for i in 0..samples_per_writer {
                let ms = i.saturating_mul(2).saturating_add(w).saturating_add(1);
                expected_micros = expected_micros.saturating_add(ms.saturating_mul(1000));
            }
        }
        let expected_sum = format!(
            "{}.{:06}",
            expected_micros.checked_div(1_000_000).unwrap_or(0),
            expected_micros.checked_rem(1_000_000).unwrap_or(0)
        );
        assert_eq!(dur.sum, expected_sum);
        assert_eq!(ttft.sum, expected_sum);
        Ok(())
    }
}
