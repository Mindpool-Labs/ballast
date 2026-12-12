// SPDX-License-Identifier: Apache-2.0

use axum::http::HeaderMap;
use tracing::Instrument;

// Scope propagation to one request future, including multiplexed HTTP/2 streams.
tokio::task_local! {
    static PARENT: String;
}

pub(crate) fn parent() -> Option<String> {
    PARENT.try_with(Clone::clone).ok()
}

fn valid_id(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        && value.bytes().any(|b| b != b'0')
}

fn parse(headers: &HeaderMap) -> Option<(String, u8)> {
    let mut values = headers.get_all("traceparent").iter();
    let value = values.next()?.to_str().ok()?;
    if values.next().is_some() || value.len() != 55 {
        return None;
    }
    let mut fields = value.split('-');
    if fields.next()? != "00" {
        return None;
    }
    let trace = fields.next()?;
    let span = fields.next()?;
    let flags = fields.next()?;
    if !valid_id(trace, 32)
        || !valid_id(span, 16)
        || flags.len() != 2
        || !flags
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    {
        return None;
    }
    Some((trace.to_owned(), u8::from_str_radix(flags, 16).ok()? & 1))
}

fn fresh<const N: usize>() -> Result<String, ballast_crypto::CryptoError> {
    let mut id = [0; N];
    while id.iter().all(|b| *b == 0) {
        ballast_crypto::fill_random(&mut id)?;
    }
    Ok(hex::encode(id))
}

pub(crate) async fn handle(
    axum::extract::State(state): axum::extract::State<std::sync::Arc<crate::ProxyState>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let context = parse(req.headers());
    for name in ["traceparent", "tracestate", "baggage"] {
        req.headers_mut().remove(name);
    }
    let trace = context.map_or_else(|| fresh::<16>().map(|id| (id, 0)), Ok);
    let (Ok((trace_id, flags)), Ok(span_id)) = (trace, fresh::<8>()) else {
        return axum::response::IntoResponse::into_response(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
        );
    };
    let route = req
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .map_or("unknown", axum::extract::MatchedPath::as_str);
    let span = tracing::info_span!(
        "request",
        %trace_id,
        %span_id,
        route,
        tier = ?state.assurance_tier,
        hpke_mode = ?state.hpke_mode,
        status = tracing::field::Empty,
    );
    let parent = format!("00-{trace_id}-{span_id}-{flags:02x}");
    let response = PARENT
        .scope(parent, next.run(req))
        .instrument(span.clone())
        .await;
    span.record("status", response.status().as_u16());
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_ambiguous_or_invalid_context() {
        let valid = "00-1234567890abcdef1234567890abcdef-1234567890abcdef-ff";
        let mut headers = HeaderMap::new();
        for value in [
            valid.to_uppercase(),
            valid.replace("00-", "01-"),
            valid.replace("1234567890abcdef", "0000000000000000"),
            format!("{valid},{valid}"),
            valid.replace("-ff", "-+1"),
            valid.replace("-1234567890abcdef-", "-0000000000000000-"),
        ] {
            if let Ok(v) = value.parse() {
                headers.insert("traceparent", v);
            }
            assert!(parse(&headers).is_none());
        }
        let v = axum::http::HeaderValue::from_static(valid);
        headers.insert("traceparent", v.clone());
        assert_eq!(parse(&headers).map(|v| v.1), Some(1));
        headers.append("traceparent", v);
        assert!(parse(&headers).is_none());
    }
}
