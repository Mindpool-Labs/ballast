// SPDX-License-Identifier: Apache-2.0

//! Drop guard for transient sanitizer JSON trees.

use serde_json::Value;
use std::ops::Deref;
use zeroize::Zeroize;

/// Owns a transient `serde_json::Value` and zeroizes every string payload it holds on drop.
///
/// The guard runs on the success path and on every early error return, because it lives in the
/// caller's scope and not in a single consuming function.
#[derive(Debug)]
pub(crate) struct ZeroizingValue(pub(crate) Value);

impl Deref for ZeroizingValue {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.0
    }
}

impl Drop for ZeroizingValue {
    fn drop(&mut self) {
        zeroize_tree(&mut self.0);
    }
}

/// Recursively overwrites every owned string (both object keys and values) in `value`.
pub(crate) fn zeroize_tree(value: &mut Value) {
    match value {
        Value::String(text) => text.zeroize(),
        Value::Array(items) => items.iter_mut().for_each(zeroize_tree),
        Value::Object(map) => {
            for (mut key, mut val) in std::mem::take(map) {
                key.zeroize();
                zeroize_tree(&mut val);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn zeroize_tree_clears_nested_string_payloads() {
        let mut value = json!({
            "text": "secret-a",
            "list": ["secret-b", { "deep": "secret-c" }, 7],
            "flag": true,
        });
        zeroize_tree(&mut value);
        assert_eq!(value, json!({}));
        let mut list = json!(["secret-d", 7]);
        zeroize_tree(&mut list);
        assert_eq!(list, json!(["", 7]));
    }

    #[test]
    fn guard_derefs_to_the_wrapped_value() {
        let guard = ZeroizingValue(json!({ "k": "v" }));
        assert_eq!(guard.get("k").and_then(Value::as_str), Some("v"));
    }
}
