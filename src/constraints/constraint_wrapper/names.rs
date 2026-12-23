// User-given constraint names, reported in place of type-derived cause tags
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// Whether the JSON text gives any constraint a name: a `"name"` key with a
/// string value. Lets an unnamed tree skip parsing its configuration.
pub(super) fn has_names(json: &str) -> bool {
    json.match_indices("\"name\"").any(|(at, key)| {
        json[at + key.len()..]
            .trim_start()
            .strip_prefix(':')
            .is_some_and(|value| value.trim_start().starts_with('"'))
    })
}

/// A name is letters, digits and underscores and does not start with a digit,
/// so it cannot be read as a `not.` prefix or a value-key path.
fn validate_name(name: &str) -> PyResult<&str> {
    let mut chars = name.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(name)
    } else {
        Err(PyValueError::new_err(format!(
            "Invalid constraint name '{name}': use letters, digits and underscores, \
             not starting with a digit"
        )))
    }
}

/// The name each cause of the tree at `node` was given, in the order
/// `cause_tags` lists the causes, behind the `not.` prefixes it keeps.
fn collect_names(node: &Value, names: &mut Vec<Option<String>>) -> PyResult<()> {
    let kind = node.get("type").and_then(Value::as_str).unwrap_or_default();
    let name = match node.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) => Some(validate_name(name)?),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "Invalid constraint name {other}: expected a string"
            )))
        }
    };
    let start = names.len();
    match kind {
        "and" | "or" | "xor" | "at_least" => {
            if let Some(name) = name {
                return Err(PyValueError::new_err(format!(
                    "Cannot name the '{kind}' combinator '{name}': a combinator is never \
                     reported as a cause. Name the constraints it combines"
                )));
            }
            for child in node
                .get("constraints")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                collect_names(child, names)?;
            }
        }
        "not" | "boresight_offset" => {
            if let Some(child) = node.get("constraint") {
                collect_names(child, names)?;
            }
            if let Some(name) = name {
                // A wrapper's name stands for the one cause it reports.
                if names.len() != start + 1 || names[start].is_some() {
                    return Err(PyValueError::new_err(format!(
                        "Cannot name the '{kind}' constraint '{name}': it must wrap exactly \
                         one constraint, which must not be named itself"
                    )));
                }
                names[start] = Some(name.to_string());
            } else if kind == "not" {
                for inner in names[start..].iter_mut().flatten() {
                    *inner = format!("not.{inner}");
                }
            }
        }
        _ => names.push(name.map(str::to_string)),
    }
    Ok(())
}

/// The cause tags that names replace: type-derived tag -> reported tag.
pub(super) struct CauseNames(HashMap<String, String>);

impl CauseNames {
    /// Match the names in `config` to the type-derived cause tags of its
    /// evaluator. Unnamed constraints keep their tag, numbered as if no
    /// constraint were named; every reported tag must be distinct.
    pub(super) fn new(config: &Value, generated: &[String]) -> PyResult<Self> {
        let mut names = Vec::with_capacity(generated.len());
        collect_names(config, &mut names)?;
        if names.iter().all(Option::is_none) {
            return Ok(Self(HashMap::new()));
        }
        if names.len() != generated.len() {
            return Err(PyValueError::new_err(
                "Constraint names do not match the causes this constraint reports",
            ));
        }
        let mut used = HashSet::new();
        for name in names.iter().flatten() {
            let name = name.rsplit('.').next().unwrap_or(name);
            if !used.insert(name) {
                return Err(PyValueError::new_err(format!(
                    "Constraint name '{name}' is used more than once"
                )));
            }
        }
        let mut reported = HashSet::new();
        let mut renames = HashMap::new();
        for (tag, name) in generated.iter().zip(&names) {
            if !reported.insert(name.as_ref().unwrap_or(tag)) {
                return Err(PyValueError::new_err(format!(
                    "Constraint name '{}' is also the tag of an unnamed constraint",
                    name.as_ref().unwrap_or(tag)
                )));
            }
            if let Some(name) = name {
                renames.insert(tag.clone(), name.clone());
            }
        }
        Ok(Self(renames))
    }

    fn tag(&self, tag: String) -> String {
        self.0.get(&tag).cloned().unwrap_or(tag)
    }

    /// The ordered cause tags, as reported.
    pub(super) fn tags(&self, generated: Vec<String>) -> Vec<String> {
        generated.into_iter().map(|tag| self.tag(tag)).collect()
    }

    /// Rename the per-cause masks, the value keys and the map between them.
    /// The values of a named constraint are keyed `<name>.<value>`.
    pub(super) fn apply<M, V>(
        &self,
        named: &mut HashMap<String, M>,
        values: &mut HashMap<String, V>,
        cause_value_keys: &mut HashMap<String, Vec<String>>,
    ) -> PyResult<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        *named = std::mem::take(named)
            .into_iter()
            .map(|(tag, mask)| (self.tag(tag), mask))
            .collect();
        let mut value_keys = HashMap::new();
        *cause_value_keys = std::mem::take(cause_value_keys)
            .into_iter()
            .map(|(tag, mut keys)| {
                if let Some(reported) = self.0.get(&tag) {
                    let name = reported.rsplit('.').next().unwrap_or(reported);
                    for key in &mut keys {
                        let value = key.rsplit('.').next().unwrap_or(key);
                        let renamed = format!("{name}.{value}");
                        value_keys.insert(std::mem::replace(key, renamed.clone()), renamed);
                    }
                }
                (self.tag(tag), keys)
            })
            .collect();
        let n_values = values.len();
        *values = std::mem::take(values)
            .into_iter()
            .map(|(key, array)| (value_keys.get(&key).cloned().unwrap_or(key), array))
            .collect();
        if values.len() != n_values {
            return Err(PyValueError::new_err(
                "A constraint name gives its values the key of another constraint's values",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tags(config: Value, generated: &[&str]) -> PyResult<Vec<String>> {
        let generated: Vec<String> = generated.iter().map(|tag| tag.to_string()).collect();
        Ok(CauseNames::new(&config, &generated)?.tags(generated))
    }

    #[test]
    fn names_replace_tags_and_leave_the_numbering_of_the_rest() {
        let config = json!({"type": "and", "constraints": [
            {"type": "sun", "name": "anti_sun"},
            {"type": "sun"},
            {"type": "not", "constraint": {"type": "moon", "name": "dark"}},
            {"type": "not", "name": "lit", "constraint": {"type": "moon"}},
        ]});
        assert_eq!(
            tags(config, &["sun", "sun_2", "not.moon", "not.moon_2"]).unwrap(),
            ["anti_sun", "sun_2", "not.dark", "lit"]
        );
    }

    #[test]
    fn names_that_cannot_be_reported_are_rejected() {
        let sun = |name: &str| json!({"type": "sun", "name": name});
        let and = |constraints: Value| json!({"type": "and", "constraints": constraints});
        assert!(tags(sun("not.sun"), &["sun"]).is_err());
        assert!(tags(sun("2nd"), &["sun"]).is_err());
        assert!(tags(and(json!([sun("a"), sun("a")])), &["sun", "sun_2"]).is_err());
        assert!(tags(
            and(json!([sun("sun_2"), {"type": "sun"}])),
            &["sun", "sun_2"]
        )
        .is_err());
        let named_and = json!({"type": "and", "name": "both", "constraints": [sun("a")]});
        assert!(tags(named_and, &["sun"]).is_err());
        let named_twice = json!({"type": "not", "name": "n", "constraint": sun("a")});
        assert!(tags(named_twice, &["not.sun"]).is_err());
    }

    #[test]
    fn only_a_name_with_a_string_value_is_detected() {
        assert!(has_names(r#"{"type": "sun", "name": "a"}"#));
        assert!(has_names(r#"{"type":"sun","name":"a"}"#));
        assert!(!has_names(r#"{"type": "sun", "name": null}"#));
        assert!(!has_names(r#"{"type": "body", "body": "name"}"#));
    }
}
