use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::status::{Error, Result};
use crate::timestamp::Timestamp;

pub type Metadata = BTreeMap<String, MetadataValue>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetadataValue {
    Bool(bool),
    I64(i64),
    F64(f64),
    String(String),
}

impl From<bool> for MetadataValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for MetadataValue {
    fn from(value: i64) -> Self {
        Self::I64(value)
    }
}

impl From<f64> for MetadataValue {
    fn from(value: f64) -> Self {
        Self::F64(value)
    }
}

impl From<String> for MetadataValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for MetadataValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComparisonOp {
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    Exists,
    Contains,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetadataCondition {
    pub metadata: String,
    pub op: ComparisonOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<MetadataValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimestampComparison {
    pub op: ComparisonOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MetadataPredicate {
    All { all: Vec<MetadataPredicate> },
    Any { any: Vec<MetadataPredicate> },
    Not { not: Box<MetadataPredicate> },
    Timestamp { timestamp: TimestampComparison },
    Metadata(MetadataCondition),
}

impl MetadataPredicate {
    pub fn summary(&self) -> String {
        match self {
            Self::All { all } => format!(
                "all({})",
                all.iter().map(Self::summary).collect::<Vec<_>>().join(", ")
            ),
            Self::Any { any } => format!(
                "any({})",
                any.iter().map(Self::summary).collect::<Vec<_>>().join(", ")
            ),
            Self::Not { not } => format!("not({})", not.summary()),
            Self::Timestamp { timestamp } => format!(
                "timestamp {} {}",
                op_name(timestamp.op),
                timestamp
                    .value
                    .map_or_else(|| "?".into(), |value| value.to_string())
            ),
            Self::Metadata(condition) => {
                let value = condition
                    .value
                    .as_ref()
                    .map_or_else(String::new, |value| format!(" {}", value_summary(value)));
                format!("{} {}{}", condition.metadata, op_name(condition.op), value)
            }
        }
    }

    pub(crate) fn missing_metadata_count(&self, metadata: &Metadata) -> u64 {
        match self {
            Self::All { all } => all
                .iter()
                .map(|predicate| predicate.missing_metadata_count(metadata))
                .sum(),
            Self::Any { any } => any
                .iter()
                .map(|predicate| predicate.missing_metadata_count(metadata))
                .sum(),
            Self::Not { not } => not.missing_metadata_count(metadata),
            Self::Timestamp { .. } => 0,
            Self::Metadata(condition) => u64::from(!metadata.contains_key(&condition.metadata)),
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::All { all } => validate_group("all", all),
            Self::Any { any } => validate_group("any", any),
            Self::Not { not } => not.validate(),
            Self::Timestamp { timestamp } => {
                if matches!(timestamp.op, ComparisonOp::Exists | ComparisonOp::Contains) {
                    return Err(Error::InvalidArg(format!(
                        "timestamp condition does not support `{}`",
                        op_name(timestamp.op)
                    )));
                }
                if timestamp.value.is_none() {
                    return Err(Error::InvalidArg(
                        "timestamp condition requires `value`".into(),
                    ));
                }
                Ok(())
            }
            Self::Metadata(condition) => {
                if condition.metadata.is_empty() {
                    return Err(Error::InvalidArg(
                        "metadata condition key must not be empty".into(),
                    ));
                }
                if condition.op == ComparisonOp::Exists {
                    if condition.value.is_some() {
                        return Err(Error::InvalidArg(
                            "metadata `exists` condition must not declare `value`".into(),
                        ));
                    }
                } else if condition.value.is_none() {
                    return Err(Error::InvalidArg(format!(
                        "metadata `{}` condition requires `value`",
                        op_name(condition.op)
                    )));
                }
                if condition.op == ComparisonOp::Contains
                    && !matches!(condition.value, Some(MetadataValue::String(_)))
                {
                    return Err(Error::InvalidArg(
                        "metadata `contains` condition requires a string value".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn evaluate(&self, metadata: &Metadata, timestamp: Timestamp) -> Result<bool> {
        match self {
            Self::All { all } => {
                for predicate in all {
                    if !predicate.evaluate(metadata, timestamp)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Any { any } => {
                for predicate in any {
                    if predicate.evaluate(metadata, timestamp)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::Not { not } => Ok(!not.evaluate(metadata, timestamp)?),
            Self::Timestamp {
                timestamp: condition,
            } => {
                let Some(expected) = condition.value else {
                    return Err(Error::InvalidArg(
                        "timestamp condition requires a numeric value".into(),
                    ));
                };
                compare_i64(timestamp.0, condition.op, expected)
            }
            Self::Metadata(condition) => {
                let actual = metadata.get(&condition.metadata);
                if condition.op == ComparisonOp::Exists {
                    return Ok(actual.is_some());
                }
                let Some(expected) = condition.value.as_ref() else {
                    return Err(Error::InvalidArg(format!(
                        "metadata condition on `{}` requires a value",
                        condition.metadata
                    )));
                };
                let Some(actual) = actual else {
                    return Ok(false);
                };
                compare_metadata(actual, condition.op, expected)
            }
        }
    }
}

fn validate_group(name: &str, predicates: &[MetadataPredicate]) -> Result<()> {
    if predicates.is_empty() {
        return Err(Error::InvalidArg(format!(
            "metadata `{name}` condition must not be empty"
        )));
    }
    predicates.iter().try_for_each(MetadataPredicate::validate)
}

fn compare_metadata(
    actual: &MetadataValue,
    op: ComparisonOp,
    expected: &MetadataValue,
) -> Result<bool> {
    match (actual, expected) {
        (MetadataValue::Bool(left), MetadataValue::Bool(right)) => compare_ord(left, op, right),
        (MetadataValue::I64(left), MetadataValue::I64(right)) => compare_ord(left, op, right),
        (MetadataValue::F64(left), MetadataValue::F64(right)) => compare_float(*left, op, *right),
        (MetadataValue::I64(left), MetadataValue::F64(right)) => compare_i64_f64(*left, op, *right),
        (MetadataValue::F64(left), MetadataValue::I64(right)) => compare_f64_i64(*left, op, *right),
        (MetadataValue::String(left), MetadataValue::String(right)) => {
            if op == ComparisonOp::Contains {
                Ok(left.contains(right))
            } else {
                compare_ord(left, op, right)
            }
        }
        _ => Err(Error::InvalidArg(format!(
            "metadata comparison type mismatch for `{}`",
            op_name(op)
        ))),
    }
}

fn compare_i64(left: i64, op: ComparisonOp, right: i64) -> Result<bool> {
    compare_ord(&left, op, &right)
}

fn compare_i64_f64(left: i64, op: ComparisonOp, right: f64) -> Result<bool> {
    compare_numeric_ordering(i64_f64_ordering(left, right), op)
}

fn compare_f64_i64(left: f64, op: ComparisonOp, right: i64) -> Result<bool> {
    compare_numeric_ordering(i64_f64_ordering(right, left).map(Ordering::reverse), op)
}

/// Returns the exact ordering of an integer and a float without converting the
/// integer to f64 (which would lose precision for integers above 2^53).
fn i64_f64_ordering(left: i64, right: f64) -> Option<Ordering> {
    if right.is_nan() {
        return None;
    }
    // i64::MAX is below 2^63, while i64::MIN is exactly -2^63. These checks
    // also handle infinities and keep the subsequent cast in range.
    if right >= 9_223_372_036_854_775_808.0 {
        return Some(Ordering::Less);
    }
    if right < -9_223_372_036_854_775_808.0 {
        return Some(Ordering::Greater);
    }

    let truncated = right as i64;
    match left.cmp(&truncated) {
        Ordering::Equal => {
            if right > truncated as f64 {
                Some(Ordering::Less)
            } else if right < truncated as f64 {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
        ordering => Some(ordering),
    }
}

fn compare_numeric_ordering(ordering: Option<Ordering>, op: ComparisonOp) -> Result<bool> {
    Ok(match op {
        ComparisonOp::Eq => ordering == Some(Ordering::Equal),
        ComparisonOp::Ne => ordering != Some(Ordering::Equal),
        ComparisonOp::Gt => ordering == Some(Ordering::Greater),
        ComparisonOp::Gte => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
        ComparisonOp::Lt => ordering == Some(Ordering::Less),
        ComparisonOp::Lte => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
        ComparisonOp::Exists | ComparisonOp::Contains => {
            return Err(Error::InvalidArg(format!(
                "numeric comparison does not support `{}`",
                op_name(op)
            )));
        }
    })
}

fn compare_float(left: f64, op: ComparisonOp, right: f64) -> Result<bool> {
    Ok(match op {
        ComparisonOp::Eq => left == right,
        ComparisonOp::Ne => left != right,
        ComparisonOp::Gt => left > right,
        ComparisonOp::Gte => left >= right,
        ComparisonOp::Lt => left < right,
        ComparisonOp::Lte => left <= right,
        ComparisonOp::Exists | ComparisonOp::Contains => {
            return Err(Error::InvalidArg(format!(
                "numeric comparison does not support `{}`",
                op_name(op)
            )));
        }
    })
}

fn compare_ord<T: PartialOrd + PartialEq>(left: &T, op: ComparisonOp, right: &T) -> Result<bool> {
    Ok(match op {
        ComparisonOp::Eq => left == right,
        ComparisonOp::Ne => left != right,
        ComparisonOp::Gt => left > right,
        ComparisonOp::Gte => left >= right,
        ComparisonOp::Lt => left < right,
        ComparisonOp::Lte => left <= right,
        ComparisonOp::Exists | ComparisonOp::Contains => {
            return Err(Error::InvalidArg(format!(
                "comparison does not support `{}`",
                op_name(op)
            )));
        }
    })
}

fn op_name(op: ComparisonOp) -> &'static str {
    match op {
        ComparisonOp::Eq => "eq",
        ComparisonOp::Ne => "ne",
        ComparisonOp::Gt => "gt",
        ComparisonOp::Gte => "gte",
        ComparisonOp::Lt => "lt",
        ComparisonOp::Lte => "lte",
        ComparisonOp::Exists => "exists",
        ComparisonOp::Contains => "contains",
    }
}

fn value_summary(value: &MetadataValue) -> String {
    match value {
        MetadataValue::Bool(value) => value.to_string(),
        MetadataValue::I64(value) => value.to_string(),
        MetadataValue::F64(value) => value.to_string(),
        MetadataValue::String(value) => format!("\"{value}\""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_numeric_comparison(ordering: Option<Ordering>, op: ComparisonOp) -> bool {
        match op {
            ComparisonOp::Eq => ordering == Some(Ordering::Equal),
            ComparisonOp::Ne => ordering != Some(Ordering::Equal),
            ComparisonOp::Gt => ordering == Some(Ordering::Greater),
            ComparisonOp::Gte => matches!(ordering, Some(Ordering::Greater | Ordering::Equal)),
            ComparisonOp::Lt => ordering == Some(Ordering::Less),
            ComparisonOp::Lte => matches!(ordering, Some(Ordering::Less | Ordering::Equal)),
            ComparisonOp::Exists | ComparisonOp::Contains => unreachable!(),
        }
    }

    fn assert_mixed_comparison(left: i64, right: f64, expected: Option<Ordering>) {
        let reverse = expected.map(Ordering::reverse);
        for op in [
            ComparisonOp::Eq,
            ComparisonOp::Ne,
            ComparisonOp::Gt,
            ComparisonOp::Gte,
            ComparisonOp::Lt,
            ComparisonOp::Lte,
        ] {
            assert_eq!(
                compare_i64_f64(left, op, right).unwrap(),
                expected_numeric_comparison(expected, op),
                "i64 {left} {op:?} f64 {right:?}"
            );
            assert_eq!(
                compare_f64_i64(right, op, left).unwrap(),
                expected_numeric_comparison(reverse, op),
                "f64 {right:?} {op:?} i64 {left}"
            );
        }
    }

    #[test]
    fn mixed_numeric_comparisons_are_exact() {
        let cases = [
            (
                9_007_199_254_740_993_i64,
                9_007_199_254_740_992.0,
                Some(Ordering::Greater),
            ),
            (
                9_007_199_254_740_992_i64,
                9_007_199_254_740_992.0,
                Some(Ordering::Equal),
            ),
            (
                -9_007_199_254_740_993_i64,
                -9_007_199_254_740_992.0,
                Some(Ordering::Less),
            ),
            (
                -9_007_199_254_740_992_i64,
                -9_007_199_254_740_992.0,
                Some(Ordering::Equal),
            ),
            (i64::MAX, 9_223_372_036_854_775_808.0, Some(Ordering::Less)),
            (
                i64::MAX,
                9_223_372_036_854_774_784.0,
                Some(Ordering::Greater),
            ),
            (
                i64::MIN,
                -9_223_372_036_854_775_808.0,
                Some(Ordering::Equal),
            ),
            (
                i64::MIN,
                -9_223_372_036_854_777_856.0,
                Some(Ordering::Greater),
            ),
            (1, 1.5, Some(Ordering::Less)),
            (1, 0.5, Some(Ordering::Greater)),
            (-1, -1.5, Some(Ordering::Greater)),
            (-1, -0.5, Some(Ordering::Less)),
            (0, -0.0, Some(Ordering::Equal)),
            (i64::MAX, f64::INFINITY, Some(Ordering::Less)),
            (i64::MIN, f64::NEG_INFINITY, Some(Ordering::Greater)),
        ];

        for (left, right, expected) in cases {
            assert_mixed_comparison(left, right, expected);
        }
    }

    #[test]
    fn mixed_numeric_nan_comparisons_follow_float_semantics() {
        assert_mixed_comparison(0, f64::NAN, None);
    }

    #[test]
    fn mixed_numeric_comparisons_reject_non_comparison_ops() {
        for op in [ComparisonOp::Exists, ComparisonOp::Contains] {
            let integer_error = compare_i64_f64(1, op, 1.0).unwrap_err();
            assert!(integer_error
                .to_string()
                .contains("numeric comparison does not support"));
            let float_error = compare_f64_i64(1.0, op, 1).unwrap_err();
            assert!(float_error
                .to_string()
                .contains("numeric comparison does not support"));
        }
    }

    #[test]
    fn metadata_predicate_uses_exact_mixed_numeric_comparison() {
        let integer_actual = MetadataPredicate::Metadata(MetadataCondition {
            metadata: "value".into(),
            op: ComparisonOp::Gt,
            value: Some(MetadataValue::F64(9_007_199_254_740_992.0)),
        });
        integer_actual.validate().unwrap();
        let metadata =
            Metadata::from([("value".into(), MetadataValue::I64(9_007_199_254_740_993))]);
        assert!(integer_actual.evaluate(&metadata, Timestamp(0)).unwrap());

        let float_actual = MetadataPredicate::Metadata(MetadataCondition {
            metadata: "value".into(),
            op: ComparisonOp::Lt,
            value: Some(MetadataValue::I64(9_007_199_254_740_993)),
        });
        float_actual.validate().unwrap();
        let metadata =
            Metadata::from([("value".into(), MetadataValue::F64(9_007_199_254_740_992.0))]);
        assert!(float_actual.evaluate(&metadata, Timestamp(0)).unwrap());
    }

    #[test]
    fn nested_predicate_evaluates() {
        let predicate: MetadataPredicate = serde_yaml::from_str(
            r#"
all:
  - { metadata: confidence, op: gte, value: 0.8 }
  - any:
      - { metadata: category, op: eq, value: person }
      - timestamp: { op: gte, value: 100 }
"#,
        )
        .unwrap();
        predicate.validate().unwrap();
        let metadata = Metadata::from([
            ("confidence".into(), MetadataValue::F64(0.9)),
            ("category".into(), MetadataValue::String("vehicle".into())),
        ]);
        assert!(predicate.evaluate(&metadata, Timestamp(100)).unwrap());
    }

    #[test]
    fn evaluate_returns_invalid_arg_instead_of_panicking_on_unvalidated_predicates() {
        let missing_ts = MetadataPredicate::Timestamp {
            timestamp: TimestampComparison {
                op: ComparisonOp::Eq,
                value: None,
            },
        };
        assert!(matches!(
            missing_ts.evaluate(&Metadata::new(), Timestamp(10)),
            Err(Error::InvalidArg(_))
        ));

        let missing_meta = MetadataPredicate::Metadata(MetadataCondition {
            metadata: "score".into(),
            op: ComparisonOp::Gt,
            value: None,
        });
        assert!(matches!(
            missing_meta.evaluate(&Metadata::new(), Timestamp(10)),
            Err(Error::InvalidArg(_))
        ));
    }
}
