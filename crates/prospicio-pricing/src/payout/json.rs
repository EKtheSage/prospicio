//! The payment pattern's saved document, `risk_rs.payment_pattern` (#1320):
//! `{"format": "risk_rs.payment_pattern", "format_version": 1, "pattern":
//! {"times": [...], "shares": [...]}}`, read back through
//! [`PaymentPattern::new`].

use prospicio_core::Result;
use serde_json::json;

use super::PaymentPattern;
use crate::document::{body, envelope, floats, nums, object};

const FORMAT: &str = "risk_rs.payment_pattern";

impl PaymentPattern {
    /// The pattern as a versioned JSON document (format
    /// `risk_rs.payment_pattern`), its times and shares bit for bit, which
    /// [`PaymentPattern::from_json`] reads back to an equal pattern.
    ///
    /// ```
    /// use prospicio_pricing::payout::PaymentPattern;
    ///
    /// let p = PaymentPattern::new(vec![1.0, 2.0, 3.0, 4.0], vec![0.3, 0.3, 0.3, 0.1]).unwrap();
    /// let back = PaymentPattern::from_json(&p.to_json()).unwrap();
    /// assert_eq!(back, p);
    /// ```
    pub fn to_json(&self) -> String {
        envelope(
            FORMAT,
            "pattern",
            json!({"times": nums(&self.times), "shares": nums(&self.shares)}),
        )
    }

    /// Reads a pattern that [`PaymentPattern::to_json`] wrote. Fails on
    /// text that is not such a document, a `format_version` other than 1,
    /// or times and shares that [`PaymentPattern::new`] refuses, with its
    /// error.
    pub fn from_json(text: &str) -> Result<Self> {
        let v = body(text, FORMAT, "pattern")?;
        let o = object(&v, "pattern")?;
        PaymentPattern::new(floats(o, "times")?, floats(o, "shares")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pattern_reloads_bit_for_bit() {
        // Shares that sum to 0.9999999999999999 in floating point: rebuilt
        // by dividing by their sum, the last bits would move.
        let p = PaymentPattern::new(vec![0.5, 1.5, 2.5, 3.5], vec![0.3, 0.3, 0.3, 0.1]).unwrap();
        let back = PaymentPattern::from_json(&p.to_json()).unwrap();
        assert_eq!(back, p);
        for (a, b) in back.shares().iter().zip(p.shares()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn bad_documents_are_refused() {
        let text = PaymentPattern::new(vec![1.0, 2.0], vec![0.5, 0.5])
            .unwrap()
            .to_json();
        let bumped = text.replace("\"format_version\":1", "\"format_version\":2");
        assert!(PaymentPattern::from_json(&bumped).is_err());
        let unsorted = text.replace("[1.0,2.0]", "[2.0,1.0]");
        let refused = PaymentPattern::new(vec![2.0, 1.0], vec![0.5, 0.5]).unwrap_err();
        assert_eq!(
            PaymentPattern::from_json(&unsorted)
                .unwrap_err()
                .to_string(),
            refused.to_string()
        );
        assert!(PaymentPattern::from_json("{}").is_err());
        assert!(PaymentPattern::from_json("[1]").is_err());
    }
}
