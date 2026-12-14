//! Exact compounding on a bounded integer lattice for checking floating-point methods.
//!
//! Integer weights express rational probabilities without rounding. We evaluate the
//! count polynomial twice, once in each prime field, and recover each integer
//! coefficient by the Chinese remainder theorem. Unlike the circular floating-point
//! transform, this one covers the full support and never lumps a tail.

use prospicio_core::{Error, Result};

// Both primes are k * 2^32 + 1, with k odd and less than 2^32. The second
// number in each pair has order 2^32. See the certificate test below.
const P: (u64, u64) = (18_446_744_069_414_584_321, 1_753_635_133_440_165_772);
const Q: (u64, u64) = (18_446_743_880_436_023_297, 8_387_321_423_513_296_549);
const MODULUS: u128 = P.0 as u128 * Q.0 as u128;
// Bound allocations even for a single outcome with a very distant offset.
const MAX_POINTS: usize = 1 << 22;

/// An exact probability mass function for an independent count and iid losses.
///
/// Entry `i` is the probability of `origin() + i`, as a numerator over one
/// denominator. This is a small reference calculation, limited to 2^22
/// lattice points and a common denominator below the product of two
/// 64-bit primes. A larger problem returns an error before transforming.
///
/// `N` is zero or one with equal probability. A claim costs one with
/// probability 1/3 or two with probability 2/3.
///
/// ```
/// use prospicio_aggregate::ExactCompound;
/// let result = ExactCompound::new(&[1, 1], &[0, 1, 2]).unwrap();
/// assert_eq!(result.numerators(), &[3, 1, 2]);
/// assert_eq!(result.denominator(), 6);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactCompound {
    origin: i64,
    numerators: Vec<u128>,
    denominator: u128,
}

impl ExactCompound {
    /// Weight at index `i` describes count or severity `i`. Each array is
    /// normalized independently. For example, `[1, 2, 1]` means 1/4, 1/2, 1/4.
    pub fn new(count: &[u64], severity: &[u64]) -> Result<Self> {
        Self::with_origin(count, severity, 0)
    }

    /// Severity entry `i` describes an amount of `first + i`, possibly negative.
    /// The count still starts at zero. The returned range includes zero.
    pub fn with_origin(count: &[u64], severity: &[u64], first: i64) -> Result<Self> {
        let count = weights(count, "count")?;
        let severity = weights(severity, "severity")?;
        let n = (count.len() - 1) as i128;
        let low = (n * i128::from(first)).min(0);
        let high = (n * (i128::from(first) + severity.len() as i128 - 1)).max(0);
        if high - low >= MAX_POINTS as i128 {
            return Err(Error::Data(
                "exact compound needs more than 2^22 lattice points".into(),
            ));
        }
        let points = (high - low + 1) as usize;
        let total: u128 = severity.iter().copied().map(u128::from).sum();
        let mut scale = 1_u128;
        let mut denominator = 0_u128;
        let mut coefficients = vec![0; count.len()];
        // For count weights c and a severity polynomial A of mass S, use
        // sum_k c[k] S^(n-k) A(z)^k. Its value at one is the denominator.
        for k in (0..count.len()).rev() {
            coefficients[k] = scale.checked_mul(count[k].into()).ok_or_else(too_large)?;
            if k > 0 {
                scale = scale.checked_mul(total).ok_or_else(too_large)?;
            }
        }
        for &c in &count {
            denominator = denominator
                .checked_add(u128::from(c))
                .ok_or_else(too_large)?;
        }
        denominator = denominator
            .checked_mul(scale)
            .filter(|&x| x < MODULUS)
            .ok_or_else(too_large)?;

        let origin = low as i64;
        let mut numerators = vec![0_u128; points];
        if n == 0 || total == 1 {
            // A deterministic loss needs only a change of index. This avoids
            // evaluating a large, sparse count polynomial at every point.
            let loss = i128::from(first) + severity.iter().position(|&x| x != 0).unwrap() as i128;
            for (k, c) in coefficients.into_iter().enumerate() {
                numerators[(k as i128 * loss - low) as usize] += c;
            }
        } else {
            let len = points.next_power_of_two();
            let a = compound_mod(&severity, first, &coefficients, len, P);
            let b = compound_mod(&severity, first, &coefficients, len, Q);
            let inverse = power(P.0 % Q.0, Q.0 - 2, Q.0);
            for (i, x) in numerators.iter_mut().enumerate() {
                let j = (origin + i as i64).rem_euclid(len as i64) as usize;
                let difference = sub_mod(b[j], a[j] % Q.0, Q.0);
                let m = mul_mod(difference, inverse, Q.0);
                *x = u128::from(a[j]) + u128::from(P.0) * u128::from(m);
            }
        }
        debug_assert_eq!(numerators.iter().sum::<u128>(), denominator);
        Ok(Self {
            origin,
            numerators,
            denominator,
        })
    }

    /// First amount on the output lattice.
    pub fn origin(&self) -> i64 {
        self.origin
    }

    /// Exact probability numerators in increasing order of amount.
    pub fn numerators(&self) -> &[u128] {
        &self.numerators
    }

    /// Common denominator, equal to the sum of the numerators.
    pub fn denominator(&self) -> u128 {
        self.denominator
    }

    /// Probabilities rounded to floating point.
    pub fn probabilities(&self) -> Vec<f64> {
        self.numerators
            .iter()
            .map(|&x| x as f64 / self.denominator as f64)
            .collect()
    }

    /// Natural log probabilities. Impossible outcomes give negative infinity.
    pub fn log_probabilities(&self) -> Vec<f64> {
        self.probabilities().into_iter().map(f64::ln).collect()
    }

    /// Absolute relative error by lattice point, using the exact result
    /// converted to `f64` as reference. At a zero probability, a zero
    /// estimate gives zero and any other finite estimate gives infinity.
    pub fn relative_errors(&self, estimates: &[f64]) -> Result<Vec<f64>> {
        if estimates.len() != self.numerators.len() || estimates.iter().any(|x| !x.is_finite()) {
            return Err(Error::Data(
                "supply one finite estimate per exact lattice point".into(),
            ));
        }
        Ok(self
            .probabilities()
            .into_iter()
            .zip(estimates)
            .map(|(p, &q)| if p == q { 0.0 } else { (q - p).abs() / p })
            .collect())
    }
}

fn too_large() -> Error {
    Error::Data("exact compound denominator exceeds the reconstruction range".into())
}

fn weights(values: &[u64], name: &str) -> Result<Vec<u64>> {
    let Some(last) = values.iter().rposition(|&x| x > 0) else {
        return Err(Error::Data(format!(
            "{name} weights need at least one positive value"
        )));
    };
    let values = &values[..=last];
    let divisor = values.iter().copied().fold(0, |mut a, mut b| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    });
    Ok(values.iter().map(|v| v / divisor).collect())
}

fn compound_mod(
    severity: &[u64],
    first: i64,
    coefficients: &[u128],
    len: usize,
    field: (u64, u64),
) -> Vec<u64> {
    let p = field.0;
    let mut spectrum = vec![0; len];
    for (i, &x) in severity.iter().enumerate() {
        spectrum[(first + i as i64).rem_euclid(len as i64) as usize] = x % p;
    }
    transform(&mut spectrum, false, field);
    let coefficients: Vec<_> = coefficients
        .iter()
        .map(|c| (c % u128::from(p)) as u64)
        .collect();
    for x in &mut spectrum {
        let mut v = 0_u64;
        for &c in coefficients.iter().rev() {
            v = ((u128::from(v) * u128::from(*x) + u128::from(c)) % u128::from(p)) as u64;
        }
        *x = v;
    }
    transform(&mut spectrum, true, field);
    spectrum
}

fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { p - (b - a) }
}

fn power(mut value: u64, mut exponent: u64, p: u64) -> u64 {
    let mut result = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = mul_mod(result, value, p);
        }
        value = mul_mod(value, value, p);
        exponent >>= 1;
    }
    result
}

fn transform(a: &mut [u64], inverse: bool, (p, root): (u64, u64)) {
    let len = a.len();
    if len == 1 {
        return;
    }
    for i in 0..len {
        let j = i.reverse_bits() >> (usize::BITS - len.ilog2());
        if i < j {
            a.swap(i, j);
        }
    }
    let base = if inverse { power(root, p - 2, p) } else { root };
    let mut size = 2;
    while size <= len {
        let step = power(base, (1_u64 << 32) / size as u64, p);
        for chunk in a.chunks_exact_mut(size) {
            let (left, right) = chunk.split_at_mut(size / 2);
            let mut w = 1;
            for (x, y) in left.iter_mut().zip(right) {
                let v = mul_mod(*y, w, p);
                *y = sub_mod(*x, v, p);
                *x = if *x >= p - v { *x - (p - v) } else { *x + v };
                w = mul_mod(w, step, p);
            }
        }
        size *= 2;
    }
    if inverse {
        let scale = power(len as u64, p - 2, p);
        for x in a {
            *x = mul_mod(*x, scale, p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_and_root_certificates() {
        // A root with this order modulo every prime factor requires each
        // factor to be at least 2^32 + 1. Their product cannot fit in u64.
        assert_ne!(P.0, Q.0);
        for (p, root) in [P, Q] {
            assert_eq!(power(root, 1_u64 << 31, p), p - 1);
        }
    }
}
