/// Defines different distance metrics such that a distance of zero is perfect.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use float_ord::FloatOrd;
use crate::geometry::Curvature;

#[derive(Copy,Clone,Debug)]
pub enum Distance {
    /// A* using Landmark Triangulation
    ALT,

    /// Cosine distance
    Cosine,

    /// Simple Dot distance.  We modify it by taking the negative, so lower is closer.  Not a true
    /// distance but oh well
    Dot,

    /// Simple L2 Norm Euclidean Distance
    Euclidean,

    /// Simple binary hamming distance
    Hamming,

    /// Jaccard distance, treating each float as an identifier
    Jaccard,

    /// Hyperbolic distance in the Poincaré ball of this curvature (see [`crate::geometry`]), for
    /// embeddings trained with the Poincaré geometry.
    Poincare(Curvature)
}

impl Distance {
    
    fn fast_cosine(e1: &[f32], e2: &[f32]) -> f32 {
        let mut d1 = 0.;
        let mut d2 = 0.;
        let dot = e1.iter().zip(e2.iter()).map(|(ei, ej)| {
            d1 += ei.powf(2.);
            d2 += ej.powf(2.);
            ei * ej
        }).sum::<f32>();
        let cosine_score = dot / (d1.sqrt() * d2.sqrt());
        if cosine_score.is_nan() {
            std::f32::INFINITY
        } else {
            -cosine_score + 1.
        }
    }

    /// Horizontal sum of all 8 floats in an __m256, returning a single f32.
    /// Uses pairwise `_mm_hadd_ps` in SSE after extracting the high 128 bits.
    ///
    /// If you prefer a different approach (like repeated `_mm256_hadd_ps`),
    /// you can adapt this function to suit.
    #[target_feature(enable = "avx,fma")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn hsum_avx_ps(v: __m256) -> f32 {
        // Extract the high 128 bits
        let high = _mm256_extractf128_ps(v, 1);
        // Add the low 128 bits (cast) to the high 128 bits
        let sum_128 = _mm_add_ps(_mm256_castps256_ps128(v), high);
        // Now we have a 128-bit register with 4 floats. Use SSE horizontal add twice.
        let sum_128 = _mm_hadd_ps(sum_128, sum_128);
        let sum_128 = _mm_hadd_ps(sum_128, sum_128);
        // Move the lowest float out
        _mm_cvtss_f32(sum_128)
    }

    #[target_feature(enable = "avx,fma")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub unsafe fn fast_cosine_similarity_avx(a: &[f32], b: &[f32]) -> f32 {
        // Ensure slices have the same length
        assert_eq!(a.len(), b.len(), "Input slices must have the same length.");

        let length = a.len();
        let mut i = 0;

        // 256-bit accumulators
        let mut dot_sum = _mm256_setzero_ps();
        let mut a_sum   = _mm256_setzero_ps();
        let mut b_sum   = _mm256_setzero_ps();

        // Process in chunks of 8 floats
        while i + 8 <= length {
            // Load 8 f32s from each slice (unaligned load)
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));

            // dot = a[i] * b[i]
            dot_sum = _mm256_fmadd_ps(va, vb, dot_sum);
            //let product = _mm256_mul_ps(va, vb);
            //dot_sum = _mm256_add_ps(dot_sum, product);

            // a^2, b^2 accumulators
            a_sum = _mm256_fmadd_ps(va, va, a_sum);
            //let va2 = _mm256_mul_ps(va, va);
            //a_sum = _mm256_add_ps(a_sum, va2);

            b_sum = _mm256_fmadd_ps(vb, vb, b_sum);
            //let vb2 = _mm256_mul_ps(vb, vb);
            //b_sum = _mm256_add_ps(b_sum, vb2);

            i += 8;
        }

        // Reduce each accumulator to a single f32
        let dot_val = Distance::hsum_avx_ps(dot_sum);
        let a_val   = Distance::hsum_avx_ps(a_sum);
        let b_val   = Distance::hsum_avx_ps(b_sum);

        // Handle any leftover elements
        let mut tail_dot = 0.0;
        let mut tail_a   = 0.0;
        let mut tail_b   = 0.0;

        while i < length {
            tail_dot += a[i] * b[i];
            tail_a   += a[i] * a[i];
            tail_b   += b[i] * b[i];
            i += 1;
        }

        let dot   = dot_val + tail_dot;
        let norma = a_val + tail_a;
        let normb = b_val + tail_b;

        // cosine similarity = dot / (||a|| * ||b||)
        let dist = -(dot / (norma.sqrt() * normb.sqrt())) + 1f32;
        if dist.is_nan() {
            std::f32::INFINITY
        } else {
            dist
        }
    }
 
    /// (|a - b|^2, |a|^2, |b|^2) over the common length of `a` and `b`: the three sums
    /// Euclidean and hyperbolic distances are made of.  Two sets of accumulators keep both FMA
    /// units busy.
    #[target_feature(enable = "avx,fma")]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe fn squared_sums_avx(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
        let length = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        let (mut diff0, mut aa0, mut bb0) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut diff1, mut aa1, mut bb1) = (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        while i + 16 <= length {
            let (va0, vb0) = (_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            let (va1, vb1) = (_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)));
            let (d0, d1) = (_mm256_sub_ps(va0, vb0), _mm256_sub_ps(va1, vb1));
            diff0 = _mm256_fmadd_ps(d0, d0, diff0);
            diff1 = _mm256_fmadd_ps(d1, d1, diff1);
            aa0 = _mm256_fmadd_ps(va0, va0, aa0);
            aa1 = _mm256_fmadd_ps(va1, va1, aa1);
            bb0 = _mm256_fmadd_ps(vb0, vb0, bb0);
            bb1 = _mm256_fmadd_ps(vb1, vb1, bb1);
            i += 16;
        }
        if i + 8 <= length {
            let (va, vb) = (_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
            let d = _mm256_sub_ps(va, vb);
            diff0 = _mm256_fmadd_ps(d, d, diff0);
            aa0 = _mm256_fmadd_ps(va, va, aa0);
            bb0 = _mm256_fmadd_ps(vb, vb, bb0);
            i += 8;
        }
        let mut diff = Distance::hsum_avx_ps(_mm256_add_ps(diff0, diff1));
        let mut aa = Distance::hsum_avx_ps(_mm256_add_ps(aa0, aa1));
        let mut bb = Distance::hsum_avx_ps(_mm256_add_ps(bb0, bb1));
        while i < length {
            let d = a[i] - b[i];
            diff += d * d;
            aa += a[i] * a[i];
            bb += b[i] * b[i];
            i += 1;
        }
        (diff, aa, bb)
    }

    /// (|a - b|^2, |a|^2, |b|^2) over the common length of `a` and `b`.  Vectorized where the
    /// CPU has AVX and FMA, summing in f32; otherwise a scalar loop summing in f64.
    pub(crate) fn squared_sums(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
                // Safe: the features the function is compiled for were just detected.
                let (diff, aa, bb) = unsafe { Distance::squared_sums_avx(a, b) };
                return (diff as f64, aa as f64, bb as f64);
            }
        }
        Distance::squared_sums_f64(a, b)
    }

    /// (|a - b|^2, |a|^2, |b|^2) over the common length of `a` and `b`, summed in f64: exact
    /// to the last bits of the f32 inputs, for where [`Distance::squared_sums`] isn't enough.
    pub(crate) fn squared_sums_f64(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        let (mut diff, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let (x, y) = (*x as f64, *y as f64);
            diff += (x - y) * (x - y);
            aa += x * x;
            bb += y * y;
        }
        (diff, aa, bb)
    }

    /// A value that orders pairs as [`Distance::compute`] does (smaller is closer) and is cheaper
    /// to get for some distances: a scan ranks by it and computes the distance of the few it
    /// keeps.
    pub fn ranking_key(&self, e1: &[f32], e2: &[f32]) -> f32 {
        match self {
            Distance::Poincare(curvature) => curvature.separation(e1, e2) as f32,
            _ => self.compute(e1, e2)
        }
    }

    pub fn compute(&self, e1: &[f32], e2: &[f32]) -> f32 {
        match &self {
            Distance::ALT => e1.iter().zip(e2.iter())
                .map(|(ei, ej)| (*ei - *ej).abs())
                .max_by_key(|v| FloatOrd(*v)).unwrap_or(0.),

            Distance::Cosine => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    // Note that this `unsafe` block is safe because we're testing
                    // that the `avx` and `fma` features are indeed available on our CPU.
                    if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
                        return unsafe { Distance::fast_cosine_similarity_avx(e1, e2) };
                    }
                }
                Distance::fast_cosine(e1, e2)
            },

            Distance::Euclidean => {
                e1.iter().zip(e2.iter()).map(|(ei, ej)| {
                    (*ei - *ej).powf(2.)
                }).sum::<f32>().sqrt()
            },

            Distance::Dot => {
                -e1.iter().zip(e2.iter()).map(|(ei, ej)| {
                    *ei * *ej
                }).sum::<f32>()
            },

            Distance::Poincare(curvature) => curvature.distance(e1, e2),

            Distance::Hamming => {
                let not_matches = e1.iter().zip(e2.iter()).map(|(ei, ej)| {
                    if *ei != *ej { 1f32 } else {0f32}
                }).sum::<f32>();
                not_matches / e1.len() as f32
            },

            Distance::Jaccard => {
                let mut idx1 = 0;
                let mut idx2 = 0;
                let mut matches = 0;
                while idx1 < e1.len() && idx2 < e2.len() && e1[idx1] >= 0. && e2[idx2] >= 0. {
                    let v1 = e1[idx1];
                    let v2 = e2[idx2];
                    if v1 == v2 {
                        matches += 1;
                        idx1 += 1;
                        idx2 += 1;
                    } else if v1 < v2 {
                        idx1 += 1;
                    } else {
                        idx2 += 1;
                    }
                }
                while idx1 < e1.len() && e1[idx1] >= 0. {
                    idx1 +=1;
                }
                while idx2 < e2.len() && e2[idx2] >= 0. {
                    idx2 +=1;
                }

                let total_sets = matches + (idx1 - matches) + (idx2 - matches);
                1. - matches as f32 / total_sets as f32
                //( - matches) as f32 / e1.len() as f32
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Curvature, PoincareBall};
    use rand::prelude::*;
    use rand_xorshift::XorShiftRng;

    fn vector(len: usize, scale: f32, rng: &mut impl Rng) -> Vec<f32> {
        (0..len).map(|_| rng.gen_range(-scale..scale)).collect()
    }

    /// The three sums in f64, one element at a time.
    fn reference_sums(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
        a.iter().zip(b.iter()).fold((0., 0., 0.), |(d, aa, bb), (x, y)| {
            let (x, y) = (*x as f64, *y as f64);
            (d + (x - y) * (x - y), aa + x * x, bb + y * y)
        })
    }

    fn close(got: f64, expected: f64, tolerance: f64) -> bool {
        (got - expected).abs() <= tolerance * expected.abs().max(1e-12)
    }

    #[test]
    fn squared_sums_match_a_scalar_sum_at_every_length() {
        let mut rng = XorShiftRng::seed_from_u64(7);
        // Around each width the vector loop steps in, and the widths models use.
        for len in [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 100, 255, 256, 257, 1024] {
            let (a, b) = (vector(len, 1., &mut rng), vector(len, 1., &mut rng));
            let (got, expected) = (Distance::squared_sums(&a, &b), reference_sums(&a, &b));
            assert!(close(got.0, expected.0, 1e-5) && close(got.1, expected.1, 1e-5) && close(got.2, expected.2, 1e-5),
                    "length {}: {:?} against {:?}", len, got, expected);
        }
    }

    #[test]
    fn squared_sums_stop_at_the_shorter_vector() {
        let mut rng = XorShiftRng::seed_from_u64(8);
        let (a, b) = (vector(40, 1., &mut rng), vector(27, 1., &mut rng));
        let (got, expected) = (Distance::squared_sums(&a, &b), reference_sums(&a[..27], &b));
        assert!(close(got.0, expected.0, 1e-5) && close(got.1, expected.1, 1e-5) && close(got.2, expected.2, 1e-5));
        let swapped = Distance::squared_sums(&b, &a);
        assert!(close(swapped.0, expected.0, 1e-5) && close(swapped.1, expected.2, 1e-5));
    }

    /// The hyperbolic distance from f64 sums: what the vectorized path has to agree with.
    fn reference_poincare(c: f32, x: &[f32], y: &[f32]) -> f64 {
        let c = c as f64;
        let (diff2, xx, yy) = reference_sums(x, y);
        let u = (2. * c * diff2 / ((1. - c * xx) * (1. - c * yy)).max(1e-15)).max(1e-9);
        (u + (u * (u + 2.)).sqrt()).ln_1p() / c.sqrt()
    }

    #[test]
    fn poincare_distance_matches_f64_arithmetic_from_the_origin_to_the_edge() {
        let mut rng = XorShiftRng::seed_from_u64(9);
        for c in [0.3f32, 1., 2.5] {
            let curvature = Curvature::new(c).unwrap();
            let ball = PoincareBall::new(curvature, None).unwrap();
            let distance = Distance::Poincare(curvature);
            // Tangent scales from points at the origin to points pressed against the edge.
            for scale in [0.001f32, 0.05, 0.2, 0.5, 1.] {
                for dims in [3, 64, 256] {
                    let (mut x, mut y) = (vector(dims, scale, &mut rng), vector(dims, scale, &mut rng));
                    ball.exp0(&mut x);
                    ball.exp0(&mut y);
                    let (got, expected) = (distance.compute(&x, &y) as f64, reference_poincare(c, &x, &y));
                    assert!(close(got, expected, 1e-4), "c {} scale {} dims {}: {} against {}", c, scale, dims, got, expected);
                }
            }
        }
    }

    #[test]
    fn ranking_key_orders_pairs_as_the_distance_does() {
        let mut rng = XorShiftRng::seed_from_u64(10);
        let curvature = Curvature::new(0.3).unwrap();
        let ball = PoincareBall::new(curvature, None).unwrap();
        let mut query = vector(32, 0.3, &mut rng);
        ball.exp0(&mut query);
        for distance in [Distance::Poincare(curvature), Distance::Cosine, Distance::Euclidean, Distance::Dot] {
            let mut pairs: Vec<(f32, f32)> = (0..200).map(|_| {
                let mut other = vector(32, 0.3, &mut rng);
                ball.exp0(&mut other);
                (distance.ranking_key(&query, &other), distance.compute(&query, &other))
            }).collect();
            pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            assert!(pairs.windows(2).all(|w| w[0].1 <= w[1].1), "{:?}", distance);
        }
    }

    #[test]
    fn cosine_matches_its_scalar_form() {
        let mut rng = XorShiftRng::seed_from_u64(11);
        for len in [1, 8, 9, 256, 300] {
            let (a, b) = (vector(len, 1., &mut rng), vector(len, 1., &mut rng));
            let (got, expected) = (Distance::Cosine.compute(&a, &b), Distance::fast_cosine(&a, &b));
            assert!((got - expected).abs() < 1e-5, "length {}: {} against {}", len, got, expected);
        }
    }
}
