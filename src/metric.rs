#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Squared euclidean distance. Same order as the real one, without the root.
    L2,
    /// 1 - cosine similarity, so smaller is closer here too.
    Cosine,
}

impl Metric {
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::L2 => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
            Metric::Cosine => {
                let norms = (dot(a, a) * dot(b, b)).sqrt();
                // The zero vector points nowhere, treat it as unrelated to everything.
                if norms == 0.0 {
                    1.0
                } else {
                    1.0 - dot(a, b) / norms
                }
            }
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_is_squared() {
        assert_eq!(Metric::L2.distance(&[0.0, 0.0], &[3.0, 4.0]), 25.0);
    }

    #[test]
    fn cosine_ignores_length() {
        let d = |a: &[f32], b: &[f32]| Metric::Cosine.distance(a, b);
        assert!(d(&[1.0, 2.0], &[10.0, 20.0]).abs() < 1e-6);
        assert!((d(&[1.0, 0.0], &[0.0, 5.0]) - 1.0).abs() < 1e-6);
        assert!((d(&[1.0, 0.0], &[-2.0, 0.0]) - 2.0).abs() < 1e-6);
        assert_eq!(d(&[0.0, 0.0], &[1.0, 0.0]), 1.0);
    }
}
