use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::metric::Metric;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub id: u64,
    pub distance: f32,
}

impl Eq for Hit {}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        // The id breaks ties, otherwise equal distances come out in random order.
        self.distance
            .total_cmp(&other.distance)
            .then(self.id.cmp(&other.id))
    }
}

impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compares the query with every vector. Slow but exact, the baseline for
/// anything approximate.
pub struct FlatIndex {
    pub(crate) dim: usize,
    pub(crate) metric: Metric,
    pub(crate) ids: Vec<u64>,
    // All vectors back to back, row i belongs to ids[i].
    pub(crate) data: Vec<f32>,
    pub(crate) rows: HashMap<u64, usize>,
}

impl FlatIndex {
    pub fn new(dim: usize, metric: Metric) -> Self {
        assert!(dim > 0, "vectors need at least one dimension");
        Self {
            dim,
            metric,
            ids: Vec::new(),
            data: Vec::new(),
            rows: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Adds a vector or replaces the one stored under this id.
    pub fn insert(&mut self, id: u64, vector: &[f32]) {
        self.check_dim(vector);
        if let Some(&row) = self.rows.get(&id) {
            self.data[row * self.dim..][..self.dim].copy_from_slice(vector);
            return;
        }
        self.rows.insert(id, self.ids.len());
        self.ids.push(id);
        self.data.extend_from_slice(vector);
    }

    pub fn remove(&mut self, id: u64) -> bool {
        let Some(row) = self.rows.remove(&id) else {
            return false;
        };
        // Move the last row into the gap.
        let last = self.ids.len() - 1;
        self.ids.swap_remove(row);
        self.data.copy_within(last * self.dim.., row * self.dim);
        self.data.truncate(last * self.dim);
        if row != last {
            self.rows.insert(self.ids[row], row);
        }
        true
    }

    pub fn get(&self, id: u64) -> Option<&[f32]> {
        let row = *self.rows.get(&id)?;
        Some(&self.data[row * self.dim..][..self.dim])
    }

    /// The k closest vectors, closest first.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        self.check_dim(query);
        if k == 0 {
            return Vec::new();
        }
        // Max-heap of the best k so far, the worst one sits on top.
        let mut best = BinaryHeap::new();
        for (&id, vector) in self.ids.iter().zip(self.data.chunks_exact(self.dim)) {
            let hit = Hit {
                id,
                distance: self.metric.distance(query, vector),
            };
            if best.len() < k {
                best.push(hit);
            } else if hit < *best.peek().unwrap() {
                best.pop();
                best.push(hit);
            }
        }
        best.into_sorted_vec()
    }

    fn check_dim(&self, vector: &[f32]) {
        assert_eq!(vector.len(), self.dim, "wrong number of dimensions");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(hits: &[Hit]) -> Vec<u64> {
        hits.iter().map(|h| h.id).collect()
    }

    fn line() -> FlatIndex {
        let mut index = FlatIndex::new(2, Metric::L2);
        for i in 0..5 {
            index.insert(i, &[i as f32, 0.0]);
        }
        index
    }

    #[test]
    fn closest_first() {
        let hits = line().search(&[2.9, 0.0], 3);
        assert_eq!(ids(&hits), [3, 2, 4]);
        assert!(hits[0].distance < hits[1].distance);
    }

    #[test]
    fn ties_go_to_the_smaller_id() {
        assert_eq!(ids(&line().search(&[2.0, 0.0], 2)), [2, 1]);
    }

    #[test]
    fn k_can_be_zero_or_too_large() {
        assert!(line().search(&[0.0, 0.0], 0).is_empty());
        assert_eq!(line().search(&[0.0, 0.0], 100).len(), 5);
    }

    #[test]
    fn insert_replaces() {
        let mut index = line();
        index.insert(0, &[9.0, 9.0]);
        assert_eq!(index.len(), 5);
        assert_eq!(index.get(0), Some(&[9.0, 9.0][..]));
    }

    #[test]
    fn remove_keeps_the_other_rows_intact() {
        let mut index = line();
        assert!(index.remove(1));
        assert!(!index.remove(1));
        assert!(index.remove(3));
        assert_eq!(index.get(1), None);
        for i in [0, 2, 4] {
            assert_eq!(index.get(i), Some(&[i as f32, 0.0][..]));
        }
        assert_eq!(ids(&index.search(&[4.0, 0.0], 5)), [4, 2, 0]);
        for i in [4, 0, 2] {
            assert!(index.remove(i));
        }
        assert!(index.is_empty());
    }

    #[test]
    #[should_panic(expected = "wrong number of dimensions")]
    fn wrong_dimension_panics() {
        line().search(&[1.0], 1);
    }
}
