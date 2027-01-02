use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use crate::{Hit, Metric};

// How many candidates an insert looks at. More makes a better graph, slower.
const EF_INSERT: usize = 100;

/// Links every vector to some of its neighbours and searches by walking the
/// links towards the query. Approximate: it can miss a neighbour.
///
/// This is the bottom layer of HNSW, the layers above are still missing.
pub struct GraphIndex {
    dim: usize,
    metric: Metric,
    m: usize,
    ids: Vec<u64>,
    known: HashSet<u64>,
    data: Vec<f32>,
    // Rows, not ids.
    links: Vec<Vec<u32>>,
}

impl GraphIndex {
    /// A new vector gets up to `m` links, later ones can raise that to `2 * m`.
    pub fn new(dim: usize, metric: Metric, m: usize) -> Self {
        assert!(dim > 0, "vectors need at least one dimension");
        assert!(m > 1, "a graph needs at least two links per vector");
        Self {
            dim,
            metric,
            m,
            ids: Vec::new(),
            known: HashSet::new(),
            data: Vec::new(),
            links: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Panics if the id is taken, vectors can't be replaced yet.
    pub fn insert(&mut self, id: u64, vector: &[f32]) {
        self.check_dim(vector);
        assert!(self.known.insert(id), "id {id} is already in the index");

        let near = self.nearest_rows(vector, EF_INSERT);
        let links = self.pick_links(near, self.m);
        let row = self.ids.len() as u32;
        self.ids.push(id);
        self.data.extend_from_slice(vector);
        for &other in &links {
            self.links[other as usize].push(row);
            if self.links[other as usize].len() > 2 * self.m {
                self.shrink_links(other);
            }
        }
        self.links.push(links);
    }

    /// The k closest vectors it can find, closest first. `ef` is how many
    /// candidates to keep along the way: higher finds more and takes longer.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<Hit> {
        self.check_dim(query);
        if k == 0 {
            return Vec::new();
        }
        let mut hits = self.nearest_rows(query, ef.max(k));
        for hit in &mut hits {
            hit.id = self.ids[hit.id as usize];
        }
        // Ties were ordered by row so far.
        hits.sort();
        hits.truncate(k);
        hits
    }

    /// The hits carry rows instead of ids.
    fn nearest_rows(&self, query: &[f32], ef: usize) -> Vec<Hit> {
        if self.is_empty() {
            return Vec::new();
        }
        let hit = |row: u32| Hit {
            id: row as u64,
            distance: self.metric.distance(query, self.vector(row)),
        };
        let start = hit(0);
        let mut seen = vec![false; self.len()];
        seen[0] = true;
        let mut open = BinaryHeap::from([Reverse(start)]);
        let mut best = BinaryHeap::from([start]);
        while let Some(Reverse(current)) = open.pop() {
            if best.len() == ef && current > *best.peek().unwrap() {
                break;
            }
            for &row in &self.links[current.id as usize] {
                if std::mem::replace(&mut seen[row as usize], true) {
                    continue;
                }
                let next = hit(row);
                if best.len() < ef || next < *best.peek().unwrap() {
                    open.push(Reverse(next));
                    best.push(next);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        best.into_sorted_vec()
    }

    /// Skips candidates at least as close to an already picked one. With only the
    /// nearest, a cluster would link to itself and lose touch with the rest.
    fn pick_links(&self, candidates: Vec<Hit>, max: usize) -> Vec<u32> {
        let mut picked: Vec<u32> = Vec::with_capacity(max);
        for candidate in candidates {
            if picked.len() == max {
                break;
            }
            let row = candidate.id as u32;
            let covered = picked
                .iter()
                .any(|&other| self.distance(row, other) <= candidate.distance);
            if !covered {
                picked.push(row);
            }
        }
        picked
    }

    fn shrink_links(&mut self, row: u32) {
        let mut candidates: Vec<Hit> = self.links[row as usize]
            .iter()
            .map(|&other| Hit {
                id: other as u64,
                distance: self.distance(row, other),
            })
            .collect();
        candidates.sort();
        self.links[row as usize] = self.pick_links(candidates, 2 * self.m);
    }

    fn distance(&self, a: u32, b: u32) -> f32 {
        self.metric.distance(self.vector(a), self.vector(b))
    }

    fn vector(&self, row: u32) -> &[f32] {
        &self.data[row as usize * self.dim..][..self.dim]
    }

    fn check_dim(&self, vector: &[f32]) {
        assert_eq!(vector.len(), self.dim, "wrong number of dimensions");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FlatIndex;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1 << 24) as f32
        }

        fn vector(&mut self, offset: f32) -> Vec<f32> {
            (0..8).map(|_| offset + self.next()).collect()
        }
    }

    /// Share of the true 10 nearest neighbours that the graph finds.
    fn recall(metric: Metric, vectors: &[Vec<f32>], queries: &[Vec<f32>]) -> f32 {
        let mut flat = FlatIndex::new(8, metric);
        let mut graph = GraphIndex::new(8, metric, 8);
        for (id, vector) in vectors.iter().enumerate() {
            flat.insert(id as u64, vector);
            graph.insert(id as u64, vector);
        }
        let mut found = 0;
        for query in queries {
            let hits = graph.search(query, 10, 50);
            assert!(hits.is_sorted());
            let exact = flat.search(query, 10);
            found += exact.iter().filter(|hit| hits.contains(hit)).count();
        }
        found as f32 / (10 * queries.len()) as f32
    }

    #[test]
    fn finds_most_of_what_the_flat_index_finds() {
        let mut random = Random(1);
        let vectors: Vec<_> = (0..2000).map(|_| random.vector(-0.5)).collect();
        let queries: Vec<_> = (0..50).map(|_| random.vector(-0.5)).collect();
        for metric in [Metric::L2, Metric::Cosine] {
            let recall = recall(metric, &vectors, &queries);
            assert!(recall > 0.95, "{metric:?}: {recall}");
        }
    }

    #[test]
    fn clusters_stay_connected() {
        let mut random = Random(2);
        let mut vectors = Vec::new();
        let mut queries = Vec::new();
        for cluster in 0..5 {
            let offset = cluster as f32 * 100.0;
            vectors.extend((0..200).map(|_| random.vector(offset)));
            queries.extend((0..10).map(|_| random.vector(offset)));
        }
        let recall = recall(Metric::L2, &vectors, &queries);
        assert!(recall > 0.95, "{recall}");
    }

    #[test]
    fn small_graphs() {
        let mut graph = GraphIndex::new(2, Metric::L2, 4);
        assert!(graph.search(&[0.0, 0.0], 3, 10).is_empty());
        for id in [30, 10, 20] {
            graph.insert(id, &[id as f32, 0.0]);
        }
        assert_eq!(graph.len(), 3);
        assert!(graph.search(&[0.0, 0.0], 0, 10).is_empty());
        let hits = graph.search(&[11.0, 0.0], 5, 1);
        let ids: Vec<u64> = hits.iter().map(|hit| hit.id).collect();
        assert_eq!(ids, [10, 20, 30]);
    }

    #[test]
    fn links_stay_limited() {
        let mut random = Random(3);
        let mut graph = GraphIndex::new(8, Metric::L2, 4);
        for id in 0..500 {
            graph.insert(id, &random.vector(0.0));
        }
        assert!(graph.links.iter().all(|links| links.len() <= 8));
    }

    #[test]
    fn copies_do_not_hide_other_vectors() {
        let mut graph = GraphIndex::new(2, Metric::L2, 4);
        for id in 0..50 {
            graph.insert(id, &[1.0, 1.0]);
        }
        graph.insert(50, &[5.0, 5.0]);
        assert_eq!(graph.search(&[5.0, 5.0], 1, 10)[0].id, 50);
    }

    #[test]
    #[should_panic(expected = "id 1 is already in the index")]
    fn duplicate_id_panics() {
        let mut graph = GraphIndex::new(1, Metric::L2, 4);
        graph.insert(1, &[0.0]);
        graph.insert(1, &[1.0]);
    }
}
