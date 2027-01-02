# vector-db

A small vector database in Rust, built to understand how nearest neighbour
search works.

The flat index keeps everything in memory and compares the query with every
vector. That is exact, and what the faster index is measured against.

    let mut index = FlatIndex::new(3, Metric::Cosine);
    index.insert(1, &[1.0, 0.0, 0.0]);
    index.insert(2, &[0.0, 1.0, 0.0]);
    let hits = index.search(&[0.9, 0.1, 0.0], 1);

An index can be written to a file and read back. The file has a checksum, so a
damaged one gives an error instead of wrong results.

    index.save("vectors.idx")?;
    let index = FlatIndex::load("vectors.idx")?;

The graph index links each vector to some of its neighbours and follows the
links towards the query. It is faster but can miss a neighbour; the last
argument of `search` trades speed for accuracy.

    let mut index = GraphIndex::new(3, Metric::L2, 16);
    index.insert(1, &[1.0, 0.0, 0.0]);
    let hits = index.search(&[0.9, 0.1, 0.0], 1, 50);

With 20000 random vectors of 32 dimensions and a value of 50 it found 91% of
the 10 nearest neighbours, in about a fifth of the time. If many vectors are
identical, it only finds a few of the copies.

Still to do:

- the upper layers of HNSW
- removing vectors from the graph index, saving it
- filtering by metadata

## Build

    cargo build
    cargo test

## License

MIT
