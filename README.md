# vector-db

A small vector database in Rust, built to understand how nearest neighbour
search works.

So far there is a flat index: it keeps everything in memory and compares the
query with every vector. That is exact, and what a faster index will have to be
measured against.

    let mut index = FlatIndex::new(3, Metric::Cosine);
    index.insert(1, &[1.0, 0.0, 0.0]);
    index.insert(2, &[0.0, 1.0, 0.0]);
    let hits = index.search(&[0.9, 0.1, 0.0], 1);

An index can be written to a file and read back. The file has a checksum, so a
damaged one gives an error instead of wrong results.

    index.save("vectors.idx")?;
    let index = FlatIndex::load("vectors.idx")?;

Still to do:

- HNSW
- filtering by metadata

## Build

    cargo build
    cargo test

## License

MIT
