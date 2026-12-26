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

Still to do:

- saving to disk
- HNSW
- filtering by metadata

## Build

    cargo build
    cargo test

## License

MIT
