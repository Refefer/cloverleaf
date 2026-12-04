use criterion::{criterion_group, criterion_main, Criterion};
use rand::prelude::*;
use rand_distr::{Distribution, StandardNormal};
use rand_xorshift::XorShiftRng;
use std::hint::black_box;

use cloverleaf::embeddings::Entity;
use cloverleaf::geometry::{Curvature, PoincareBall};
use cloverleaf::{Distance, EmbeddingStore};

const SEED: u64 = 2022341;
const DIMS: usize = 256;
const NODES: usize = 100_000;

/// Points of the Poincaré ball, as a model produces them: tangent vectors mapped in.
fn ball_points(nodes: usize, curvature: f32, rng: &mut impl Rng) -> Vec<f32> {
    let ball = PoincareBall::new(Curvature::new(curvature).unwrap(), None).unwrap();
    let mut points = Vec::with_capacity(nodes * DIMS);
    for _ in 0..nodes {
        let scale = rng.gen_range(0.02f32..0.2);
        let mut point: Vec<f32> = (0..DIMS).map(|_| { let v: f32 = StandardNormal.sample(rng); v * scale }).collect();
        ball.exp0(&mut point);
        points.extend(point);
    }
    points
}

fn distances(c: &mut Criterion) {
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let points = ball_points(2, 0.3, &mut rng);
    let (x, y) = points.split_at(DIMS);
    let poincare = Distance::Poincare(Curvature::new(0.3).unwrap());
    c.bench_function("poincare distance, 256 dims", |b| b.iter(|| poincare.compute(black_box(x), black_box(y))));
    c.bench_function("cosine distance, 256 dims", |b| b.iter(|| Distance::Cosine.compute(black_box(x), black_box(y))));
}

fn scans(c: &mut Criterion) {
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let points = ball_points(NODES + 1, 0.3, &mut rng);
    let query = points[NODES * DIMS..].to_vec();
    let nodes = points[..NODES * DIMS].to_vec();
    let mut group = c.benchmark_group("nearest 10 of 100,000 nodes, 256 dims");
    group.sample_size(30);
    for (name, distance) in [("poincare", Distance::Poincare(Curvature::new(0.3).unwrap())), ("cosine", Distance::Cosine)] {
        let store = EmbeddingStore::new_with_vec(NODES, DIMS, distance, nodes.clone()).unwrap();
        group.bench_function(name, |b| b.iter(|| store.nearest_neighbor(&Entity::Embedding(black_box(&query)), 10, |_| true)));
    }
    group.finish();
}

criterion_group!(benches, distances, scans);
criterion_main!(benches);
