//! Benchmark worker. The controller supplies the same input file to both implementations.

use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::Instant;

use ndarray::{Array1, Array2, s};
use rskit_learn::{RandomForestClassifier, RandomForestOptions, TreeOptions};
use serde_json::{Value, json};

struct Dataset {
    x: Array2<f32>,
    y: Array1<i64>,
    test: Array2<f32>,
    seed: u32,
}

fn values<const N: usize, T>(bytes: &[u8], decode: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes
        .chunks_exact(N)
        .map(|chunk| decode(chunk.try_into().unwrap()))
        .collect()
}

fn load(path: &str) -> Dataset {
    let bytes = std::fs::read(path).expect("read dataset");
    let header = values(&bytes[..16], u32::from_le_bytes);
    let (rows, columns, test_rows) = (header[0] as usize, header[1] as usize, header[2] as usize);
    let x_end = 16 + rows * columns * 4;
    let y_end = x_end + rows * 8;
    assert_eq!(bytes.len(), y_end + test_rows * columns * 4);
    Dataset {
        x: Array2::from_shape_vec(
            (rows, columns),
            values(&bytes[16..x_end], f32::from_le_bytes),
        )
        .unwrap(),
        y: Array1::from_vec(values(&bytes[x_end..y_end], i64::from_le_bytes)),
        test: Array2::from_shape_vec(
            (test_rows, columns),
            values(&bytes[y_end..], f32::from_le_bytes),
        )
        .unwrap(),
        seed: header[3],
    }
}

fn repetitions<T>(repeat: usize, mut operation: impl FnMut() -> T) -> Vec<u128> {
    (0..repeat)
        .map(|_| {
            let start = Instant::now();
            let result = black_box(operation());
            let elapsed = start.elapsed().as_nanos();
            drop(result);
            elapsed
        })
        .collect()
}

fn run(dataset: &Dataset, options: RandomForestOptions, verify: bool) -> Value {
    let mut forest = RandomForestClassifier::new().with_options(options);
    let start = Instant::now();
    forest.fit(dataset.x.view(), dataset.y.view()).unwrap();
    let fit_ns = start.elapsed().as_nanos();
    let batch = dataset.test.view();
    if verify {
        return json!({
            "classes": forest.classes().unwrap(),
            "predict": forest.predict(batch).unwrap().as_slice().unwrap(),
            "predict_proba": forest.predict_proba(batch).unwrap().as_slice().unwrap(),
        });
    }
    let single = batch.slice(s![..1, ..]);
    json!({
        "fit_ns": fit_ns,
        "predict_one_ns": repetitions(21, || forest.predict(single).unwrap()),
        "predict_proba_one_ns": repetitions(21, || forest.predict_proba(single).unwrap()),
        "predict_batch_ns": repetitions(3, || forest.predict(batch).unwrap()),
        "predict_proba_batch_ns": repetitions(3, || forest.predict_proba(batch).unwrap()),
    })
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let dataset = load(&args[1]);
    let defaults = RandomForestOptions::default();
    let options = RandomForestOptions {
        workers: args[2].parse().expect("invalid worker count"),
        tree: TreeOptions {
            seed: dataset.seed,
            ..defaults.tree
        },
        ..defaults
    };
    let mut output = io::stdout().lock();
    for command in io::stdin().lock().lines() {
        let response = match command?.as_str() {
            "verify" => run(&dataset, options, true),
            "fit" => run(&dataset, options, false),
            command => panic!("unknown benchmark command {command}"),
        };
        writeln!(output, "{response}")?;
        output.flush()?;
    }
    Ok(())
}
