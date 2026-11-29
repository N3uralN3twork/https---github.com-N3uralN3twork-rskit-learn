use std::env;
use std::hint::black_box;
use std::process::Command;
use std::time::{Duration, Instant};

use ndarray::{Array1, Array2};
use rskit_learn::LinearRegression;

#[derive(Debug, Clone, Copy)]
struct Args {
    repeats: usize,
    warmups: usize,
    scale: f64,
    max_cases: Option<usize>,
    seed: u64,
}

#[derive(Debug, Clone, Copy)]
struct Case {
    name: &'static str,
    kind: &'static str,
    n_train: usize,
    n_pred: usize,
    n_features: usize,
    n_targets: usize,
    fit_intercept: bool,
    sample_weight: bool,
}

#[derive(Debug)]
struct CaseData {
    x_train: Array2<f64>,
    x_pred: Array2<f64>,
    y: Array2<f64>,
    sample_weight: Option<Array1<f64>>,
    n_train: usize,
    n_pred: usize,
    n_features: usize,
}

#[derive(Debug)]
struct ResultRow {
    case: Case,
    n_train: usize,
    n_pred: usize,
    n_features: usize,
    fit_median: Duration,
    pred_median: Duration,
    pred_rows_per_sec: f64,
}

const CASES: &[Case] = &[
    Case {
        name: "dense-small",
        kind: "dense",
        n_train: 300,
        n_pred: 1_000,
        n_features: 20,
        n_targets: 1,
        fit_intercept: true,
        sample_weight: false,
    },
    Case {
        name: "dense-tall",
        kind: "dense",
        n_train: 5_000,
        n_pred: 10_000,
        n_features: 50,
        n_targets: 1,
        fit_intercept: true,
        sample_weight: false,
    },
    Case {
        name: "dense-wide",
        kind: "dense",
        n_train: 700,
        n_pred: 2_000,
        n_features: 300,
        n_targets: 1,
        fit_intercept: true,
        sample_weight: false,
    },
    Case {
        name: "dense-multitarget",
        kind: "dense",
        n_train: 3_000,
        n_pred: 6_000,
        n_features: 80,
        n_targets: 8,
        fit_intercept: true,
        sample_weight: false,
    },
    Case {
        name: "dense-weighted",
        kind: "dense",
        n_train: 3_000,
        n_pred: 6_000,
        n_features: 60,
        n_targets: 1,
        fit_intercept: true,
        sample_weight: true,
    },
];

const UNSUPPORTED_PYTHON_CASES: &[&str] = &[
    "dense-positive (positive=True/NNLS is not implemented)",
    "sparse-tall (sparse inputs are not implemented)",
    "sparse-multitarget (sparse inputs are not implemented)",
];

fn main() {
    let args = parse_args().unwrap_or_else(|message| {
        eprintln!("{message}");
        eprintln!();
        print_usage();
        std::process::exit(2);
    });
    let cases = if let Some(max_cases) = args.max_cases {
        &CASES[..max_cases.min(CASES.len())]
    } else {
        CASES
    };

    print_versions();
    let rows: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(index, case)| run_case(*case, &args, args.seed + index as u64))
        .collect();
    print_results(&rows);
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        repeats: 5,
        warmups: 1,
        scale: 1.0,
        max_cases: None,
        seed: 13,
    };
    let mut raw = env::args().skip(1);
    while let Some(flag) = raw.next() {
        match flag.as_str() {
            "--repeats" => args.repeats = parse_next(&mut raw, "--repeats")?,
            "--warmups" => args.warmups = parse_next(&mut raw, "--warmups")?,
            "--scale" => args.scale = parse_next(&mut raw, "--scale")?,
            "--max-cases" => args.max_cases = Some(parse_next(&mut raw, "--max-cases")?),
            "--seed" => args.seed = parse_next(&mut raw, "--seed")?,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--threads" | "--n-jobs" => {
                let _ = raw
                    .next()
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                eprintln!(
                    "{flag} is accepted for Python CLI parity but ignored by this Rust runner"
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if args.repeats == 0 {
        return Err("--repeats must be greater than zero".into());
    }
    if args.scale <= 0.0 || !args.scale.is_finite() {
        return Err("--scale must be a positive finite number".into());
    }
    Ok(args)
}

fn parse_next<T>(raw: &mut impl Iterator<Item = String>, flag: &str) -> Result<T, String>
where
    T: std::str::FromStr,
{
    raw.next()
        .ok_or_else(|| format!("{flag} requires a value"))?
        .parse()
        .map_err(|_| format!("invalid value for {flag}"))
}

fn print_usage() {
    println!(
        "Usage: cargo run --release --bin benchmark_linear_regression -- \
         [--repeats N] [--warmups N] [--scale FLOAT] [--max-cases N] [--seed N]"
    );
}

fn print_versions() {
    println!("Rust:         {}", rust_version());
    println!("rskit-learn:  {}", env!("CARGO_PKG_VERSION"));
    println!("ndarray:      0.16");
    println!("nalgebra:     0.33");
    println!();
}

fn rust_version() -> String {
    Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|version| version.trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn run_case(case: Case, args: &Args, seed: u64) -> ResultRow {
    let data = make_case_data(case, args.scale, seed);

    let fit_timings = timed(args.repeats, args.warmups, || {
        let model = fit_once(case, &data);
        black_box(model);
    });
    let model = fit_once(case, &data);

    let predict_timings = timed(args.repeats, args.warmups, || {
        let prediction = model
            .predict(data.x_pred.view())
            .expect("prediction should succeed for generated benchmark data");
        black_box(prediction);
    });
    let fit_median = median(fit_timings);
    let pred_median = median(predict_timings);
    let pred_rows_per_sec = if pred_median.is_zero() {
        f64::INFINITY
    } else {
        data.n_pred as f64 / pred_median.as_secs_f64()
    };

    ResultRow {
        case,
        n_train: data.n_train,
        n_pred: data.n_pred,
        n_features: data.n_features,
        fit_median,
        pred_median,
        pred_rows_per_sec,
    }
}

fn fit_once(case: Case, data: &CaseData) -> LinearRegression {
    let mut model = LinearRegression::new().with_fit_intercept(case.fit_intercept);
    if case.n_targets == 1 {
        let y = data.y.column(0);
        if let Some(sample_weight) = data.sample_weight.as_ref() {
            model
                .fit_weighted(data.x_train.view(), y, sample_weight.view())
                .expect("fit should succeed for generated benchmark data");
        } else {
            model
                .fit(data.x_train.view(), y)
                .expect("fit should succeed for generated benchmark data");
        }
    } else {
        model
            .fit_multi(
                data.x_train.view(),
                data.y.view(),
                data.sample_weight.as_ref().map(Array1::view),
            )
            .expect("fit should succeed for generated benchmark data");
    }
    black_box(model)
}

fn timed(repeats: usize, warmups: usize, mut callback: impl FnMut()) -> Vec<Duration> {
    for _ in 0..warmups {
        callback();
    }
    (0..repeats)
        .map(|_| {
            let start = Instant::now();
            callback();
            start.elapsed()
        })
        .collect()
}

fn median(mut timings: Vec<Duration>) -> Duration {
    timings.sort_unstable();
    let midpoint = timings.len() / 2;
    if timings.len().is_multiple_of(2) {
        Duration::from_secs_f64(
            (timings[midpoint - 1].as_secs_f64() + timings[midpoint].as_secs_f64()) / 2.0,
        )
    } else {
        timings[midpoint]
    }
}

fn print_results(rows: &[ResultRow]) {
    let header = concat!(
        "case                 kind      train    pred features targets options",
        "          fit ms   pred ms  pred rows/s"
    );
    println!("{header}");
    println!("{}", "-".repeat(header.len()));
    for row in rows {
        let options = options_text(row.case);
        println!(
            "{:<20} {:<7} {:>7} {:>7} {:>8} {:>7} {:<14} {:>9.3} {:>9.3} {:>12}",
            row.case.name,
            row.case.kind,
            row.n_train,
            row.n_pred,
            row.n_features,
            row.case.n_targets,
            options,
            duration_ms(row.fit_median),
            duration_ms(row.pred_median),
            format_rows_per_sec(row.pred_rows_per_sec),
        );
    }
    println!();
    println!("fit/predict columns report medians; rerun with --repeats for tighter numbers.");
    println!(
        "Unsupported Python cases omitted: {}.",
        UNSUPPORTED_PYTHON_CASES.join("; ")
    );
}

fn options_text(case: Case) -> &'static str {
    if case.sample_weight {
        "weighted"
    } else if !case.fit_intercept {
        "no-intercept"
    } else {
        "-"
    }
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn format_rows_per_sec(value: f64) -> String {
    if value.is_infinite() {
        return "inf".into();
    }
    let rounded = value.round() as u64;
    let digits = rounded.to_string();
    let mut rendered = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, byte) in digits.bytes().rev().enumerate() {
        if index > 0 && index % 3 == 0 {
            rendered.push(',');
        }
        rendered.push(byte as char);
    }
    rendered.chars().rev().collect()
}

fn make_case_data(case: Case, scale: f64, seed: u64) -> CaseData {
    let mut rng = SimpleRng::new(seed);
    let n_train = scaled(case.n_train, scale, 20);
    let n_pred = scaled(case.n_pred, scale, 20);
    let n_features = scaled(case.n_features, scale, 2);
    let coef = Array2::from_shape_fn((n_features, case.n_targets), |_| rng.standard_normal());
    let intercept = Array1::from_shape_fn(case.n_targets, |_| rng.standard_normal());
    let x_train = Array2::from_shape_fn((n_train, n_features), |_| rng.standard_normal());
    let x_pred = Array2::from_shape_fn((n_pred, n_features), |_| rng.standard_normal());
    let mut y = x_train.dot(&coef);
    for mut row in y.rows_mut() {
        row += &intercept;
    }
    y += &Array2::from_shape_fn((n_train, case.n_targets), |_| 0.01 * rng.standard_normal());
    let sample_weight = if case.sample_weight {
        Some(Array1::from_shape_fn(n_train, |_| rng.uniform(0.25, 2.0)))
    } else {
        None
    };

    CaseData {
        x_train,
        x_pred,
        y,
        sample_weight,
        n_train,
        n_pred,
        n_features,
    }
}

fn scaled(value: usize, scale: f64, minimum: usize) -> usize {
    ((value as f64 * scale).round() as usize).max(minimum)
}

#[derive(Debug, Clone)]
struct SimpleRng {
    state: u64,
    cached_normal: Option<f64>,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.max(1),
            cached_normal: None,
        }
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.cached_normal.take() {
            return value;
        }
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        let first = radius * angle.cos();
        let second = radius * angle.sin();
        self.cached_normal = Some(second);
        first
    }

    fn next_f64(&mut self) -> f64 {
        let value = self.next_u64() >> 11;
        value as f64 / ((1_u64 << 53) as f64)
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        self.state
    }
}
