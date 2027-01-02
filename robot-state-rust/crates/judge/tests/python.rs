//! Steps and rules beside Python's, on real network outputs made by compile/example.py. JUDGE_EXAMPLES: the files without their endings, separated by spaces.
use judge::{
    line::DepthLine,
    rules::{report, Guess, Tracks},
    speed::SpeedGate,
    spin::SpinFilter,
    Keep, Rows, Seen, ROW, SLOTS,
};
use std::collections::HashMap;
use tch::Tensor;

fn near(what: &str, t: usize, got: &[f32], want: &[f32], worst: &mut HashMap<String, f32>) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        let w = worst.entry(what.into()).or_default();
        *w = w.max(d);
        assert!(
            d < 2e-3,
            "{what}, picture {t}, value {i}: {g} is not {}",
            want[i]
        );
    }
}

#[test]
#[ignore = "needs JUDGE_EXAMPLES"]
fn same_as_python() {
    let names = std::env::var("JUDGE_EXAMPLES").expect("JUDGE_EXAMPLES");
    let (mut worst, mut reported) = (HashMap::new(), 0);
    for name in names.split_whitespace() {
        let all: HashMap<String, Tensor> = Tensor::read_safetensors(format!("{name}.safetensors"))
            .unwrap()
            .into_iter()
            .collect();
        let list = |k: &str, t: usize| {
            Vec::<f32>::try_from(all[k].get(t as i64).contiguous().view(-1)).unwrap()
        };
        let said: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(format!("{name}.json")).unwrap()).unwrap();
        let (mut a, mut sa, mut b, mut sb, mut g, mut tracks) = (
            DepthLine::new(false),
            SpinFilter::default(),
            DepthLine::new(true),
            SpinFilter::default(),
            SpeedGate::default(),
            Tracks::default(),
        );
        for t in 0..all["rows"].size()[0] as usize {
            let (depth, cam, rot, ego, flat) = (
                list("depth", t),
                list("cam", t),
                list("rot", t),
                list("ego", t),
                list("rows", t),
            );
            let s = Seen {
                depth: &depth,
                cam: cam.try_into().unwrap(),
                rot: std::array::from_fn(|i| std::array::from_fn(|j| rot[3 * i + j])),
                ego: ego.try_into().unwrap(),
                dt: list("dt", t)[0],
            };
            let rows: Rows = std::array::from_fn(|r| std::array::from_fn(|c| flat[r * ROW + c]));
            let k = Vec::<i64>::try_from(all["keep"].get(t as i64)).unwrap();
            let keep: Keep = std::array::from_fn(|i| k[i] as usize);
            let who = tracks.step(&rows, &keep);
            let x = a.step(&rows, &keep, &s);
            let y = sa.step(&x, &keep, &s);
            let p = b.step(&rows, &keep, &s);
            let q = sb.step(&p, &keep, &s);
            let w = g.step(&q, &keep, &s, &b);
            for (k, v) in [
                ("line16", &x),
                ("spin16", &y),
                ("line20", &p),
                ("spin20", &q),
                ("speed20", &w),
            ] {
                near(k, t, v.as_flattened(), &list(k, t), &mut worst);
            }
            let ours: [Vec<Guess>; 3] = [
                report(&x, &who, None),
                report(&x, &who, Some(&a.there)),
                report(&w, &who, Some(&b.there)),
            ];
            for (ours, theirs) in ours.iter().zip(said[t].as_array().unwrap()) {
                let theirs = theirs.as_array().unwrap();
                assert_eq!(ours.len(), theirs.len(), "robots in picture {t}");
                for (o, p) in ours.iter().zip(theirs) {
                    assert_eq!(o.track, p["track"].as_i64().unwrap());
                    let state: Vec<f32> = p["state"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect();
                    near("guess", t, &o.state, &state, &mut worst);
                    near(
                        "confidence",
                        t,
                        &[o.conf],
                        &[p["conf"].as_f64().unwrap() as f32],
                        &mut worst,
                    );
                    reported += 1;
                }
            }
        }
    }
    assert!(reported > 0 && SLOTS == 16);
    println!("{reported} robots compared; largest differences {worst:?}");
}
