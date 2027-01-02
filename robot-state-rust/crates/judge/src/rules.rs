//! Which rows are reported, and under which names. `score.py`.
use crate::{sigmoid, Keep, Rows, CLS, CONF, ROW, SLOTS};
use std::{
    collections::HashMap,
    f32::consts::{FRAC_PI_2, PI, TAU},
};

/// Confidence from which a row counts.
const THRESHOLD: f32 = 0.3;
/// m; two rows nearer than TOUCH are one robot, and nearer than APART unless their names clearly differ.
const TOUCH: f32 = 0.3;
const APART: f32 = 0.5;
/// Logit from which a number and colour are read clearly.
const CLEAR: f32 = 1.4;
/// m, m, and confidence without and with depth there: a part of a near robot read as a far one.
const BEHIND: f32 = 0.5;
const ASIDE: f32 = 0.1;
const SURE_BEHIND: f32 = 0.6;
const SURE_SEEN: f32 = 0.45;
/// m, confidence: a second copy of a surer robot.
const CROWDED: f32 = 0.9;
const SURE_CROWDED: f32 = 0.5;

/// Names for the network's memory slots: a slot that carries on keeps its name.
#[derive(Default)]
pub struct Tracks {
    names: Option<[i64; SLOTS]>,
    next: i64,
    /// Of each name, pictures it was sure in a row.
    age: HashMap<i64, u32>,
}

impl Tracks {
    /// Name and age of each row.
    pub fn step(&mut self, rows: &Rows, keep: &Keep) -> [(i64, u32); SLOTS] {
        let names = keep.map(|k| match self.names {
            Some(names) if k < SLOTS => names[k],
            _ => {
                self.next += 1;
                self.next - 1
            }
        });
        self.names = Some(names);
        let sure = names
            .iter()
            .zip(rows)
            .filter(|(_, r)| sigmoid(r[CONF]) > THRESHOLD);
        self.age = sure
            .map(|(n, _)| (*n, self.age.get(n).unwrap_or(&0) + 1))
            .collect();
        names.map(|n| (n, *self.age.get(&n).unwrap_or(&0)))
    }
}

/// One robot as reported.
pub struct Guess {
    /// x y z, v3, a3, yaw, yaw_rate, r, dz, other_r
    pub state: [f32; 14],
    pub conf: f32,
    pub track: i64,
}

struct One<'a> {
    row: &'a [f32; ROW],
    conf: f32,
    track: i64,
    age: u32,
    there: bool,
}

fn gap(a: &One, b: &One) -> f32 {
    (0..3).map(|i| (a.row[i] - b.row[i]).powi(2)).sum()
}

fn same_robot(a: &One, b: &One) -> bool {
    let name = |o: &One| {
        o.row[CLS..]
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m })
    };
    let ((a_name, a_top), (b_name, b_top), d) = (name(a), name(b), gap(a, b));
    d < TOUCH * TOUCH
        || (d < APART * APART && !(a_top > CLEAR && b_top > CLEAR && a_name != b_name))
}

/// `there`: whether depth shows something at each row's distance. None: the rules before v14, which don't ask and keep crowded rows.
pub fn report(
    rows: &Rows,
    names: &[(i64, u32); SLOTS],
    there: Option<&[bool; SLOTS]>,
) -> Vec<Guess> {
    let all = rows
        .iter()
        .zip(names)
        .enumerate()
        .map(|(i, (row, &(track, age)))| One {
            row,
            conf: sigmoid(row[CONF]),
            track,
            age,
            there: there.is_some_and(|t| t[i]),
        });
    let all: Vec<One> = all.filter(|o| o.conf > THRESHOLD).collect();
    let mut order: Vec<usize> = (0..all.len()).collect();
    let rank = |i: usize| all[i].age as f32 + all[i].conf;
    order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
    let mut kept: Vec<usize> = vec![];
    for i in order {
        if !kept.iter().any(|&j| same_robot(&all[i], &all[j])) {
            kept.push(i);
        }
    }
    kept.sort();
    let polar = |o: &One| (o.row[0].hypot(o.row[1]), o.row[1].atan2(o.row[0]));
    let ghost = |o: &One| {
        let (away, turn) = polar(o);
        let behind = kept.iter().map(|&j| polar(&all[j])).any(|(a, t)| {
            away > a + BEHIND && ((turn - t + PI).rem_euclid(TAU) - PI).abs() * a < ASIDE
        });
        behind
            && if there.is_some() {
                o.conf < SURE_SEEN || !o.there
            } else {
                o.conf < SURE_BEHIND
            }
    };
    let mut left: Vec<&One> = kept
        .iter()
        .map(|&i| &all[i])
        .filter(|o| !ghost(o))
        .collect();
    if there.is_some() {
        let copy = |o: &One| {
            o.conf < SURE_CROWDED
                && left
                    .iter()
                    .any(|b| o.conf < b.conf && gap(o, b).sqrt() < CROWDED)
        };
        let fine: Vec<bool> = left.iter().map(|o| !copy(o)).collect();
        let mut fine = fine.into_iter();
        left.retain(|_| fine.next().unwrap());
    }
    left.into_iter()
        .map(|o| Guess {
            state: state(o.row),
            conf: o.conf,
            track: o.track,
        })
        .collect()
}

/// Panel 0 is the one that faces us.
fn state(v: &[f32; ROW]) -> [f32; 14] {
    let yaw = v[10].atan2(v[9]) / 4.0;
    let yaw = yaw + (((-v[1]).atan2(-v[0]) - yaw) / FRAC_PI_2).round_ties_even() * FRAC_PI_2;
    let (c2, s2) = ((2.0 * yaw).cos(), (2.0 * yaw).sin());
    let (half, dz) = (v[13] * c2 + v[14] * s2, v[15] * c2 + v[16] * s2);
    let mut o = [0.0; 14];
    o[..9].copy_from_slice(&v[..9]);
    o[9..].copy_from_slice(&[yaw, v[11], v[12] + half, dz, v[12] - half]);
    o
}
