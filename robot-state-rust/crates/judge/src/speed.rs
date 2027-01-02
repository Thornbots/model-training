//! Report the speed of a robot's last few places where they contradict the line, which lags when it speeds up or brakes. `speed_gate.py`.
use crate::{
    before,
    line::DepthLine,
    spin::{fit, shifted},
    Keep, Rows, Seen, MIN_DT, SLOTS,
};

/// Places, and how many times their own scatter they must disagree: toward or away, and sideways.
const WAYS: [(usize, f64); 2] = [(10, 5.0), (12, 8.0)];
const LONGEST: usize = 12;
/// m, of a place, beside the scatter
const FLOOR: f64 = 0.005;

/// One per clip, after [`DepthLine`].
#[derive(Default)]
pub struct SpeedGate {
    /// By depth's distance and by the network's, each x and y in today's level frame.
    places: [[[[f64; 2]; 2]; LONGEST]; SLOTS],
    times: [[f64; LONGEST]; SLOTS],
    time: f64,
}

impl SpeedGate {
    /// The rows with new speeds. `line`: after its step in this picture.
    pub fn step(&mut self, rows: &Rows, keep: &Keep, s: &Seen, line: &DepthLine) -> Rows {
        self.time += (s.dt as f64).max(MIN_DT as f64);
        let (places, times) = (self.places, self.times);
        let [c, sn, dx, dy] = [0, 1, 2, 3].map(|i| s.ego[i] as f64);
        let mut out = *rows;
        for i in 0..SLOTS {
            let (from, row) = (before(keep[i]).1, rows[i].map(|v| v as f64));
            let was = places[from]
                .map(|two| two.map(|[x, y]| [x * c - y * sn + dx, x * sn + y * c + dy]));
            self.places[i] = shifted(
                &was,
                [
                    [line.place[i][0] as f64, line.place[i][1] as f64],
                    [row[0], row[1]],
                ],
            );
            self.times[i] = shifted(&times[from], self.time);
            let far = row[0].hypot(row[1]).max(1e-3);
            let ahead = [row[0] / far, row[1] / far];
            let mut speed = [0.0; 2];
            for (k, (axis, (length, doubt))) in [ahead, [-ahead[1], ahead[0]]]
                .into_iter()
                .zip(WAYS)
                .enumerate()
            {
                let y: Vec<f64> = self.places[i][LONGEST - length..]
                    .iter()
                    .map(|p| p[k][0] * axis[0] + p[k][1] * axis[1])
                    .collect();
                let (slope, weight, scatter) = fit(&self.times[i][LONGEST - length..], &y);
                let now = row[3] * axis[0] + row[4] * axis[1];
                let differs = (slope - now).powi(2) * weight.max(1e-12)
                    > doubt * doubt * (scatter + FLOOR * FLOOR);
                let v = if line.count[i] >= length as f32 && differs {
                    slope
                } else {
                    now
                };
                speed = [speed[0] + v * axis[0], speed[1] + v * axis[1]];
            }
            (out[i][3], out[i][4]) = (speed[0] as f32, speed[1] as f32);
        }
        out
    }
}
