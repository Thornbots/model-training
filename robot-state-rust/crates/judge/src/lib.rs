//! What the judge does with the network's rows after it ran: steps that follow robots from picture to picture, and rules for what to report.
pub mod guesses;
pub mod line;
pub mod rules;
pub mod speed;
pub mod spin;

/// Robots the network remembers, and so rows per picture.
pub const SLOTS: usize = 16;
/// Values of a robot in a row: p3 v3 a3 cos4yaw sin4yaw yaw_rate r_mean r_half*(cos2yaw sin2yaw) dz*(cos2yaw sin2yaw), level frame.
pub const INV: usize = 17;
pub const CONF: usize = INV + 14;
pub const CLS: usize = CONF + 3;
pub const ROW: usize = CLS + 8;
/// Pictures from which a line through them gives better speeds than the network.
pub const SETTLED: f32 = 10.0;
/// s
pub const MIN_DT: f32 = 0.004;
/// Columns of a row.
pub const SPIN: usize = 11;

pub type Rows = [[f32; ROW]; SLOTS];
/// For each row the slot of the picture before that it carries on from; `SLOTS` or more for a new robot.
pub type Keep = [usize; SLOTS];

/// What the steps need of one picture besides the rows.
#[derive(Clone, Copy)]
pub struct Seen<'a> {
    /// m along the camera's axis, 0 is a hole; (272, 480)
    pub depth: &'a [f32],
    /// fx fy cx cy of the whole picture, px
    pub cam: [f32; 4],
    /// Camera to level axes.
    pub rot: [[f32; 3]; 3],
    /// cos, sin and shift from the level frame before to this one
    pub ego: [f32; 5],
    /// s
    pub dt: f32,
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A row that carries on from a slot, and that slot; slot 15 for a new robot, as in Python.
pub(crate) fn before(keep: usize) -> (bool, usize) {
    (keep < SLOTS, keep.min(SLOTS - 1))
}
