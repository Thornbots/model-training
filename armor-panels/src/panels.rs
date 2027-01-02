//! Which panels there are, and the order the keys go through them.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    DotMatrix,
    Sticker,
    WideSticker,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Panel {
    pub kind: Kind,
    pub robot: &'static str,
    pub red: bool,
}

impl Panel {
    pub fn name(&self) -> String {
        let kind = match self.kind {
            Kind::DotMatrix => "dot-matrix",
            Kind::Sticker => "sticker",
            Kind::WideSticker => "wide-sticker",
        };
        format!("{kind}-{}-{}", self.robot, if self.red { "red" } else { "blue" })
    }
}

/// Blue and red next to each other, dot matrix first.
pub fn all() -> Vec<Panel> {
    let dots = ["1", "3", "4", "7"].map(|r| (Kind::DotMatrix, r));
    let stickers = ["1", "2", "3", "4", "sentry"].map(|r| (Kind::Sticker, r));
    let robots = dots.into_iter().chain(stickers).chain([(Kind::WideSticker, "1")]);
    robots
        .flat_map(|(kind, robot)| [false, true].map(|red| Panel { kind, robot, red }))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move {
    Color,
    Next,
    Previous,
    /// Between dot matrix and sticker.
    Kind,
}

pub fn go(panels: &[Panel], at: usize, to: Move) -> usize {
    let n = panels.len();
    match to {
        Move::Color => at ^ 1,
        Move::Next => (at + 2) % n,
        Move::Previous => (at + n - 2) % n,
        Move::Kind => {
            let dots = panels[at].kind == Kind::DotMatrix;
            panels
                .iter()
                .position(|p| (p.kind == Kind::DotMatrix) != dots && p.red == panels[at].red)
                .unwrap_or(at)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_and_red_are_pairs_and_dot_matrix_is_first() {
        let p = all();
        assert_eq!(p.len(), 20);
        for pair in p.chunks(2) {
            assert!(!pair[0].red && pair[1].red);
            assert_eq!((pair[0].kind, pair[0].robot), (pair[1].kind, pair[1].robot));
        }
        assert!(p[..8].iter().all(|p| p.kind == Kind::DotMatrix));
        assert!(p[8..].iter().all(|p| p.kind != Kind::DotMatrix));
    }

    #[test]
    fn keys_go_through_all_panels_and_keep_the_color() {
        let p = all();
        let mut at = 1;
        for _ in 0..p.len() / 2 {
            at = go(&p, at, Move::Next);
            assert!(p[at].red);
        }
        assert_eq!(at, 1);
        assert_eq!(go(&p, 0, Move::Previous), 18);
        assert_eq!(go(&p, 5, Move::Color), 4);
        let sticker = go(&p, 5, Move::Kind);
        assert_eq!(p[sticker].name(), "sticker-1-red");
        assert_eq!(p[go(&p, 18, Move::Kind)].name(), "dot-matrix-1-blue");
    }
}
