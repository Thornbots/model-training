//! Sizes that make a panel look farther away than it is.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    Real,
    Half,
    Quarter,
}

impl Size {
    pub fn times_farther(self) -> f64 {
        match self {
            Size::Real => 1.0,
            Size::Half => 2.0,
            Size::Quarter => 4.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Size::Real => "Real size",
            Size::Half => "Half size: 2 m looks like 4 m",
            Size::Quarter => "Quarter size: 2 m looks like 8 m",
        }
    }

    /// The next smaller one, and after the smallest the real size.
    pub fn smaller(self) -> Self {
        match self {
            Size::Real => Size::Half,
            Size::Half => Size::Quarter,
            Size::Quarter => Size::Real,
        }
    }

    pub fn larger(self) -> Self {
        self.smaller().smaller()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h_goes_real_half_quarter_and_back() {
        assert_eq!(Size::Real.smaller(), Size::Half);
        assert_eq!(Size::Half.smaller(), Size::Quarter);
        assert_eq!(Size::Quarter.smaller(), Size::Real);
        for s in [Size::Real, Size::Half, Size::Quarter] {
            assert_eq!(s.smaller().larger(), s);
        }
    }

    #[test]
    fn labels_say_the_distance_the_scale_gives() {
        for s in [Size::Half, Size::Quarter] {
            assert!(s.label().ends_with(&format!("2 m looks like {} m", 2.0 * s.times_farther())));
        }
    }
}
