//! Small text in the upper left corner.
use font8x8::UnicodeFonts;

/// Screen pixels for each pixel of the 8x8 letters.
const DOT: usize = 2;
const CORNER: usize = 16;

/// Left, top and side of each square that makes up the text.
pub fn squares(text: &str) -> Vec<(i32, i32, u32)> {
    let mut all = vec![];
    for (n, letter) in text.chars().enumerate() {
        for (y, row) in font8x8::BASIC_FONTS.get(letter).unwrap_or_default().into_iter().enumerate() {
            for x in (0..8).filter(|x| row >> x & 1 == 1) {
                all.push(((CORNER + (n * 8 + x) * DOT) as i32, (CORNER + y * DOT) as i32, DOT as u32));
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::size::Size;

    #[test]
    fn labels_stay_in_the_corner() {
        for s in [Size::Real, Size::Half, Size::Quarter] {
            let squares = squares(s.label());
            assert!(squares.len() > 100);
            assert!(
                squares.iter().all(|s| (16..560).contains(&s.0) && (16..32).contains(&s.1)),
                "{}",
                s.label()
            );
        }
    }
}
