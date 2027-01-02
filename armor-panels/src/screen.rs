//! How many pixels of the screen make a millimetre.

/// Size in pixels and in mm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screen {
    pub pixels: (u32, u32),
    pub mm: (f64, f64),
}

impl Screen {
    /// From the first detailed timing of an EDID. The plain size in bytes 21 and 22 is only in whole cm.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn from_edid(edid: &[u8]) -> Option<Self> {
        let t = edid.get(54..72)?;
        let two = |low: usize, high: u8| u32::from(t[low]) | u32::from(high) << 8;
        let pixels = (two(2, t[4] >> 4), two(5, t[7] >> 4));
        let mm = (two(12, t[14] >> 4), two(13, t[14] & 15));
        // A descriptor without a pixel clock is text, and projectors leave the size empty.
        (edid.starts_with(&[0, 255, 255, 255, 255, 255, 255, 0]) && (t[0], t[1]) != (0, 0) && mm.0 > 0 && mm.1 > 0).then_some(Self {
            pixels,
            mm: (mm.0.into(), mm.1.into()),
        })
    }

    /// For a picture `width` pixels wide that fills the screen. With a scaled desktop it isn't the screen's own number of pixels.
    pub fn px_per_mm(&self, width: u32) -> f64 {
        f64::from(width) / self.mm.0
    }
}

/// The screen in use, from all that are connected: the only one, or the only kind with this many pixels.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn choose(screens: &[Screen], pixels: (u32, u32)) -> Option<Screen> {
    let fit: Vec<_> = if screens.len() == 1 {
        screens.to_vec()
    } else {
        screens.iter().filter(|s| s.pixels == pixels).copied().collect()
    };
    fit.first().copied().filter(|a| fit.iter().all(|b| a == b))
}

#[cfg(target_os = "linux")]
pub fn find(pixels: (u32, u32)) -> Option<Screen> {
    let mut screens = vec![];
    for dir in std::fs::read_dir("/sys/class/drm").ok()?.flatten().map(|d| d.path()) {
        if std::fs::read_to_string(dir.join("status")).is_ok_and(|s| s.trim() == "connected") {
            // One that doesn't say its size could be the one in use.
            screens.push(Screen::from_edid(&std::fs::read(dir.join("edid")).ok()?)?);
        }
    }
    choose(&screens, pixels)
}

#[cfg(target_os = "macos")]
pub fn find(pixels: (u32, u32)) -> Option<Screen> {
    #[repr(C)]
    struct Size(f64, f64);
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGMainDisplayID() -> u32;
        fn CGDisplayScreenSize(display: u32) -> Size;
    }
    // SAFETY: both only read, and CGSize is two doubles.
    let Size(w, h) = unsafe { CGDisplayScreenSize(CGMainDisplayID()) };
    (w > 0.0 && h > 0.0).then_some(Screen { pixels, mm: (w, h) })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn find(_: (u32, u32)) -> Option<Screen> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edid() -> Vec<u8> {
        let mut e = vec![0u8; 128];
        e[..8].copy_from_slice(&[0, 255, 255, 255, 255, 255, 255, 0]);
        e[54..72].copy_from_slice(&[
            0x8c, 0x3c, 0x80, 0xa0, 0x70, 0xb0, 0x28, 0x40, 0x30, 0x20, 0xa5, 0, 0x58, 0xd7, 0x10, 0, 0, 0x18,
        ]);
        e
    }

    #[test]
    fn edid_gives_the_size_in_mm() {
        let s = Screen::from_edid(&edid()).unwrap();
        assert_eq!(
            s,
            Screen {
                pixels: (1920, 1200),
                mm: (344.0, 215.0)
            }
        );
        assert!((s.px_per_mm(1920) - 5.581).abs() < 0.001);
        assert!((s.px_per_mm(1536) - 4.465).abs() < 0.001);
    }

    #[test]
    fn edid_without_a_size_is_refused() {
        let mut e = edid();
        e[66..69].fill(0);
        assert_eq!(Screen::from_edid(&e), None);
        assert_eq!(Screen::from_edid(&edid()[..60]), None);
        assert_eq!(Screen::from_edid(&[0; 128]), None);
    }

    #[test]
    fn two_screens_are_told_apart_by_their_pixels() {
        let a = Screen {
            pixels: (1920, 1200),
            mm: (344.0, 215.0),
        };
        let b = Screen {
            pixels: (2560, 1440),
            mm: (597.0, 336.0),
        };
        let c = Screen { mm: (300.0, 188.0), ..a };
        assert_eq!(choose(&[a], (1536, 960)), Some(a));
        assert_eq!(choose(&[a, b], b.pixels), Some(b));
        assert_eq!(choose(&[a, b], (1, 1)), None);
        assert_eq!(choose(&[a, c], a.pixels), None);
        assert_eq!(choose(&[], a.pixels), None);
    }
}
