//! Pictures and depth from disk.

use crate::Error;
use std::ffi::{c_char, c_int, c_uchar, c_ulong, c_void, CStr};
use std::path::Path;

// The older calls of libjpeg-turbo: every version has them, and they need no numbers from its header.
#[link(name = "turbojpeg")]
extern "C" {
    fn tjInitDecompress() -> *mut c_void;
    fn tjDestroy(handle: *mut c_void) -> c_int;
    fn tjDecompressHeader3(
        handle: *mut c_void,
        jpeg: *const c_uchar,
        size: c_ulong,
        width: *mut c_int,
        height: *mut c_int,
        sampling: *mut c_int,
        colours: *mut c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn tjDecompress2(
        handle: *mut c_void,
        jpeg: *const c_uchar,
        size: c_ulong,
        out: *mut c_uchar,
        width: c_int,
        pitch: c_int,
        height: c_int,
        format: c_int,
        flags: c_int,
    ) -> c_int;
    fn tjGetErrorStr2(handle: *mut c_void) -> *mut c_char;
}
const RGB: c_int = 0;
const ACCURATE: c_int = 4096;

pub struct Jpeg(*mut c_void);

impl Jpeg {
    pub fn new() -> Self {
        let handle = unsafe { tjInitDecompress() };
        assert!(!handle.is_null(), "libjpeg-turbo doesn't start");
        Self(handle)
    }

    /// Height, width and the pixels, red green blue in turn, left in `out`.
    pub fn read(&mut self, path: &Path, out: &mut Vec<u8>) -> Result<(usize, usize), Error> {
        let file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let fail = |h| {
            format!(
                "{}: {}",
                path.display(),
                unsafe { CStr::from_ptr(tjGetErrorStr2(h)) }.to_string_lossy()
            )
        };
        let (mut w, mut h, mut sampling, mut colours) = (0, 0, 0, 0);
        let size = file.len() as c_ulong;
        if unsafe {
            tjDecompressHeader3(
                self.0,
                file.as_ptr(),
                size,
                &mut w,
                &mut h,
                &mut sampling,
                &mut colours,
            )
        } != 0
        {
            return Err(fail(self.0).into());
        }
        out.resize(w as usize * h as usize * 3, 0);
        if unsafe {
            tjDecompress2(
                self.0,
                file.as_ptr(),
                size,
                out.as_mut_ptr(),
                w,
                0,
                h,
                RGB,
                ACCURATE,
            )
        } != 0
        {
            return Err(fail(self.0).into());
        }
        Ok((h as usize, w as usize))
    }
}

impl Drop for Jpeg {
    fn drop(&mut self) {
        unsafe { tjDestroy(self.0) };
    }
}

/// Depth in whole mm, which must be `h` by `w` and 16 bit.
pub fn depth(path: &Path, h: usize, w: usize) -> Result<Vec<u16>, Error> {
    let fail = |e: &dyn std::fmt::Display| -> Error { format!("{}: {e}", path.display()).into() };
    let file = std::fs::read(path).map_err(|e| fail(&e))?;
    let mut png = png::Decoder::new(std::io::Cursor::new(&file))
        .read_info()
        .map_err(|e| fail(&e))?;
    let i = png.info();
    if (
        i.height as usize,
        i.width as usize,
        i.bit_depth,
        i.color_type,
    ) != (h, w, png::BitDepth::Sixteen, png::ColorType::Grayscale)
    {
        return Err(fail(&format!("need a 16-bit {w}x{h} depth picture")));
    }
    let mut raw = vec![0; h * w * 2];
    png.next_frame(&mut raw).map_err(|e| fail(&e))?;
    Ok(raw
        .chunks_exact(2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]))
        .collect())
}

/// Starts and ends as a JPEG does.
pub fn whole_jpeg(path: &Path) -> Result<bool, Error> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mut start, mut end) = ([0; 2], [0; 2]);
    let ok = f.read_exact(&mut start).is_ok()
        && f.seek(SeekFrom::End(-2)).is_ok()
        && f.read_exact(&mut end).is_ok();
    Ok(ok && start == [0xff, 0xd8] && end == [0xff, 0xd9])
}
