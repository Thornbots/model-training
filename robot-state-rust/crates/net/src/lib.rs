//! Traced networks and the card, where tch falls short.
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use tch::Tensor;
use torch_sys::C_tensor;
type P = *mut C_tensor;
extern "C" {
    fn net_error() -> *const c_char;
    fn net_card() -> c_int;
    fn net_traced_load(path: *const c_char, cuda: c_int, out: *mut *mut c_void) -> c_int;
    fn net_traced_free(m: *mut c_void);
    fn net_traced_tensors(
        m: *mut c_void,
        to: *mut c_void,
        each: extern "C" fn(*mut c_void, *const c_char, P),
    ) -> c_int;
    fn net_traced_run(
        m: *mut c_void,
        i: *const P,
        n: usize,
        half: c_int,
        out: *mut P,
        room: usize,
        got: *mut usize,
    ) -> c_int;
    fn net_channels_last(t: P) -> P;
}
fn ok(code: c_int) {
    if code != 0 {
        panic!(
            "libtorch: {}",
            unsafe { CStr::from_ptr(net_error()) }.to_string_lossy()
        );
    }
}
fn ptrs(t: &[Tensor]) -> Vec<P> {
    t.iter().map(|t| t.as_ptr() as P).collect()
}

/// A traced TorchScript file.
pub struct Traced(*mut c_void);
impl Traced {
    pub fn load(path: &str, cuda: bool) -> Self {
        tch::jit::set_graph_executor_optimize(false);
        let (c, mut p) = (CString::new(path).unwrap(), std::ptr::null_mut());
        ok(unsafe { net_traced_load(c.as_ptr(), cuda as c_int, &mut p) });
        Traced(p)
    }
    /// Weights and buffers by name. They share memory with the network.
    pub fn tensors(&self) -> Vec<(String, Tensor)> {
        extern "C" fn each(to: *mut c_void, name: *const c_char, t: P) {
            let (to, name) = unsafe {
                (
                    &mut *(to as *mut Vec<(String, Tensor)>),
                    CStr::from_ptr(name),
                )
            };
            to.push((name.to_string_lossy().into_owned(), unsafe {
                Tensor::from_ptr(t)
            }));
        }
        let mut all: Vec<(String, Tensor)> = vec![];
        ok(unsafe { net_traced_tensors(self.0, &mut all as *mut _ as *mut c_void, each) });
        all
    }
    /// half: mixed precision in 16-bit floats.
    pub fn run(&self, inputs: &[Tensor], half: bool) -> Vec<Tensor> {
        let (mut out, mut n) = ([std::ptr::null_mut(); 16], 0);
        ok(unsafe {
            net_traced_run(
                self.0,
                ptrs(inputs).as_ptr(),
                inputs.len(),
                half as c_int,
                out.as_mut_ptr(),
                out.len(),
                &mut n,
            )
        });
        out[..n]
            .iter()
            .map(|&p| unsafe { Tensor::from_ptr(p) })
            .collect()
    }
}
impl Drop for Traced {
    fn drop(&mut self) {
        unsafe { net_traced_free(self.0) }
    }
}
pub fn channels_last(t: &Tensor) -> Tensor {
    unsafe { Tensor::from_ptr(net_channels_last(t.as_ptr() as P)) }
}
/// Load what the card needs. Before its first use.
pub fn use_card() {
    ok(unsafe { net_card() })
}
