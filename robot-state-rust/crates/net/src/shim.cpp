// What tch lacks: traced networks that give several tensors, in mixed precision, and loading the card's half of PyTorch.
#include <ATen/ATen.h>
#include <c10/core/GradMode.h>
#include <ATen/autocast_mode.h>
#include <dlfcn.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/api/module.h>
using at::Tensor;
using Off = c10::AutoGradMode;
static thread_local std::string err;
#define TRY(...) try { __VA_ARGS__; return 0; } catch (const std::exception &e) { err = e.what(); return 1; }
extern "C" {
const char *net_error() { return err.c_str(); }
// A traced network: its tensors, and a run in mixed precision if half.
using Traced = torch::jit::Module;
int net_traced_load(const char *path, int cuda, Traced **out) { TRY(*out = new Traced(torch::jit::load(path, at::Device(cuda ? at::kCUDA : at::kCPU))); (*out)->train()) }
void net_traced_free(Traced *m) { delete m; }
// Calls `each` with every weight and buffer. Weights of pictures are put in channels-last order, as train.py does.
int net_traced_tensors(Traced *m, void *to, void (*each)(void *, const char *, Tensor *)) {
  TRY(Off no(false); auto one = [&](const std::string &n, Tensor t) { if (t.dim() == 4) t.set_data(t.contiguous(at::MemoryFormat::ChannelsLast)); each(to, n.c_str(), new Tensor(t)); };
      for (const auto &p : m->named_parameters()) one(p.name, p.value); for (const auto &p : m->named_buffers()) one(p.name, p.value))
}
int net_traced_run(Traced *m, Tensor **in, size_t n, int half, Tensor **out, size_t room, size_t *got) {
  bool was = at::autocast::is_autocast_enabled(at::kCUDA);
  struct Back { bool was; ~Back() { at::autocast::clear_cache(); at::autocast::decrement_nesting(); at::autocast::set_autocast_enabled(at::kCUDA, was); } };
  TRY(at::autocast::set_autocast_enabled(at::kCUDA, half != 0); at::autocast::set_autocast_dtype(at::kCUDA, at::kHalf); at::autocast::increment_nesting(); Back back{was};
      std::vector<c10::IValue> v; for (size_t i = 0; i < n; i++) v.emplace_back(*in[i]);
      auto r = m->forward(std::move(v)).toTuple()->elements().vec(); if (r.size() > room) throw std::runtime_error("more outputs than expected");
      *got = r.size(); for (size_t i = 0; i < r.size(); i++) out[i] = new Tensor(r[i].toTensor()))
}
Tensor *net_channels_last(Tensor *t) { return new Tensor(t->contiguous(at::MemoryFormat::ChannelsLast)); }
// PyTorch's card half: the linker leaves it out because nothing names it directly.
int net_card() { return dlopen("libtorch_cuda.so", RTLD_NOW | RTLD_GLOBAL) || dlopen("libtorch_hip.so", RTLD_NOW | RTLD_GLOBAL) ? 0 : (err = dlerror(), 1); }
}
