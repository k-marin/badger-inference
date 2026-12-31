// This file is compiled into the pinned MLX checkout for Flash Next only.
// Lower fixed-shape, buffer-only custom kernels to one scheduled operation.
// Never retain a traced array, tensor address, or command buffer in the plan.
#include "mlx/c/private/array.h"
#include "mlx/c/error.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include <fmt/format.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace mlx::core {
namespace {

struct Binding {
  enum Kind { Input, Scratch, Result } kind;
  size_t index;
};

struct Dispatch {
  std::string name, source, library;
  fast::CompileOptions options;
  MTL::Size grid, group;
  std::vector<Binding> bindings;
  size_t input_count;
  NS::SharedPtr<MTL::ComputePipelineState> pipeline;
};

class BadgerVerification final : public Primitive {
 public:
  explicit BadgerVerification(Stream s) : Primitive(s) {}
  const char* name() const override { return "BadgerVerification"; }

  // Called only when the model traces a new width. Materialize the external
  // argument list once. Scratch outputs are addressed by byte offset.
  bool lower(const std::vector<array>& stages, std::vector<array>& args) {
    std::unordered_map<uintptr_t, Binding> slots;
    for (size_t i = 0; i < stages.size(); ++i) {
      auto& node = stages[i];
      if (!node.has_primitive()) return false;
      auto* op = dynamic_cast<fast::CustomKernel*>(&node.primitive());
      if (!op || op->stream() != stream()) return false;
      auto [name, source, hash, grid, group, info, contiguous, init, scalars,
            precompiled, shared, options] = op->state();
      if (!contiguous || init || !scalars.empty() || precompiled || shared)
        return false;
      for (auto [shape, strides, ndim] : info)
        if (shape || strides || ndim) return false;
      auto [gx, gy, gz] = grid;
      auto [tx, ty, tz] = group;
      if (gx < tx || gy < ty || gz < tz) return false;
      Dispatch pass{name, std::move(source), fmt::format("{}_{:x}_{}", name, hash, options),
                    options, MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz),
                    {}, node.inputs().size(), {}};
      bool connected = i == 0;
      for (const auto& input : node.inputs()) {
        auto [it, added] = slots.emplace(input.id(), Binding{Binding::Input, args.size()});
        if (added) args.push_back(input);
        connected |= it->second.kind == Binding::Scratch;
        pass.bindings.push_back(it->second);
      }
      if (!connected) return false;
      const bool last = i + 1 == stages.size();
      if (last && !node.siblings().empty()) return false;
      for (const auto& output : node.outputs()) {
        Binding binding{last ? Binding::Result : Binding::Scratch, bytes_};
        if (!slots.emplace(output.id(), binding).second) return false;
        if (!last) bytes_ += (output.nbytes() + 255) & ~size_t(255);
        pass.bindings.push_back(binding);
      }
      passes_.push_back(std::move(pass));
    }
    return bytes_ > 0 && bytes_ < (1u << 26);
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Badger verification requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = metal::device(s.device);
    auto& encoder = metal::get_command_encoder(s);
    auto& result = outputs[0];
    result.set_data(allocator::malloc(result.nbytes()));
    array scratch({static_cast<int>(bytes_)}, uint8, nullptr, {});
    scratch.set_data(allocator::malloc(bytes_));
    // An inject slice can be strided. Use the same contiguous conversion
    // as MLX custom kernels, once per external argument.
    std::vector<array> args(inputs);
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& in = inputs[i];
      if (!in.flags().row_contiguous) {
        args[i] = array(in.shape(), in.dtype(), nullptr, {});
        copy_gpu(in, args[i], CopyType::General, s);
        encoder.add_temporary(args[i]);
      }
    }
    std::call_once(prepare_, [&] {
      for (auto& pass : passes_) {
        auto lib = d.get_library(pass.library, pass.options,
                                 [&pass] { return metal::utils() + pass.source; });
        auto kernel = d.get_kernel(pass.name, lib);
        if (pass.group.width * pass.group.height * pass.group.depth >
            kernel->maxTotalThreadsPerThreadgroup())
          throw std::invalid_argument("Badger verification threadgroup too large");
        pass.pipeline = NS::RetainPtr(kernel);
      }
      for (auto& pass : passes_) std::string().swap(pass.source);
    });
    for (const auto& pass : passes_) {
      encoder.set_compute_pipeline_state(pass.pipeline.get());
      for (size_t i = 0; i < pass.bindings.size(); ++i) {
        const auto& b = pass.bindings[i];
        if (b.kind == Binding::Input) encoder.set_input_array(args[b.index], i);
        else if (b.kind == Binding::Result) encoder.set_output_array(result, i);
        else if (i < pass.input_count) encoder.set_input_array(scratch, i, b.index);
        else encoder.set_output_array(scratch, i, b.index);
      }
      // MLX's encoder tracks the arena as both output and input so the
      // normal buffer barriers cover all dependencies between dispatches.
      // The compact route table begins with a GPU-written uint3 grid.
      // The chain also consumes that table as its second input.
      if (pass.name.starts_with("custom_kernel_badger_chain_") &&
          pass.bindings.size() > 1 && pass.bindings[1].kind == Binding::Scratch) {
        encoder.badger_dispatch(scratch, pass.bindings[1].index, pass.group);
        if (profileEnabled()) {
          static std::once_flag logged;
          std::call_once(logged, [] { std::fprintf(stderr, "Badger indirect expert dispatch active\n"); });
        }
      } else {
        encoder.dispatch_threads(pass.grid, pass.group);
      }
    }
    encoder.add_temporary(std::move(scratch));
    if (profileEnabled()) {
      static std::once_flag once;
      std::call_once(once, [&] {
        std::fprintf(stderr, "Badger direct Metal verification active: %zu dispatches, %zu scratch bytes\n",
                     passes_.size(), bytes_);
      });
    }
  }

 private:
  static bool profileEnabled() {
    static const bool enabled = [] {
      auto value = std::getenv("BADGER_PROFILE");
      return value && std::string(value) == "1";
    }();
    return enabled;
  }
  std::once_flag prepare_;
  size_t bytes_ = 0;
  std::vector<Dispatch> passes_;
};

} // namespace
} // namespace mlx::core

extern "C" mlx_array mlx_badger_verification(const mlx_array* outputs, int count) {
  using namespace mlx::core;
  try {
    if (count != 4) return {nullptr};
    std::vector<array> stages, inputs;
    for (int i = 0; i < count; ++i) stages.push_back(mlx_array_get_(outputs[i]));
    const auto& last = stages.back();
    if (!last.has_primitive()) return {nullptr};
    auto plan = std::make_shared<BadgerVerification>(last.primitive().stream());
    if (!plan->lower(stages, inputs)) return {nullptr};
    return mlx_array_new_(array(last.shape(), last.dtype(), std::move(plan), std::move(inputs)));
  } catch (const std::exception& e) {
    mlx_error("%s", e.what());
    return {nullptr};
  }
}

