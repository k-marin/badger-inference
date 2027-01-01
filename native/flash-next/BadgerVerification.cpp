// This file is compiled into the pinned MLX checkout for Flash Next only.
// Lower fixed-shape, buffer-only custom kernels to one scheduled operation.
// Plans own only pipelines and private workspace. Resolve all external
// arrays on each invocation, including when traces are shared across layers.
#include "mlx/c/private/array.h"
#include "mlx/c/error.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include <fmt/format.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace mlx::core {
namespace {

// Decode-time n-gram reads depend on a tiny GPU-produced history. Let
// MLX fence only the CPU lookup and its GPU consumer, without blocking
// graph construction or evaluating the rest of the target on the CPU.
using FillRows = void (*)(void*, const int32_t*, int, uint32_t*);

class BadgerGather final : public Primitive {
 public:
  BadgerGather(std::shared_ptr<void> context, FillRows fill)
      : Primitive(default_stream(Device::cpu)), context_(std::move(context)), fill_(fill) {}
  const char* name() const override { return "BadgerGather"; }

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& result = outputs.front();
    result.set_data(allocator::malloc(result.nbytes()));
    auto& encoder = cpu::get_command_encoder(stream());
    const auto& ids = inputs.front();
    if (!ids.flags().row_contiguous)
      throw std::invalid_argument("BadgerGather needs contiguous token IDs");
    encoder.set_input_array(ids);
    encoder.set_output_array(result);
    encoder.dispatch([ctx = context_, fill = fill_, src = array::unsafe_weak_copy(ids),
                      dst = array::unsafe_weak_copy(result)]() mutable {
      fill(ctx.get(), src.data<int32_t>(), int(src.size()), dst.data<uint32_t>());
    });
  }
  void eval_gpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("BadgerGather requires the CPU stream");
  }

 private:
  std::shared_ptr<void> context_;
  FillRows fill_;
};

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
      if (pass.bindings.size() > 31) return false;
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
    static const bool persistent = [] {
      auto flag = std::getenv("BADGER_PERSISTENT");
      auto plan = std::getenv("BADGER_GPU_PLAN");
      return (flag && std::string(flag) == "1") || (plan && std::string(plan) == "1");
    }();
    auto allocate = [&] {
      array workspace({static_cast<int>(bytes_)}, uint8, nullptr, {});
      workspace.set_data(allocator::malloc(bytes_));
      return workspace;
    };
    if (persistent) {
      std::call_once(reserve_, [&] {
        arena_.emplace(allocate());
        owner_ = &encoder;
      });
    }
    const bool reuse = persistent && owner_ == &encoder;
    array scratch = reuse ? *arena_ : allocate();
    // An inject slice can be strided. Use the same contiguous conversion
    // as MLX custom kernels, once per external argument.
    std::vector<array> copies;
    const auto* args = &inputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& in = inputs[i];
      if (!in.flags().row_contiguous) {
        if (copies.empty()) {
          copies = inputs;
          args = &copies;
        }
        copies[i] = array(in.shape(), in.dtype(), nullptr, {});
        copy_gpu(in, copies[i], CopyType::General, s);
        encoder.add_temporary(copies[i]);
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
      if (persistent) {
        const array* arrays[31];
        size_t offsets[31];
        for (size_t i = 0; i < pass.bindings.size(); ++i) {
          const auto& b = pass.bindings[i];
          arrays[i] = b.kind == Binding::Input ? &(*args)[b.index]
              : b.kind == Binding::Result ? &result : &scratch;
          offsets[i] = b.kind == Binding::Scratch ? b.index : 0;
        }
        encoder.badger_bind(arrays, offsets, pass.input_count, pass.bindings.size());
      } else for (size_t i = 0; i < pass.bindings.size(); ++i) {
        const auto& b = pass.bindings[i];
        if (b.kind == Binding::Input) encoder.set_input_array((*args)[b.index], i);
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
          if (pass.name.starts_with("custom_kernel_badger_chain_column_")) {
            static std::once_flag columns;
            std::call_once(columns, [] { std::fprintf(stderr, "Badger column-parallel experts active\n"); });
          }
          static std::once_flag logged;
          std::call_once(logged, [] { std::fprintf(stderr, "Badger indirect expert dispatch active\n"); });
        }
      } else {
        encoder.dispatch_threads(pass.grid, pass.group);
      }
    }
    if (reuse) {
      // MLX removes temporaries from the fence map. Keep the arena tracked
      // across command buffers and alive even if the trace is evicted.
      encoder.get_command_buffer()->addCompletedHandler(
          [keep = scratch.data_shared_ptr()](MTL::CommandBuffer*) {});
      if (profileEnabled()) {
        static std::once_flag announced;
        std::call_once(announced, [] { std::fprintf(stderr, "Badger persistent Metal bindings active\n"); });
      }
    } else {
      // Only a private arena is safe to inspect after completion. The
      // persistent arena may already contain the next layer's routes.
      if (profileEnabled() && routeProfileEnabled() && passes_.size() == 5)
        profileRoutes(encoder, scratch, passes_[1]);
      encoder.add_temporary(std::move(scratch));
    }
    if (profileEnabled()) {
      static std::once_flag once;
      std::call_once(once, [&] {
        std::fprintf(stderr, "Badger direct Metal verification active: %zu dispatches, %zu scratch bytes\n",
                     passes_.size(), bytes_);
      });
    }
  }

 private:
  static bool routeProfileEnabled() {
    static const bool enabled = [] {
      auto value = std::getenv("BADGER_PROFILE_ROUTES");
      return value && std::string(value) == "1";
    }();
    return enabled;
  }

  // Inspect the same indirect records passed to the projection kernels.
  // No synchronous GPU read or additional dispatch. Log counts only.
  static void profileRoutes(metal::CommandEncoder& encoder, const array& scratch,
                            const Dispatch& route) {
    unsigned rows, k, pair, mode;
    if (std::sscanf(route.name.c_str(), "custom_kernel_badger_routes_%u_%u_%u_%u_",
                    &rows, &k, &pair, &mode) != 4 ||
        (mode != 5 && mode != 6) || !rows || rows > 16 || k != 10 ||
        route.bindings.size() != route.input_count + 3) return;
    const auto& order = route.bindings.back();
    if (order.kind != Binding::Scratch ||
        order.index + 3 * (rows*k+1) * sizeof(uint32_t) > scratch.nbytes()) return;
    auto buffer = static_cast<MTL::Buffer*>(scratch.buffer().ptr());
    auto offset = scratch.offset() + order.index;
    encoder.get_command_buffer()->addCompletedHandler(
        [keep = scratch.data_shared_ptr(), buffer, offset, rows, k, mode](MTL::CommandBuffer* cb) {
          if (cb->status() != MTL::CommandBufferStatusCompleted) return;
          const auto table = reinterpret_cast<const uint32_t*>(
              static_cast<const uint8_t*>(buffer->contents()) + offset);
          unsigned groups = table[1] - (rows+1)/2;
          if (table[0] != 80 || table[2] != 1 || groups > rows*k) return;
          unsigned counts[512] = {}, slots[4] = {}, unique = 0;
          for (unsigned j = 1; j <= groups; ++j) {
            auto expert = table[3*j], length = table[3*j+2];
            if (expert >= 512 || length < 1 || length > mode-3) return;
            unique += counts[expert] == 0;
            counts[expert] += length;
            ++slots[length];
          }
          static const unsigned tail = [] {
            auto value = std::getenv("BADGER_TAIL_EXPERTS");
            return value ? static_cast<unsigned>(std::atoi(value)) : 10u;
          }();
          if (slots[1] + slots[2]*2 + slots[3]*3 != k+(rows-1)*tail) return;
          unsigned fours = 0;
          for (auto count : counts) fours += (count+3)/4;
          std::fprintf(stderr, "BadgerRoutes rows=%u unique=%u groups=%u singles=%u pairs=%u triples=%u cap4=%u tail=%u\n",
                       rows, unique, groups, slots[1], slots[2], slots[3], fours, tail);
        });
  }

  static bool profileEnabled() {
    static const bool enabled = [] {
      auto value = std::getenv("BADGER_PROFILE");
      return value && std::string(value) == "1";
    }();
    return enabled;
  }
  std::once_flag prepare_, reserve_;
  std::optional<array> arena_;
  metal::CommandEncoder* owner_ = nullptr;
  size_t bytes_ = 0;
  std::vector<Dispatch> passes_;
};

} // namespace
} // namespace mlx::core

extern "C" mlx_array mlx_badger_verification(const mlx_array* outputs, int count) {
  using namespace mlx::core;
  try {
    if (count != 4 && count != 5) return {nullptr};
    // Stage profiling needs one labeled MLX primitive per projection.
    // Timeline traces keep the normal grouped command encoding intact.
    static const bool splitStages = [] {
      auto mode = std::getenv("BADGER_GPU_TRACE");
      return mode && std::string(mode) == "stages";
    }();
    if (splitStages) return {nullptr};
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


extern "C" mlx_array mlx_badger_gather(
    mlx_array history, int words, void* context,
    void (*fill)(void*, const int32_t*, int, uint32_t*), void (*release)(void*)) {
  using namespace mlx::core;
  try {
    std::shared_ptr<void> job(context, release);
    const auto& ids = mlx_array_get_(history);
    if (ids.dtype() != int32 || ids.size() < 3 || ids.size() > 18 ||
        words != int(ids.size() - 2) * 400) return {nullptr};
    auto op = std::make_shared<BadgerGather>(std::move(job), fill);
    return mlx_array_new_(array({words}, uint32, std::move(op), {ids}));
  } catch (const std::exception& e) {
    mlx_error("%s", e.what());
    return {nullptr};
  }
}
