import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// Single-sequence, single-token decode only. The original model owns
// prefill, attention, and all weights. No checkpoint tensors are rewritten.
final class Decoder {
  static func validate(_ data: Data) throws {
    let required = [
      "hidden_size": 2048, "num_hidden_layers": 48, "num_experts": 512,
      "num_experts_per_tok": 10, "moe_intermediate_size": 512,
      "shared_expert_intermediate_size": 512,
      "full_attention_interval": 4, "linear_conv_kernel_dim": 4, "linear_num_key_heads": 16,
      "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
      "decoder_sparse_step": 1,
    ]
    guard let cfg = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      required.allSatisfy({ cfg[$0.key] as? Int == $0.value }),
      cfg["norm_topk_prob"] as? Bool == true,
      cfg["rms_norm_eps"] as? Double == 1e-6, cfg["hidden_act"] as? String == "silu",
      let quant = cfg["quantization"] as? [String: Any]
    else { throw Failure.unsupportedModel }
    for i in 0..<48 {
      for name in ["switch_mlp", "shared_expert"] {
        for part in ["gate_proj", "up_proj", "down_proj"] {
          let path = "model.layers.\(i).mlp.\(name).\(part)"
          let q = quant[path] as? [String: Any] ?? quant
          guard let bits = q["bits"] as? Int, [4, 8].contains(bits), q["group_size"] as? Int == 64,
            (q["mode"] as? String ?? "affine") == "affine"
          else { throw Failure.unsupportedModel }
        }
      }
    }
  }

  let embed: Embedding
  let norm: RMSNorm
  let head: Linear
  var segments = [([MLXArray]) -> [MLXArray]]()
  var attention = [Qwen3NextAttention]()
  init(_ model: Qwen3NextModel, rows: Int) throws {
    let q4 = try DownProjection(bits: 4, rows: rows)
    let q8 = try DownProjection(bits: 8, rows: rows)
    let modules = Dictionary(uniqueKeysWithValues: model.namedModules())
    let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    guard let e = modules["model.embed_tokens"] as? Embedding,
      let n = modules["model.norm"] as? RMSNorm,
      let h = modules["lm_head"] as? Linear
    else { throw Failure.unsupportedModel }
    embed = e
    norm = n
    head = h
    let experts = try (0..<48).map { try ExpertLayer($0, modules, weights, q4: q4, q8: q8) }
    let norms = (0..<48).compactMap { modules["model.layers.\($0).input_layernorm"] as? RMSNorm }
    guard norms.count == 48 else { throw Failure.unsupportedModel }
    for block in 0..<12 {
      let base = block * 4
      let linear = try (base..<base + 3).map { try DeltaLayer($0, modules, weights) }
      guard let attn = modules["model.layers.\(base+3).self_attn"] as? Qwen3NextAttention else {
        throw Failure.unsupportedModel
      }
      attention.append(attn)
      // Keep growing KV caches outside each fixed-shape trace. The
      // preceding attention block finishes its feed-forward step here.
      let segment: ([MLXArray]) -> [MLXArray] = MLX.compile(inputs: [], outputs: []) { args in
        var x = base == 0 ? args[0] : experts[base - 1](args[0])
        var state = [MLXArray]()
        for j in 0..<3 {
          let (r, c, h) = linear[j].step(norms[base + j](x), args[1 + 2 * j], args[2 + 2 * j])
          x = experts[base + j](x + r)
          state += [c, h]
        }
        return [x, norms[base + 3](x)] + state
      }
      segments.append(segment)
    }
    segments.append(MLX.compile(inputs: [], outputs: []) { args in [experts[47](args[0])] })
  }
  func next(_ id: MLXArray, _ cache: [KVCache]) -> MLXArray {
    var x = embed(id.reshaped(1, 1))
    for block in 0..<12 {
      let base = block * 4
      var args = [x]
      for j in 0..<3 {
        let c = cache[base + j] as! MambaCache
        args += [c[0]!, c[1]!]
      }
      let outputs = segments[block](args)
      for j in 0..<3 {
        let c = cache[base + j] as! MambaCache
        c[0] = outputs[2 + 2 * j]
        c[1] = outputs[3 + 2 * j]
        c.advance(1)
      }
      x = outputs[0] + attention[block](outputs[1], mask: .none, cache: cache[base + 3])
    }
    return head(norm(segments[12]([x])[0]))
  }
}
