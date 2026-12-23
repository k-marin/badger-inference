import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

final class Flash {
  let weights: [String:MLXArray]
  let decoder: Decoder
  var cache = (0..<8).map { _ in KVCacheSimple() }
  init(_ file: String, _ decoder: Decoder) throws {
    self.decoder = decoder
    weights = try loadArrays(url: URL(fileURLWithPath: file)).mapValues { $0.asType(.float16) }
    eval(Array(weights.values))
  }
  func predict(_ id: Int32, _ width: Int, _ features: MLXArray, _ threshold: Float?) -> [Int32] {
    let ids = MLXArray([id] + Array(repeating: Int32(151669),count:width-1)).reshaped(1,-1)
    var x = decoder.embed(ids)
    func norm(_ h: MLXArray, _ key: String) -> MLXArray {
      MLXFast.rmsNorm(h,weight:weights[key+".weight"]!,eps:1e-6)
    }
    func proj(_ h: MLXArray, _ key: String) -> MLXArray {
      matmul(h,weights[key+".weight"]!.T)
    }
    let ctx = norm(proj(features,"fc"),"hidden_norm")
    let count = ctx.dim(1)
    for i in 0..<8 {
      let root = "layers.\(i).", att = root+"self_attn."
      let h = norm(x,root+"input_layernorm")
      let z = concatenated([ctx,h],axis:1)
      let offset = cache[i].offset
      func rotated(_ a: MLXArray, _ pos: Int) -> MLXArray {
        MLXFast.RoPE(a.transposed(0,2,1,3),dimensions:128,traditional:false,base:10000000,scale:1,offset:pos)
      }
      let q = rotated(norm(proj(h,att+"q_proj").reshaped(1,-1,32,128),att+"q_norm"),offset+count)
      let k = rotated(norm(proj(z,att+"k_proj").reshaped(1,-1,4,128),att+"k_norm"),offset)
      let v = proj(z,att+"v_proj").reshaped(1,-1,4,128).transposed(0,2,1,3)
      let (keys,values) = cache[i].update(keys:k,values:v)
      _ = cache[i].trim(width)
      let a = MLXFast.scaledDotProductAttention(queries:q,keys:keys,values:values,scale:1/sqrt(Float(128)),mask:.none)
      x = x + proj(a.transposed(0,2,1,3).reshaped(1,width,-1),att+"o_proj")
      let m = norm(x,root+"post_attention_layernorm")
      let y = silu(proj(m,root+"mlp.gate_proj")) * proj(m,root+"mlp.up_proj")
      x = x + proj(y,root+"mlp.down_proj")
    }
    let scores = decoder.head(norm(x[0,1...],"norm"))
    let idsOut = argMax(scores,axis:-1).asType(.int32)
    if let threshold {
      let confidence = MLX.max(softmax(scores,axis:-1,precise:true), axis:-1).asType(.float32)
      eval(idsOut,confidence)
      let prob = confidence.asArray(Float.self)
      var keep = 1
      while keep < width - 1 && prob[keep] >= threshold {keep += 1}
      return [id] + Array(idsOut.asArray(Int32.self).prefix(keep))
    }
    return [id] + idsOut.asArray(Int32.self)
  }
}
