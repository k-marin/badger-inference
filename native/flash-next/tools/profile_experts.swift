// Run with swift profile_experts.swift <patched Qwen4ExpKernels.swift> [rows] [balanced|base].
// GPU command-buffer timings for the paired Q4 path, with synthetic partial overlap.
import Metal
import Foundation

let args = CommandLine.arguments
guard (2...4).contains(args.count), args.count < 4 || ["balanced", "base"].contains(args[3]) else {
    fatalError("Expected kernel source path, optional row count and optional base or balanced")
}
let rows = args.count > 2 ? Int(args[2])! : 6
precondition((1...16).contains(rows))
let balanced = args.count > 3 && args[3] == "balanced"
let features = balanced && (2...8).contains(rows) ? 4 : 8
let swift = try String(contentsOfFile: args[1], encoding: .utf8)
func extract(_ key: String) -> String {
    swift.components(separatedBy: "private let \(key) = \"\"\"")[1].components(separatedBy: "\"\"\"")[0]
}
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let d = 2560, i = 640, k = 10, banks = 8
let experts = (rows+1)*5
func buffer(_ count: Int, _ value: Int32 = 0x18) -> MTLBuffer {
    let b = gpu.makeBuffer(length: count, options: .storageModeShared)!
    memset(b.contents(), value, count)
    return b
}
func indices(_ values: [UInt32]) -> MTLBuffer {
    gpu.makeBuffer(bytes: values, length: values.count*4, options: .storageModeShared)!
}
func weights(_ n: Int, _ bits: Int, _ group: Int) -> [MTLBuffer] {
    // Fill packed weights with varied bytes outside the timed region.
    let packed = buffer(n*bits/8)
    let words = packed.contents().bindMemory(to: UInt32.self, capacity: packed.length/4)
    var state = UInt32(n)
    for index in 0..<(packed.length/4) {
        state = state &* 1664525 &+ 1013904223
        words[index] = state ^ (state >> 16)
    }
    return [packed, buffer(n/group*2, 0x11), buffer(n/group*2, 0x94)]
}
var ids = [UInt32](), routes = [[Int]](repeating: [], count: experts)
for t in 0..<rows {
    for j in 0..<k {
        let expert = j < 5 ? j : j+t*5
        ids.append(UInt32(expert))
        routes[expert].append(t*(k+1)+j)
    }
}
var order = [UInt32]()
for list in routes {
    for a in stride(from: 0, to: list.count, by: 2) {
        let pair = a+1 < list.count
        order.append(UInt32(list[a] + (pair ? (list[a+1]+1)<<16 : 0)))
        if pair { order.append(UInt32.max) }
    }
}
for t in 0..<rows { order.append(UInt32(t*(k+1)+k)) }
let header = """
#include <metal_stdlib>
using namespace metal;
template<typename V> struct Limits { static constant constexpr V finite_min = -__FLT_MAX__; };
\(extract("mlxOperationsHeader"))
using T = half;
constant constexpr int K=10,D=2560,I=640,GS=64,G=4,S=\(rows),PAIR=\(balanced ? 4 : 1),SORT=1,F=\(features);
"""
let common = [buffer(rows*d*2), indices(ids)]
let schedule = indices(order)
var up = [[MTLBuffer]](), down = [[MTLBuffer]]()
for _ in 0..<banks {
    let activation = [buffer(rows*(k+1)*i*2), buffer(rows*2)]
    var a = common
    for _ in 0..<2 { a += weights(experts*i*d,4,64) }
    for _ in 0..<2 { a += weights(i*d,8,128) }
    a += weights(d,8,64)
    up.append(a + [schedule] + activation)
    var b = activation + [common[1], buffer(rows*k*4)]
    b += weights(experts*i*d,4,64) + weights(i*d,8,128)
    down.append(b + [buffer(rows*d*8), buffer(rows*8), buffer(rows*d*8)])
}
func measure(_ name: String, _ source: String, _ first: Bool, _ threads: Int, _ groups: Int) throws {
    let names = (first ? "x idx gw gs gb uw us ub shw shs shb suw sus sub sgw sgs sgb order act shared_gate"
                       : "act shared_gate idx logits dw ds db sdw sds sdb hyper inject out").split(separator:" ")
    var bindings = [String]()
    for (index,key) in names.enumerated() {
        let type = ["idx","gw","uw","shw","suw","sgw","order","dw","sdw"].contains(key) ? "uint" : key == "logits" ? "float" : "half"
        let qualifier = index < names.count - (first ? 2 : 1) ? "const " : ""
        bindings.append("\(qualifier)device \(type)* \(key) [[buffer(\(index))]]")
    }
    let code = header + """

    kernel void run(\(bindings.joined(separator:",")),
        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        uint3 threads_per_grid [[threads_per_grid]],
        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
        \(source)
    }
    """
    let lib = try gpu.makeLibrary(source: code, options: nil)
    let pipeline = try gpu.makeComputePipelineState(function: lib.makeFunction(name:"run")!)
    var samples = [Double]()
    for trial in 0..<13 {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        for bank in first ? up : down {
            for (j,b) in bank.enumerated() { enc.setBuffer(b, offset:0, index:j) }
            enc.dispatchThreadgroups(MTLSize(width:groups,height:rows,depth:1),
                                     threadsPerThreadgroup: MTLSize(width:threads,height:1,depth:1))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        if trial > 1 { samples.append((cb.gpuEndTime-cb.gpuStartTime)*1e6/Double(banks)) }
    }
    let us = samples.sorted()[samples.count/2]
    // Count each distinct weight bank once, including affine scales and biases.
    // This is useful payload throughput, independent of cache hits or rereads.
    let routed = experts*d*i*(32+4)/64
    let shared = d*i*(128+4)/128
    let payload = first ? 2*(routed+shared)+d*(64+4)/64 : routed+shared
    print(balanced ? "balanced" : "base", name, rows, "rows, median GPU us",
          String(format:"%.2f", us), "unique weight GB/s", String(format:"%.2f", Double(payload)/us/1000))
}
let gate = extract("moeExpertsUpSource")
let project = extract("moeExpertsDownSource")
try measure("gate/up",gate,true,64,1761)
try measure("down",project,false,352,d/features)
