"""Run the actual Swift depth and prompt-copy controllers independently of the model on macOS."""
from pathlib import Path
import subprocess
import tempfile


source = Path(__file__).with_name("main.swift").read_text()
controller = source[source.index("struct FlashDepth"):source.index("private let adaptive =")]
controller += source[source.index("struct FlashCopy"):source.index("private let copyEnabled")]
draft = Path(__file__).with_name("DFlash2.swift").read_text()
controller = "import Foundation\n" + controller + "struct DFlash2 {\n" + draft[
    draft.index("  struct Schedule"):draft.index("  private static let stripe")
] + "}\n"
controller += Path(__file__).with_name("TreeCost.swift").read_text()
checks = """
var latency = FlashCycleBudget(target: 21)
precondition(latency.limit(0) == 0 && latency.limit(7) == 2)
for _ in 0..<20 { latency.record(depth: 1, ms: 32) }
precondition(latency.limit(7) == 1)
latency.record(depth: 1, ms: .nan)
// Repay the bounded debt from overload before testing steady state.
for _ in 0..<6 {
    precondition(latency.limit(7) == 1)
    latency.record(depth: 1, ms: 20)
}
precondition(latency.limit(7) == 2)
var total = 0.0
for _ in 0..<100 {
    let depth = latency.limit(7)
    let ms = 18.0 + Double(depth) * 2
    total += ms
    latency.record(depth: depth, ms: ms)
}
precondition(total == 2100)
for _ in 0..<20 { latency.record(depth: latency.limit(7), ms: 12) }
precondition(latency.limit(7) == 7 && latency.limit(2) == 2)
latency.record(depth: 7, ms: 900)
precondition(latency.limit(7) == 6)
print("Cycle budget convergence, confidence cap, saturation and outlier checks passed")

var vocabulary = DFlash2.Vocabulary(wideBase: false)
vocabulary.record([65_535,248_000])
precondition(vocabulary.prefix == 65_536)
vocabulary.record([65_536,95_743])
precondition(vocabulary.prefix == 95_744)
vocabulary.record([95_744])
precondition(vocabulary.prefix == 148_288)
vocabulary.record([148_288])
precondition(vocabulary.prefix == 248_320)
vocabulary.record([95_744])
vocabulary.record(Array(repeating: 0, count: 62)[...])
precondition(vocabulary.prefix == 248_320)
vocabulary.record([1])
precondition(vocabulary.prefix == 148_288)
vocabulary.record([1])
precondition(vocabulary.prefix == 65_536)
precondition(DFlash2.Vocabulary(wideBase: true).prefix == 95_744)
print("Draft vocabulary boundary and 64-token expiry checks passed")
var tuner = FlashTuner()
for cap in 2...16 {
    precondition(FlashTuner.widths(upTo: cap).last == cap)
    precondition(tuner.choose(upTo: cap) <= cap)
}
tuner.record(rows: 0, kept: 0, ms: 1)
tuner.record(rows: 6, kept: 8, ms: 2)
tuner.record(rows: 7, kept: 5, ms: .nan)
precondition(tuner.completed == 0)
for w in FlashTuner.widths(upTo: 8) {
    tuner.record(rows: w, kept: 1, ms: 10000) // cold compile
    for _ in 0..<4 { tuner.record(rows: w, kept: 4, ms: w == 6 ? 18 : 30) }
}
precondition(tuner.choose(upTo: 8) == 6)
precondition(tuner.choose(upTo: 4) == 4)
print("Row tuner caps, skipped warmup and measured rate selection passed")

var packed = [Int32](repeating: 0, count: 71)
packed[0...3] = [1, 2, 3, 4]
packed[8] = 9000
packed[16] = 9
packed[23] = 4000
packed[38] = 10
packed[59] = 9000
func plan(_ depth: Int, stops: [Int] = [], budget: Int? = nil) -> [FlashFork] {
    FlashFork.plan(packed, depth: depth, stops: stops, budget: budget)
}
let fork = plan(3)[0]
precondition(fork.common == 2 && fork.suffix == [9, 10])
precondition(fork.selected([2, 9, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(!fork.selected([6, 9, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(!fork.selected([2, 3, 5, 6, 10, 11], block: [1, 2, 3, 4]))
precondition(plan(6,budget: 8).first?.suffix == [9])
precondition(plan(7,budget: 8).isEmpty)
precondition(plan(3, stops: [9]).isEmpty)
precondition(plan(3, stops: [2]).isEmpty)
packed[8] = 1000
precondition(plan(3).isEmpty)
packed[8] = 8000
packed[9] = 8000
packed[15] = 20
packed[17] = 21
packed[22] = 2000
packed[24] = 4000
for i in 50..<71 { packed[i] = 8000 }
for width in 8...16 {
    let branches = plan(7, budget: width)
    precondition(branches.reduce(8) { $0+$1.suffix.count } == width)
    precondition(branches.allSatisfy { $0.common+$0.suffix.count <= 8 })
}
precondition(plan(7,budget: 16).count == 3)
var candidates = [Int32](repeating: 0, count: 71)
candidates[0...3] = [1, 2, 3, 4]
candidates[8] = 5100
candidates[15] = 12
candidates[22] = 4900
for j in 1..<7 {
    candidates[29+j] = Int32(12+j)
    candidates[50+j] = 9800
}
func prune(_ limit: Int, _ budget: Int, _ stops: [Int] = []) -> [FlashFork] {
    FlashFork.profitable(candidates, depth: 2, limit: limit, stops: stops,
                         budget: budget, schedule: DFlash2.Schedule())
}
precondition(prune(7, 3).isEmpty)
precondition(prune(7, 16, [12]).isEmpty)
precondition(prune(7, 16, [13]).first?.suffix == [12])
precondition(prune(2, 16).first?.suffix == [12,13])
precondition(prune(7, 16)[0].suffix.count > 2)
for limit in 2...7 {
    for budget in 4...16 {
        let paths = prune(limit,budget)
        precondition(paths.reduce(3) { $0+$1.suffix.count } <= budget)
        precondition(paths.allSatisfy { $0.common+$0.suffix.count <= limit+1 })
    }
}
var ranked = candidates
let schedule = DFlash2.Schedule()
let columnSchedule = DFlash2.Schedule(columnCost: true)
precondition(abs(columnSchedule.cost(3) - 29.18) < 1e-6)
precondition(abs(columnSchedule.cost(8) - 38.38) < 1e-6)
precondition(!FlashFork.rerank(&ranked, limit: 7, stops: [12], schedule: schedule))
precondition(ranked == candidates)
precondition(FlashFork.rerank(&ranked, limit: 7, stops: [], schedule: schedule))
precondition(Array(ranked[1...7]) == [12,13,14,15,16,17,18])
precondition(ranked[15] == 2 && ranked[30] == 3 && ranked[22] == 5100)
precondition(ranked[23] == 0 && ranked[24] == 0)
precondition(!FlashFork.rerank(&ranked, limit: 7, stops: [], schedule: schedule))
print("Draft lookahead, alternative remapping and stop protection passed")
do {
    var pick = DFlash2.ConfidenceReranker()
    var path = candidates
    for depth in [0, 1, 8] {
        pick.rerank(&path, depth: depth, stops: [])
        precondition(path == candidates)
    }
    for stop in [2, 3, 12, 13] {
        pick.rerank(&path, depth: 3, stops: [stop])
        precondition(path == candidates)
    }
    path[30] = 248044
    pick.rerank(&path, depth: 3, stops: [])
    precondition(pick.changed == 0)
    path = candidates
    pick.rerank(&path, depth: 3, stops: [])
    precondition(path[0...3] == [1,12,13,14] && path[8...10] == [4900,9800,9800])
    precondition(path[4...7] == candidates[4...7] && path[11...] == candidates[11...])
    pick.observe([0,12,13,99].dropFirst())
    precondition(pick.changed == 1 && pick.reached == 1 && pick.wins == 1 && pick.losses == 0)

    // Only the second candidate position is competitive. A miss before
    // the divergence gives no label for the changed proposal.
    var next = [Int32](repeating: 0, count: 71)
    next[0...3] = [99,5,6,7]
    next[8...10] = [9900,5200,1000]
    next[16] = 15
    next[23] = 4800
    next[38] = 16
    next[59] = 9700
    path = next
    pick.rerank(&path, depth: 3, stops: [])
    precondition(path[0...3] == [99,5,15,16] && path[8...10] == [9900,4800,9700])
    pick.observe([17])
    precondition(pick.changed == 2 && pick.reached == 1)
    path = next
    path[0] = 17
    pick.rerank(&path, depth: 3, stops: [])
    pick.observe([5,6])
    precondition(pick.reached == 2 && pick.losses == 1)

    // A near tie alone does not justify a switch. A verified occurrence
    // of the same pair followed by the runner-up can break that tie.
    var repeatPick = DFlash2.ConfidenceReranker()
    var close = candidates
    close[0] = 6
    repeatPick.rerank(&close, depth: 1, stops: [])
    precondition(close[1] == 2)
    repeatPick.observe([8,6,12,8,6])
    var remote = close
    remote[8] = 8300
    remote[22] = 1700
    repeatPick.rerank(&remote, depth: 1, stops: [])
    precondition(remote[1] == 2)
    repeatPick.rerank(&close, depth: 1, stops: [])
    precondition(close[1] == 12 && close[8] == 4900)
    repeatPick.observe([2,8,6])
    var tied = candidates
    tied[0] = 6
    repeatPick.rerank(&tied, depth: 1, stops: [])
    precondition(tied[1] == 2 && repeatPick.changed == 1)

    // A near tie with no remaining dependent rows gets a bounded trial.
    // A loss disables the lower margin for the rest of this request
    // unless higher-confidence replacements recover the deficit.
    var terminal = DFlash2.ConfidenceReranker()
    terminal.observe(ArraySlice<Int32>(repeating: 1, count: 16))
    var edge = candidates
    terminal.rerank(&edge, depth: 1, stops: [])
    precondition(edge[1] == 12)
    terminal.observe([2])
    edge = candidates
    edge[0] = 2
    terminal.rerank(&edge, depth: 1, stops: [])
    precondition(edge[1] == 2 && terminal.losses == 1)
}
print("Fixed-width confidence reranking, verified history and reached labels passed")
candidates[22] = 100
precondition(prune(7, 16).isEmpty)
print("Tree selection, cost pruning, stop handling and row bounds passed")

// Lattice rows contain a compact successor slot and its actual token ID.
// Give the winner a weak continuation and its closest rival a strong one.
var lattice = [Int32](repeating: 0, count: 1 + (1 + 6 * 16) * 8)
lattice[0] = 42
func addEdge(_ group: Int, _ index: Int, _ slot: Int32, _ token: Int32, _ score: Int32) {
    let i = 1 + 8 * group + 2 * index
    lattice[i] = (token << 4) | slot
    lattice[i + 1] = score
}
addEdge(0, 0, 9, 101, 5100)
addEdge(0, 1, 2, 102, 4900)
addEdge(10, 0, 1, 111, 1000)
addEdge(3, 0, 3, 112, 9900)
addEdge(20, 0, 2, 113, 9800)
func choose(_ budget: Int, _ limit: Int = 7, _ stops: [Int] = [], _ adaptive: Bool = false) -> FlashBestTree {
    FlashBestTree.plan(lattice, limit: limit, budget: budget, adaptive: adaptive, stops: stops,
                       schedule: DFlash2.Schedule())
}
var feedback = FlashTreeFeedback()
feedback.observe(lattice, winners: [102,112,113][...])
precondition(feedback.labels == 4)
precondition(feedback.probability(4900, depth: 0, alt: true, prior: 0.4) > 0.4)
precondition(feedback.probability(5100, depth: 0, alt: false, prior: 0.4) < 0.4)
precondition(feedback.probability(9900, depth: 1, alt: false, prior: 0.4) > 0.4)
feedback.observe(lattice, winners: [999,112,113][...])
precondition(feedback.labels == 6)
var learnedOdds = FlashTreeFeedback(ranked: true)
func estimate(_ score: Int32, _ depth: Int) -> Double {
    learnedOdds.probability(score, depth: depth, alt: false, prior: 0)
}
precondition(estimate(2000,0) > 0.2 && estimate(2000,0) > estimate(2000,5))
precondition(estimate(0,0) == 0 && estimate(10000,0).isFinite)
let initialHit = estimate(5100,0)
for _ in 0..<32 { learnedOdds.observe(lattice, winners: [999,112,113][...]) }
precondition(learnedOdds.labels == 64 && estimate(5100,0) < initialHit)
precondition(FlashTreeFeedback(ranked: true).probability(5100, depth: 0, alt: false, prior: 0) == initialHit)
// Compact selector layout: a near tie at the first token with a strong
// independent continuation. The target decides which suffix can commit.
do {
    var v = [Int32](repeating: 0, count: 71)
    v[0] = 42
    for i in 0..<7 {
        v[1+i] = Int32(10+i)
        v[8+i] = 9990
        v[15+i] = Int32(20+i)
        v[22+i] = 5
        v[29+i] = Int32(30+i)
        v[50+i] = 9900
    }
    var planner = FlashAdaptiveFork(), costs = FlashTreeCosts()
    func choose(_ left: Int = 8, _ stops: [Int] = []) -> (block: [Int32], fork: FlashFork?) {
        planner.plan(v, block: Array(v.prefix(left)), limit: 7, remaining: left, stops: stops,
                     schedule: DFlash2.Schedule(), costs: costs)
    }
    precondition(choose().fork == nil && choose().block.count == 8)
    v[8] = 5100
    v[22] = 4800
    let pick = choose()
    precondition(pick.fork?.common == 1 && pick.fork!.suffix.prefix(3) == [20,31,32])
    precondition(pick.fork!.selected([20], block: pick.block))
    precondition(!pick.fork!.selected([10], block: pick.block))
    precondition(choose(8, [20]).fork == nil)
    precondition(choose(8, [32]).fork?.suffix.contains(32) != true)
    for left in 1...8 {
        let result = choose(left)
        precondition(result.block.count <= left)
        if let fork = result.fork {
            precondition(fork.common < result.block.count && fork.common + fork.suffix.count <= left)
            precondition(result.block.count + fork.suffix.count <= 12)
        }
    }
    let changed = planner.plan(v, block: [42,99], limit: 7, remaining: 8, stops: [],
                               schedule: DFlash2.Schedule(), costs: costs)
    precondition(changed.fork == nil && changed.block == [42,99])
    for _ in 0..<30 {
        for n in 3...12 { costs.record(rows: n, fork: true, ms: 75) }
    }
    precondition(choose().fork == nil)
    costs = FlashTreeCosts()
    planner.observe(v, verified: [10,12,13,14], stops: [])
    planner.observe(v, verified: [10,11,12], stops: [11])
    precondition(planner.labels == 3 && planner.misses == 1)
    for _ in 0..<120 { planner.observe(v, verified: [99,31,32], stops: []) }
    precondition(planner.labels == 123 && planner.misses == 121 && choose().fork == nil)
    planner = FlashAdaptiveFork()
    planner.observe(v, verified: [20,31,32], stops: [])
    planner.observe(v, verified: [20,31,32], stops: [], fork: pick.fork)
    planner.observe(v, verified: [20,31,32], stops: [20], fork: pick.fork)
    precondition(planner.labels == 2 && planner.misses == 2)
    precondition(planner.runnerHits == 2 && planner.covered == 1)
    planner = FlashAdaptiveFork()
    v[8] = 9990
    v[22] = 5
    v[11] = 5000
    v[25] = 4900
    v[43...45] = [36,35,34]
    v[64...66] = [9990,9990,9990]
    let late = choose()
    precondition(late.fork?.common == 4 && late.fork!.suffix.prefix(3) == [23,34,35])
    precondition(late.fork!.selected([10,11,12,23], block: late.block))
    precondition(!late.fork!.selected([10,11,88,23], block: late.block))
    let protected = planner.plan(v, block: Array(v.prefix(8)), limit: 7, remaining: 8, stops: [],
                                 schedule: DFlash2.Schedule(), costs: costs, protect: true)
    precondition(protected.block.count == 8)
    // An expensive wide tree should not suppress a cheap narrow one.
    costs = FlashTreeCosts(separateWide: true)
    let small = costs.cost(rows: 7, fork: true), large = costs.cost(rows: 12, fork: true)
    for _ in 0..<30 { costs.record(rows: 12, fork: true, ms: 75) }
    precondition(costs.cost(rows: 7, fork: true) == small)
    precondition(costs.cost(rows: 12, fork: true) > large)
    costs = FlashTreeCosts()
    for i in 0..<21 { v[29+i] = Int32(100+i); v[50+i] = 9900 }
    v[8...14] = [6500,2500,2500,2500,2500,2500,2500]
    v[22...28] = [3400,0,0,0,0,0,0]
    precondition(choose(5).fork == nil)
    planner = FlashAdaptiveFork(compactFallback: true)
    let odd = choose(5)
    precondition(odd.fork?.common == 1 && odd.block.count + odd.fork!.suffix.count == 7)
    planner = FlashAdaptiveFork(compactFallback: true)
    v[8...14] = [9990,9990,6500,8500,8500,8500,8500]
    v[22...28] = [0,0,3400,0,0,0,0]
    let trade = choose()
    precondition(planner.displaced == 2 && trade.block.count == 6)
    precondition(trade.fork?.suffix == [22,117])
    print("Adaptive verification: timing, confidence, early and late splits, stop and history bounds passed")
}
var prices = FlashTreeCosts()
func priced(_ width: Int, _ limit: Int = 7, _ stops: [Int] = []) -> FlashBestTree {
    FlashBestTree.measured(lattice, limit: limit, budget: width, stops: stops,
                           schedule: DFlash2.Schedule(), costs: prices)
}
for left in 1...8 {
    let short = FlashBestTree.measured(lattice, limit: 7, budget: 16, stops: [],
                                       schedule: DFlash2.Schedule(), costs: prices, remaining: left)
    precondition(short.block.count <= max(2, left))
    precondition(short.forks.allSatisfy { $0.common + $0.suffix.count <= left })
}
precondition(priced(4).forks.first?.suffix == [102,112])
for width in 4...16 {
    let choice = FlashBestTree.measured(lattice, limit: 7, budget: width, stops: [],
                                        schedule: DFlash2.Schedule(), costs: prices,
                                        feedback: FlashTreeFeedback(ranked: true))
    precondition(choice.block.count + choice.forks.reduce(0) { $0 + $1.suffix.count } <= width)
    precondition(choice.forks.first?.suffix.prefix(2) == [102,112])
}
precondition(priced(5).forks.first?.suffix == [102,112,113])
precondition(priced(5, 1).forks.isEmpty && priced(5, 7, [102]).forks.isEmpty)
let startPrice = prices.cost(rows: 4, fork: false)
prices.record(rows: 0, fork: true, ms: 2)
prices.record(rows: 4, fork: true, ms: .nan)
prices.record(rows: 4, fork: true, ms: 10000)
precondition(prices.observations == 0)
for _ in 0..<40 {
    for n in 3...5 { prices.record(rows: n, fork: true, ms: 100) }
}
precondition(prices.cost(rows: 4, fork: false) == startPrice && priced(5).forks.isEmpty)
prices = FlashTreeCosts()
let joint = choose(4)
precondition(joint.block == [42,101] && joint.forks.count == 1)
precondition(joint.forks[0].common == 1 && joint.forks[0].suffix == [102,112])
precondition(choose(5).forks[0].suffix == [102,112,113])
precondition(choose(8, 1).block == [42,101] && choose(8, 1).forks.isEmpty)
precondition(choose(8, 7, [102]).forks.isEmpty)
precondition(choose(8, 7, [112]).forks[0].suffix == [102])
var learned = DFlash2.Schedule()
let beforeSibling = learned.chance(4900, depth: 0)
let beforeTail = learned.chance(9900, depth: 1)
precondition(joint.learn(&learned, primary: 0, selected: nil, kept: 1) == 1)
precondition(learned.chance(4900, depth: 0) < beforeSibling)
precondition(learned.chance(9900, depth: 1) == beforeTail)
precondition(joint.learn(&learned, primary: 0, selected: 0, kept: 3) == 2)
precondition(learned.chance(9900, depth: 1) > beforeTail)
addEdge(0, 0, 9, 101, 2700)
addEdge(0, 1, 2, 102, 2600)
addEdge(0, 2, 6, 103, 2400)
addEdge(0, 3, 7, 104, 2300)
addEdge(3, 0, 3, 112, 1000)
let siblings = choose(5)
precondition(siblings.forks.map { $0.suffix } == [[102],[103],[104]])
precondition(siblings.forks.filter { $0.selected([104], block: siblings.block) }.count == 1)
for group in 1...96 {
    for rank in 0..<4 {
        addEdge(group, rank, Int32(rank), Int32(1000 + group*4 + rank), Int32(4000 - rank*1000))
    }
}
for width in 4...16 {
    for depth in 1...7 {
        for adaptive in [true,false] {
            let measuredTree = priced(width, depth)
            precondition(measuredTree.forks.count <= 3 && measuredTree.block.count >= 2)
            precondition(measuredTree.block.count + measuredTree.forks.reduce(0) { $0 + $1.suffix.count } <= width)
            for (i, b) in measuredTree.forks.enumerated() {
                precondition(b.common < measuredTree.block.count && b.common + b.suffix.count <= depth + 1)
                precondition(measuredTree.forkScores[i].count == b.suffix.count)
            }
            let tree = choose(width, depth, [], adaptive)
            let used = tree.forks.reduce(tree.block.count) { $0 + $1.suffix.count }
            precondition(used <= width && tree.forks.count <= 3)
            precondition(tree.block.count <= depth+1 && tree.block.count == tree.scores.count+1)
            for (i, branch) in tree.forks.enumerated() {
                precondition(branch.common > 0 && branch.common < tree.block.count)
                precondition(branch.common + branch.suffix.count <= depth+1)
                precondition(branch.suffix.count == tree.forkScores[i].count)
            }
        }
    }
}
print("Best-first row replacement, sibling labels, conditional continuations and width bounds passed")

for limit in 1...7 {
    precondition(DFlash2.depth(ArraySlice(repeating: 10000, count: 7), limit: limit) == limit)
    precondition(DFlash2.depth(ArraySlice(repeating: 0, count: 7), limit: limit) == min(limit, 2))
}
precondition(DFlash2.depth([10000,10000,10000,0,10000,10000,10000], limit: 7) == 3)

let initial = DFlash2.Schedule()
let strong = [Int32](repeating: 10000, count: 8).dropFirst()
func trimmed(_ scores: ArraySlice<Int32>, _ remaining: Int = 8,
             _ stops: [Int] = [], _ limit: Int = 7) -> Int {
    DFlash2.trimmedDepth(scores, path: [90,1,2,3,4,5,6,7], limit: limit,
                         remaining: remaining, stops: stops, schedule: initial)
}
for limit in 0...7 {
    for remaining in 1...9 {
        precondition(trimmed(strong, remaining, [90], limit) == min(limit, remaining-1))
    }
}
precondition(trimmed(strong, 8, [1]) == 0)
precondition(trimmed(strong, 8, [6,4]) == 3)
precondition(trimmed(strong, 3, [6,4]) == 2)
precondition(trimmed(strong.prefix(3)) == 3)
precondition(trimmed([10000,1000,1000,0,0,0,0,0].dropFirst()) == 1)
precondition(trimmed([5000,3000,0,0,0,0,0]) == 2)
print("Draft trimming, request bounds and stop handling passed")
var budget = DFlash2.ExpertBudget()
for limit in 0...7 {
    let good = ArraySlice<Int32>(repeating: 10000, count: 7)
    let bad = ArraySlice<Int32>(repeating: 0, count: 7)
    precondition(budget.depth(good, limit: limit, schedule: initial) == limit)
    precondition(budget.depth(bad, limit: limit, schedule: initial) == min(limit, 2))
}
let edge: ArraySlice<Int32> = [10000,10000,5500,0,10000,10000,10000]
precondition(budget.depth(edge, limit: 7, schedule: initial) == 3)
for _ in 0..<80 { budget.record(depth: 7, kept: 8, schedule: initial) }
precondition(budget.depth(edge, limit: 7, schedule: initial) == 2)
for _ in 0..<80 { budget.record(depth: 2, kept: 1, schedule: initial) }
precondition(budget.depth(edge, limit: 7, schedule: initial) == 3)
precondition(budget.depth(edge.prefix(1), limit: 7, schedule: initial) == 1)
// Every prefix still passes through the ordinary depth cap. Test
// nonzero slice offsets too, matching the selector's packed output.
for code in 0..<2187 {
    var n = code
    var values: [Int32] = [123]
    for _ in 0..<7 {
        values.append([1000,5500,9900][n % 3])
        n /= 3
    }
    let scores = values.dropFirst()
    let original = DFlash2.depth(scores, limit: 7, schedule: initial)
    let cut = budget.depth(scores, limit: 7, schedule: initial)
    precondition((2...original).contains(cut))
    for cap in 1...7 {
        let bounded = budget.depth(scores, limit: cap, schedule: initial)
        precondition(bounded <= cap && bounded >= min(2, cap))
        precondition(bounded <= DFlash2.depth(scores, limit: cap, schedule: initial))
    }
}
print("Expert budget bounds, marginal cost, backoff and recovery passed")

var fit = DFlash2.Schedule()
let low = fit.probability(3000)
let high = fit.probability(9000)
let unseen = fit.probability(7000)
for _ in 0..<64 {
    fit.observe([3000,9000,7000], accepted: 1, ms: 25)
    fit.observe([3000,9000,7000,7000,7000,7000,7000], accepted: 1, ms: 41)
}
precondition(fit.probability(3000) > low && fit.probability(9000) < high)
precondition(fit.probability(7000) == unseen)
precondition(fit.slope > 3 && fit.overhead > 0)
var calibrated = DFlash2.Schedule()
let prior = calibrated.cost(8)
calibrated.record(rows: 8, scores: [8000,8000,8000], accepted: 1, ms: 9999)
precondition(calibrated.cost(8) == prior)
for _ in 0..<20 {
    calibrated.record(rows: 8, scores: [8000,8000,8000], accepted: 1, ms: 40)
}
precondition(calibrated.cost(8) > prior && calibrated.samples == 21)
precondition(calibrated.chance(8000, depth: 0) > calibrated.chance(8000, depth: 1))
precondition(calibrated.chance(8000, depth: 2) == calibrated.probability(8000))
let before = fit.slope
fit.observe([3000,9000], accepted: 0, ms: .nan)
precondition(fit.slope == before)
print("Measured verification costs and acceptance calibration passed")
let source = (1...50).map(Int32.init)
var copy = FlashCopy(source)
copy.record(source.prefix(7), copied: nil)
precondition(copy.propose(remaining: 10, mtp: 4) == nil)
copy.record([8], copied: nil)
precondition(copy.propose(remaining: 4, mtp: 4) == nil)
precondition(copy.propose(remaining: 20, mtp: 4) == Array(source[8..<15]))
copy.record(source[8..<16], copied: 7)
precondition(copy.propose(remaining: 6, mtp: 4) == Array(source[16..<22]))
// Only the accepted token and target correction may advance the suffix.
copy.record([17, 99], copied: 6)
precondition(copy.accepted == 8 && copy.proposed == 13)
copy.record(source.prefix(8), copied: nil)
for _ in 0..<3 { precondition(copy.propose(remaining: 20, mtp: 4) == nil) }
precondition(copy.propose(remaining: 20, mtp: 4) == Array(source[8..<15]))
var stop = FlashCopy(Array(source.prefix(10)) + [248044] + source.suffix(20))
stop.record(source.prefix(8), copied: nil)
precondition(stop.propose(remaining: 40, mtp: 4) == nil)
var repeated = FlashCopy(source + [100] + source[2..<10] + [99,99,99,99,99,99,99])
repeated.record(source.prefix(10), copied: nil)
precondition(repeated.propose(remaining: 40, mtp: 4) == Array(source[10..<17]))
print("Copy matching, limits, partial rejection, cooldown and control boundary passed")

var wideHistory = FlashHistory(source, minimum: 24)
wideHistory.record(source.prefix(24))
precondition(wideHistory.propose(limit: 15, wide: true) == Array(source[24..<39]))
wideHistory.record(source[24..<40], copied: 15)
precondition(wideHistory.propose(limit: 12, wide: true) == Array(source[40..<47]))
var longMatch = FlashHistory(source, minimum: 24)
longMatch.record(source.prefix(23))
precondition(longMatch.propose(limit: 7) == nil)
longMatch.record([24])
precondition(longMatch.propose(limit: 7) == Array(source[24..<31]))
var history = FlashHistory(source)
history.record(source.prefix(15))
precondition(history.propose(limit: 7) == nil)
history.record([16])
precondition(history.propose(limit: 1) == nil)
precondition(history.propose(limit: 7) == Array(source[16..<23]))
history.record(source[16..<24], copied: 7)
precondition(history.propose(limit: 5) == Array(source[24..<29]))
history.record([25, 99], copied: 5)
precondition(history.attempts == 2 && history.accepted == 8 && history.proposed == 12)
history.record(source.prefix(16))
for _ in 0..<3 { precondition(history.propose(limit: 7) == nil) }
precondition(history.propose(limit: 7) == Array(source[16..<23]))
// A disagreeing target bonus invalidates the saved continuation.
history.record(source[16..<23] + [999], copied: 7)
precondition(history.propose(limit: 7) == nil)
var generated = FlashHistory([])
generated.record(source[...])
generated.record(source.prefix(16))
precondition(generated.propose(limit: 7) == Array(source[16..<23]))
var boundary = FlashHistory(Array(source.prefix(19)) + [248044] + source.suffix(20))
boundary.record(source.prefix(16))
precondition(boundary.propose(limit: 7) == nil)
var isolated = FlashHistory([])
isolated.record(source.prefix(16))
precondition(isolated.propose(limit: 7) == nil)
print("DFlash2 prompt and output history, continuation, rejection and isolation passed")

do {
    let whole = (1...120).map(Int32.init)
    precondition(FlashBlend.budget(width: 15, remaining: 15) == 15)
    precondition(FlashBlend.budget(width: 15, remaining: 14) == 13)
    precondition(FlashBlend.budget(width: 15, remaining: 1) == 0)
    precondition(FlashBlend.budget(width: 7, remaining: 7) == 6)
    var index = FlashHistory(whole, minimum: 4)
    index.record(whole.prefix(12))
    precondition(index.continuation(limit: 0, stops: []) == nil)
    precondition(index.continuation(limit: 15, stops: [13]) == nil)
    precondition(index.continuation(limit: 15, stops: [16])?.path == [13,14,15])
    let first = index.continuation(limit: 15, stops: [])!
    precondition(first.length == 12 && first.votes == 1)
    var controller = FlashBlend()
    precondition(controller.bypass(first, wide: true) == nil)
    let schedule = DFlash2.Schedule(columnCost: true)
    let ranks = [Int32](repeating: 0, count: 7)
    let path = Array(whole[11..<19]) + [Int32](repeating: 9000, count: 7)
    let short = controller.select(first, ranks: ranks, draft: path, limit: 7, stops: [], schedule: schedule)
    precondition(short == Array(whole[11..<19]))
    controller.observe(first, ranks: ranks, verified: whole[12..<20])
    index.record(whole[12..<20], match: first)
    let follow = index.continuation(limit: 15, stops: [])!
    precondition(follow.length == 20 && follow.path == Array(whole[20..<35]))
    index.record([21, 22, 900], match: follow)
    precondition(index.continuation(limit: 15, stops: []) == nil)

    // Separate the examples so the query matches 12 IDs, not a 64-ID
    // cyclic run that already qualifies for bypass without a vote.
    let example = whole + [Int32(248044)]
    var many = FlashHistory(example + example + example, minimum: 4)
    many.record(whole.prefix(12))
    let consensus = many.continuation(limit: 15, stops: [])!
    precondition(consensus.votes == 3)
    precondition(controller.bypass(consensus, wide: true) == Array(whole[12..<27]))
    var conflict = whole
    conflict[14] = 600
    var split = FlashHistory(example + conflict + [248044] + example, minimum: 4)
    split.record(whole.prefix(12))
    precondition(split.continuation(limit: 15, stops: [])?.votes == 0)
    let strong = FlashBlend.Match(length: 64, path: first.path, end: first.end, votes: 1)
    precondition(controller.bypass(strong, wide: true) == first.path)
    // Only the reached mismatch can train the bypass gate.
    controller.observe(strong, ranks: [], verified: [999])
    precondition(controller.bypass(strong, wide: true) == nil)
    var low = path
    low[5] = 700
    low[12] = 1100
    let other: [Int32] = [0, 0, 0, 0, 1, 0, 0]
    let reranked = controller.select(first, ranks: other, draft: low, limit: 7, stops: [], schedule: schedule)
    precondition(reranked[5] == 17 && controller.changed == 1)
    controller.observe(first, ranks: other, verified: whole[12..<20])
    precondition(controller.wins == 1 && controller.losses == 0)
    let limited = controller.select(first, ranks: other, draft: low, limit: 3, stops: [], schedule: schedule)
    precondition(limited.count <= 4)
    low[3] = 248044
    precondition(controller.select(first, ranks: other, draft: low, limit: 7,
                                   stops: [], schedule: schedule) == [12,13,14])
    var fenced = FlashHistory([1,2,3,4,5,248044,7,8,9,10,11], minimum: 4)
    fenced.record([1,2,3,4])
    precondition(fenced.continuation(limit: 15, stops: [])?.path == [5])
    print("History blending, consensus, cursor, confidence, feedback and control boundaries passed")
}

for cap in 2...6 {
    var d = FlashDepth(maximum: cap)
    d.observe(proposed: cap, accepted: 0)
    precondition(d.current == cap)
    d.observe(proposed: cap, accepted: cap)
    d.observe(proposed: cap, accepted: 0)
    precondition(d.current == cap)
    for _ in 0..<10 { d.observe(proposed: d.current, accepted: 0) }
    precondition(d.current == 2)
    d.observe(proposed: 1, accepted: 1)
    d.observe(proposed: 2, accepted: 2)
    precondition(d.current == 2)
    for _ in 0..<10 { d.observe(proposed: d.current, accepted: d.current) }
    precondition(d.current == cap)
}
print("Depth limits, hysteresis, backoff and recovery passed")
"""
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "main.swift"
    path.write_text(controller + checks)
    subprocess.run(["swift", "-module-cache-path", tmp, str(path)], check=True)
