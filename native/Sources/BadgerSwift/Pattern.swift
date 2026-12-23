// Speculative proposals from this reply alone. Runs of decimal digits are
// single fields, so a transition like 99 -> 100 does not break the period.
// Candidates carry no authority: the worker verifies every position.
struct PatternDraft {
  private struct Field {
    var symbol: Int32
    var value = 0
    var places = 0
  }
  private var fields = [Field]()
  private let zero: Int32
  init(zero: Int32) { self.zero = zero }

  mutating func append(_ token: Int32) {
    let digit = Int(token) - Int(zero)
    if (0...9).contains(digit) {
      if fields.last?.symbol != -1 { fields.append(Field(symbol: -1)) }
      let i = fields.count - 1
      if fields[i].places < 9 { fields[i].value = fields[i].value * 10 + digit }
      fields[i].places += 1
    } else {
      fields.append(Field(symbol: token))
    }
  }

  func propose(limit: Int) -> [Int32] {
    let end = fields.count
    guard end >= 6, limit >= 8, fields[end-1].symbol != -1 else { return [] }
    periods: for p in 2...min(96, end/2) {
      guard fields[end-1].symbol == fields[end-1-p].symbol else { continue }
      var changes = false
      for j in (end-p)..<end {
        let a = fields[j-p], b = fields[j]
        if a.symbol != b.symbol || a.places > 9 || b.places > 9 { continue periods }
        changes = changes || a.value != b.value
      }
      if !changes { continue }
      // Require a third occurrence of short patterns to avoid false starts.
      if p <= 5 {
        if end < 3*p { continue }
        for j in (end-p)..<end {
          let a = fields[j-2*p], b = fields[j-p], c = fields[j]
          if a.symbol != b.symbol || c.value-b.value != b.value-a.value { continue periods }
        }
      }
      var draft = [Int32]()
      for cycle in 1...limit {
        for j in (end-p)..<end {
          let a = fields[j-p], b = fields[j]
          if b.symbol >= 0 {
            draft.append(b.symbol)
          } else {
            let value = b.value + cycle * (b.value-a.value)
            if value < 0 { return draft }
            let text = String(value)
            if a.places == b.places && text.count < b.places {
              draft += Array(repeating: zero, count: b.places-text.count)
            }
            for byte in text.utf8 { draft.append(zero + Int32(byte - 48)) }
          }
          if draft.count >= limit { return Array(draft.prefix(limit)) }
        }
      }
    }
    return []
  }
}
