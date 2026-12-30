// Existing public interface. The caller supplies a monotonic clock in seconds.
public final class Cache {
    private let capacity: Int
    private var values: [String: String] = [:]

    public init(capacity: Int) {
        self.capacity = capacity
    }

    public func put(_ key: String, value: String, now: Int, ttl: Int) {
        if values.count >= capacity, let victim = values.keys.sorted().first {
            values.removeValue(forKey: victim)
        }
        values[key] = value
    }

    public func get(_ key: String, now: Int) -> String? {
        values[key]
    }

    public func count(now: Int) -> Int {
        values.count
    }
}
