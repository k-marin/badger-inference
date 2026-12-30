// This client cannot change when the cache is upgraded.
public func remember(_ cache: Cache, key: String, now: Int) -> String? {
    cache.put(key, value: "saved", now: now, ttl: 10)
    return cache.get(key, now: now)
}
