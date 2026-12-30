// Launch one checked positional-read batch while the host submits Metal work.
// Python owns all destination buffers through join_rows, including on failure.
#include <dispatch/dispatch.h>
#include <cerrno>
#include <new>
#include <cstdlib>
#include <cstddef>

struct Range;
extern "C" int read_ranges(Range *, size_t);
extern "C" void enqueue_ranges(dispatch_group_t, Range *, size_t);
extern "C" int range_status(Range *, size_t);
struct Batch {
    Range *ranges;
    size_t count;
    dispatch_group_t group;
    int result;
};

extern "C" void start_rows_checked(Range *ranges, size_t count, Batch **out) {
    if (!ranges || !count || count > 256) return;
    auto *b = new (std::nothrow) Batch{ranges, count, dispatch_group_create(), 0};
    if (!b) return;
    static const bool direct = [] {
        const char *v = std::getenv("BADGER_DIRECT_ROWS");
        return v && v[0] == '1' && !v[1];
    }();
    if (direct && count <= 32) {
        enqueue_ranges(b->group, ranges, count);
        *out = b;
        return;
    }
    dispatch_group_async_f(b->group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           b, [](void *arg) {
        auto *batch = static_cast<Batch *>(arg);
        batch->result = read_ranges(batch->ranges, batch->count);
    });
    *out = b;
}

extern "C" int join_rows(Batch *b) {
    if (!b) return EINVAL;
    dispatch_group_wait(b->group, DISPATCH_TIME_FOREVER);
    int result = b->result ? b->result : range_status(b->ranges, b->count);
    dispatch_release(b->group);
    delete b;
    return result;
}
