#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdint.h>
#include <sys/types.h>
#include <unistd.h>

// Keep in sync with Range in badger_inference/muse_io.py. Each destination
// is bounds-checked by the caller and belongs to a single job until return.
typedef struct Range {
    void *dst;
    int64_t off;
    size_t n;
    int fd;
    int error;
} Range;

static void run(void *ctx, size_t i) {
    Range *r = (Range *)ctx + i;
    size_t done = 0;
    while (done < r->n) {
        ssize_t n = pread(r->fd, (char *)r->dst + done, r->n - done, r->off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            r->error = n < 0 ? errno : EIO;
            return;
        }
        done += n;
    }
}

int read_ranges(Range *r, size_t n) {
    if (!n || n > 256) return EINVAL;
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n, queue, r, run);
    for (size_t i = 0; i < n; i++) {
        if (r[i].error) return r[i].error;
    }
    return 0;
}

// Submit disjoint destinations directly, avoiding a worker waiting inside
// dispatch_apply. The owner must join before inspecting any range.
static void single_range(void *ctx) { run(ctx, 0); }

void enqueue_ranges(dispatch_group_t group, Range *r, size_t n) {
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (size_t i = 0; i < n; ++i)
        dispatch_group_async_f(group, queue, r + i, single_range);
}

int range_status(Range *r, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (r[i].error) return r[i].error;
    return 0;
}

// Transfer only confirmed, privately staged expert slabs. The synchronous
// group is a publication barrier for all destinations, including scales.
#include <string.h>
typedef struct {
    void *dst;
    const void *src;
    size_t n;
} CopySpan;

static void copy_span(void *ctx, size_t i) {
    const CopySpan *span = (CopySpan *)ctx + i;
    memcpy(span->dst, span->src, span->n);
}

int copy_expert(const CopySpan *parts, size_t count) {
    if (!parts || !count || count > 6) return EINVAL;
    CopySpan chunks[96];
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        const CopySpan *p = parts + i;
        if (!p->dst || !p->src || !p->n) return EINVAL;
        for (size_t off = 0; off < p->n;) {
            if (used == 96) return EINVAL;
            size_t width = p->n - off;
            if (width > 1048576) width = 1048576;
            chunks[used++] = (CopySpan){(char *)p->dst + off, (const char *)p->src + off, width};
            off += width;
        }
    }
    dispatch_apply_f(used, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     chunks, copy_span);
    return 0;
}
