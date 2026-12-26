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
