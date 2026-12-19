// SPDX-License-Identifier: AGPL-3.0-or-later
// Linux x86-64. Profile this process only, using one CPU clock per existing
// worker. Record instruction pointers in memory, symbolize after stopping.
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdatomic.h>
#include <time.h>
#include <ucontext.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "Signal handler requires lock-free int");
enum { THREADS = 16, CAPACITY = 300000 };
static timer_t timers[THREADS];
static struct sigaction old;
static _Atomic int count;
static _Atomic int phase;
struct sample {
    uintptr_t ip;
    int thread, stage;
};
struct sample samples[CAPACITY];

static void take_sample(int sig, siginfo_t *si, void *ctx) {
    (void)sig;
    int n = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
    if (n < CAPACITY) {
        samples[n].ip = ((ucontext_t *)ctx)->uc_mcontext.gregs[REG_RIP];
        samples[n].thread = si->si_value.sival_int;
        samples[n].stage = atomic_load_explicit(&phase, memory_order_relaxed);
    }
}

static void clear_timers(int n) {
    for (int i=0; i<n; i++) timer_delete(timers[i]);
    sigaction(SIGPROF, &old, NULL);
}

int begin(const int *tids, int n, int ns) {
    if (n < 1 || n > THREADS) return EINVAL;
    struct sigaction sa = {.sa_flags=SA_RESTART|SA_SIGINFO, .sa_sigaction=take_sample};
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, NULL, &old) != 0) return errno;
    if (old.sa_handler != SIG_DFL) return EBUSY;
    if (sigaction(SIGPROF, &sa, NULL)) return errno;
    struct itimerspec its = {.it_interval.tv_nsec = ns, .it_value.tv_nsec = ns};
    int created = 0;
    for (int i=0; i<n; i++) {
        // Linux MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED)
        clockid_t clock = (clockid_t)((~(unsigned)tids[i] << 3) | 6u);
        struct sigevent ev = {.sigev_notify=SIGEV_THREAD_ID, .sigev_signo=SIGPROF,
                               .sigev_value.sival_int=i};
        ev._sigev_un._tid = tids[i];
        if (timer_create(clock, &ev, &timers[i])) break;
        ++created;
        if (timer_settime(timers[i], 0, &its, NULL)) break;
        if (created == n) return 0;
    }
    int error = errno;
    clear_timers(created);
    return error;
}
void stage(int id) { atomic_store_explicit(&phase, id, memory_order_relaxed); }
int finish(int n) {
    clear_timers(n);
    return count < CAPACITY ? count : -1;
}
