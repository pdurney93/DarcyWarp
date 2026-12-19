// SPDX-License-Identifier: AGPL-3.0-or-later
// Scalar-order FP64 comparison for one compact projection plus partial dots.
static __attribute__((noinline)) void step(
    double *restrict w, const double *restrict v, const double *restrict next,
    const double *alpha, double *column, double *restrict partials, int n) {
    for (int start = 0; start < n; start += 256) {
        int end = start + 256 < n ? start + 256 : n;
        double sum = 0.;
        for (int i = start; i < end; ++i) {
            double x = w[i] - *alpha * v[i];
            sum += x * next[i];
            w[i] = x;
        }
        partials[start / 256] = sum;
    }
    *column = *alpha;
}
void run(double *w, const double *v, const double *next, const double *alpha,
         double *column, double *partials, int n, int reps) {
    for (int rep = 0; rep < reps; ++rep) step(w, v, next, alpha, column, partials, n);
}
