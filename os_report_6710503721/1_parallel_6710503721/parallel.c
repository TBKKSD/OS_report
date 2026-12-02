/* Educational OpenMP experiment: row-wise versus blocked multiplication. */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

static int positive_int(const char *text, int *value) {
    char *end;
    errno = 0;
    long parsed = strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || parsed <= 0 || parsed > INT_MAX)
        return 0;
    *value = (int)parsed;
    return 1;
}

static size_t smaller(size_t a, size_t b) { return a < b ? a : b; }

static void initialize(double *a, double *b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            a[i * n + j] = ((i + j) % 100) / 100.0;
            b[i * n + j] = ((i * 3 + j * 7) % 100) / 100.0;
        }
}

static void multiply_rows(const double *a, const double *b, double *c, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) c[i * n + j] = 0.0;
        for (size_t k = 0; k < n; ++k) {
            double value = a[i * n + k];
            for (size_t j = 0; j < n; ++j)
                c[i * n + j] += value * b[k * n + j];
        }
    }
}

/* Each (ii, jj) iteration owns one disjoint output tile for all k tiles.
   No two threads write the same C element, so no locks or atomics are needed. */
static void multiply_blocked(const double *a, const double *b, double *c,
                             size_t n, size_t tile) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t ii = 0; ii < n; ii += tile)
        for (size_t jj = 0; jj < n; jj += tile) {
            size_t i_end = smaller(ii + tile, n);
            size_t j_end = smaller(jj + tile, n);
            for (size_t i = ii; i < i_end; ++i)
                for (size_t j = jj; j < j_end; ++j)
                    c[i * n + j] = 0.0;
            for (size_t kk = 0; kk < n; kk += tile) {
                size_t k_end = smaller(kk + tile, n);
                for (size_t i = ii; i < i_end; ++i)
                    for (size_t k = kk; k < k_end; ++k) {
                        double value = a[i * n + k];
                        for (size_t j = jj; j < j_end; ++j)
                            c[i * n + j] += value * b[k * n + j];
                    }
            }
        }
}

/* Independent serial dot-product reference, outside the timed region. */
static void multiply_reference(const double *a, const double *b, double *c,
                               size_t n) {
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k)
                sum += a[i * n + k] * b[k * n + j];
            c[i * n + j] = sum;
        }
}

int main(int argc, char **argv) {
    int n_arg = 400, threads = smaller(4, (size_t)omp_get_max_threads());
    int repeats = 3, tile_arg = 32;
    int *parameters[] = {&n_arg, &threads, &repeats, &tile_arg};
    if (argc > 6) {
        fprintf(stderr, "Usage: %s [n [threads [repeats [tile [blocked|row]]]]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    for (int i = 1; i < argc && i <= 4; ++i)
        if (!positive_int(argv[i], parameters[i - 1])) {
            fprintf(stderr, "n, threads, repeats and tile must be positive integers <= %d\n", INT_MAX);
            return EXIT_FAILURE;
        }
    const char *algorithm = argc == 6 ? argv[5] : "blocked";
    if (strcmp(algorithm, "blocked") && strcmp(algorithm, "row")) {
        fprintf(stderr, "Algorithm must be blocked or row\n");
        return EXIT_FAILURE;
    }
    size_t n = (size_t)n_arg, tile = (size_t)tile_arg;
    if (n > SIZE_MAX / n || n * n > SIZE_MAX / sizeof(double) / 4) {
        fprintf(stderr, "Matrix size is too large\n");
        return EXIT_FAILURE;
    }
    size_t count = n * n, bytes = count * sizeof(double);
    /* Bound this educational tool's matrix allocations to 256 MiB. */
    size_t matrices = n <= 400 ? 4 : 3;
    if (bytes > (256u * 1024u * 1024u) / matrices ||
        threads > omp_get_num_procs()) {
        fprintf(stderr, "Limit: 256 MiB of matrices and no more threads than available processors\n");
        return EXIT_FAILURE;
    }
    double *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
    double *reference = n <= 400 ? malloc(bytes) : NULL;
    if (!a || !b || !c || (n <= 400 && !reference)) {
        fprintf(stderr, "Cannot allocate matrices for n = %zu\n", n);
        free(a); free(b); free(c); free(reference);
        return EXIT_FAILURE;
    }
    initialize(a, b, n);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int actual_threads = 0;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
    double total = 0.0, minimum = HUGE_VAL;
    /* Run -1 is a warm-up. Each multiplication resets its own output. */
    for (int run = -1; run < repeats; ++run) {
        double start = omp_get_wtime();
        if (!strcmp(algorithm, "blocked"))
            multiply_blocked(a, b, c, n, tile);
        else
            multiply_rows(a, b, c, n);
        double elapsed = omp_get_wtime() - start;
        if (run >= 0) {
            printf("run %d seconds        : %.12f\n", run + 1, elapsed);
            total += elapsed;
            if (elapsed < minimum) minimum = elapsed;
        }
    }
    long double checksum = 0.0;
    for (size_t i = 0; i < count; ++i) checksum += c[i];
    printf("algorithm            : %s\n", algorithm);
    printf("n                    : %zu\n", n);
    printf("tile size            : %zu%s\n", tile, !strcmp(algorithm, "row") ? " (unused)" : "");
    printf("requested threads    : %d\n", threads);
    printf("actual threads       : %d\n", actual_threads);
    printf("repeats              : %d\n", repeats);
    printf("average time         : %.9f seconds\n", total / repeats);
    printf("minimum time         : %.9f seconds\n", minimum);
    printf("matrix memory        : %.3f MiB\n", 3.0 * bytes / (1024 * 1024));
    printf("peak matrix memory   : %.3f MiB\n", (reference ? 4.0 : 3.0) * bytes / (1024 * 1024));
    printf("checksum             : %.6Lf\n", checksum);
    int status = EXIT_SUCCESS;
    if (reference) {
        multiply_reference(a, b, reference, n);
        double max_error = 0.0;
        for (size_t i = 0; i < count; ++i) {
            double error = fabs(reference[i] - c[i]);
            if (!isfinite(c[i]) || !isfinite(error)) {
                max_error = HUGE_VAL;
                break;
            }
            if (error > max_error) max_error = error;
        }
        printf("maximum error        : %.12e\n", max_error);
        printf("validation           : %s\n", max_error < 1e-9 ? "PASS" : "FAIL");
        if (!(max_error < 1e-9)) status = EXIT_FAILURE;
    } else {
        /* Check corners and deterministic interior entries in O(32*n). */
        double max_error = 0.0;
        for (size_t sample = 0; sample < 32; ++sample) {
            size_t i = sample < 4 ? (sample / 2) * (n - 1) : (sample * 97 + 13) % n;
            size_t j = sample < 4 ? (sample % 2) * (n - 1) : (sample * 53 + 7) % n;
            double expected = 0.0;
            for (size_t k = 0; k < n; ++k)
                expected += a[i * n + k] * b[k * n + j];
            double error = fabs(expected - c[i * n + j]);
            if (!isfinite(error) || !isfinite(c[i * n + j])) {
                max_error = HUGE_VAL;
                break;
            }
            if (error > max_error) max_error = error;
        }
        printf("maximum error        : %.12e\n", max_error);
        printf("validation           : %s (32 sampled entries; not full validation)\n",
               max_error < 1e-9 ? "PASS" : "FAIL");
        if (!(max_error < 1e-9)) status = EXIT_FAILURE;
    }
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        printf("peak RSS KiB         : %ld\n", usage.ru_maxrss);
    free(a); free(b); free(c); free(reference);
    return status;
}
