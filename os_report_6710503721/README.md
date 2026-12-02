# OS Report 2026

Student name: Kitsadee Thongbankao  
Student ID: 6710503721

Educational programs; not intended for production use. OpenAI Codex assisted
with code, experiment tooling, measurements and figures. AI use is also
disclosed in the report. No SKILL file was used.

## Requirements

Linux with readable `/proc/PID/smaps`, GCC with OpenMP, and Python 3.8+.
Only the C/OpenMP runtime and Python standard library are required.
Run the commands below from this directory.

## 1. Parallel matrix multiplication

```bash
gcc -O2 -Wall -Wextra -Wpedantic -fopenmp \
    1_parallel_6710503721/parallel.c -o /tmp/os_parallel_6710503721 -lm
/tmp/os_parallel_6710503721 400 4 5 32 blocked
/tmp/os_parallel_6710503721 400 4 5 32 row
```

Arguments are positional and optional: `n threads repeats tile algorithm`.
Defaults: `400`, `min(4, omp_get_max_threads())`, `3`, `32`, `blocked`.
Use fewer threads in the examples if fewer than four processors are available.
Algorithm is `row` or `blocked`; tile is unused in row mode. All numerical
arguments must be positive integers. Matrix allocations are limited to
256 MiB, and threads cannot exceed the processors available to the process.

Row distributes output rows; blocked distributes output tiles. Each output
element has one owning thread. Both use O(n³) arithmetic and O(n²) matrix storage.

Each launch performs one warm-up and then `repeats` timed multiplications.
Timing includes resetting C and multiplication, excluding allocation, input
generation and validation. Output includes timings in seconds, checksum,
validation, matrix allocation sizes in MiB, and whole-process peak RSS in KiB.
Peak RSS includes initialization and validation and may inherit a pre-exec
launcher's memory high-water mark; it is distinct from matrix allocation size.

For n ≤ 400, every result is checked against a serial reference using a fourth
matrix. Larger n check 32 deterministic entries, including the four corners.
Validation fails with a nonzero exit status for a checked non-finite result or
absolute error ≥ 1e-9. Checksums alone do not prove correctness.

Optional CPU affinity comparison (choose CPU IDs allowed on your machine):

```bash
taskset -pc $$
# Example only: requires CPUs 0-3 to be available.
taskset -c 0-3 /tmp/os_parallel_6710503721 800 4 5 32 row
```

## 2. Memory map visualization

```bash
python3 2_mmap_6710503721/mmap.py
python3 2_mmap_6710503721/mmap.py --output /tmp/memory_map_6710503721.html
# Replace 1234 with a live process you have permission to inspect.
python3 2_mmap_6710503721/mmap.py --pid 1234 --sort rss --limit 30 \
    --output /tmp/memory_map_6710503721.html
python3 2_mmap_6710503721/mmap.py --pid 1234 --watch 1 \
    --output /tmp/memory_map_6710503721.html
```

Without `--pid`, the tool inspects itself. Open the output HTML in a browser.
`--watch 1` refreshes approximately every second; Ctrl+C stops monitoring and
keeps the last snapshot. `--sort` accepts `rss` (default), `size`, or `address`.
`--limit` defaults to 60 displayed regions; totals always include all regions.

The tool groups file, heap, stack, anonymous and special mappings. Virtual size
is mapped address space; RSS counts resident pages including shared pages;
PSS apportions shared resident pages. Some special mappings are excluded from
these counters. Snapshots can change while being read.

The target must exist and its smaps must be readable. The output directory must
exist; an existing output file is replaced. Read/write errors return a nonzero
exit status. The tool reads target metadata without modifying target memory.

## Resource use and files

Matrix multiplication uses CPU and memory temporarily; Ctrl+C stops it.
Neither program changes global OS settings or creates a persistent service.
Keep generated executables and HTML outside this submission directory.

Submission contents:

```text
os_report_6710503721/
├── README.md
├── report_6710503721.pdf
├── 1_parallel_6710503721/
│   └── parallel.c
└── 2_mmap_6710503721/
    └── mmap.py
```

Each program is a single C or Python source file, so no Makefile is required.
