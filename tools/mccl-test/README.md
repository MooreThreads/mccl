# MCCL Tests

These tests check both the performance and the correctness of [MCCL](http://github.com/mthreads/mccl) operations.

## Build

To build the tests, just type `make`.

If MUSA is not installed in /usr/local/musa, you may specify MUSA\_HOME. Similarly, if MCCL is not installed in /usr, you may specify MCCL\_HOME.

```shell
$ make MUSA_HOME=/path/to/musa MCCL_HOME=/path/to/mccl GENCODE="--cuda-gpu-arch=mp_22"
```

MCCL tests rely on MPI to work on multiple processes, hence multiple nodes. If you want to compile the tests with MPI support, you need to set MPI=1 and set MPI\_HOME to the path where MPI is installed.

```shell
$ make MPI=1 MPI_HOME=/path/to/mpi MUSA_HOME=/path/to/musa MCCL_HOME=/path/to/mccl GENCODE="--cuda-gpu-arch=mp_22"
```

## Usage

MCCL tests can run on multiple processes, multiple threads, and multiple MUSA devices per thread. The number of process is managed by MPI and is therefore not passed to the tests as argument. The total number of ranks (=MUSA devices) will be equal to (number of processes)\*(number of threads)\*(number of GPUs per thread).

### Quick examples

Run on 8 GPUs (`-g 8`), scanning from 8 Bytes to 128MBytes :
```shell
$ ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

Run with MPI on 10 processes (potentially on multiple nodes) with 4 GPUs each, for a total of 40 GPUs:
```shell
$ mpirun -np 10 ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 4
```

### Performance

See the [Performance](doc/PERFORMANCE.md) page for explanation about numbers, and in particular the "busbw" column.

### Arguments

All tests support the same set of arguments :

* Number of GPUs
  * `-t,--nthreads <num threads>` number of threads per process. Default : 1.
  * `-g,--ngpus <GPUs per thread>` number of gpus per thread. Default : 1.
* Sizes to scan
  * `-b,--minbytes <min size in bytes>` minimum size to start with. Default : 32M.
  * `-e,--maxbytes <max size in bytes>` maximum size to end at. Default : 32M.
  * Increments can be either fixed or a multiplication factor. Only one of those should be used
    * `-i,--stepbytes <increment size>` fixed increment between sizes. Default : (max-min)/10.
    * `-f,--stepfactor <increment factor>` multiplication factor between sizes. Default : disabled.
* MCCL operations arguments
  * `-o,--op <sum/prod/min/max/avg/all>` Specify which reduction operation to perform. Only relevant for reduction operations like Allreduce, Reduce or ReduceScatter. Default : Sum.
  * `-d,--datatype <mccltype/all>` Specify which datatype to use. Default : Float.
  * `-r,--root <root/all>` Specify which root to use. Only for operations with a root like broadcast or reduce. Default : 0.
* Performance
  * `-n,--iters <iteration count>` number of iterations. Default : 20.
  * `-w,--warmup_iters <warmup iteration count>` number of warmup iterations (not timed). Default : 5.
  * `-m,--agg_iters <aggregation count>` number of operations to aggregate together in each iteration. Default : 1.
  * `-a,--average <0/1/2/3>` Report performance as an average across all ranks (MPI=1 only). <0=Rank0,1=Avg,2=Min,3=Max>. Default : 1.
* Test operation
  * `-p,--parallel_init <0/1>` use threads to initialize MCCL in parallel. Default : 0.
  * `-c,--check <0/1>` check correctness of results. This can be quite slow on large numbers of GPUs. Default : 1.
  * `-z,--blocking <0/1/2/3>` Blocking mode: `1` waits and barriers after each inner (`-m`) iteration, `2` waits without a barrier after each inner iteration, and `3` waits and barriers after each outer (`-n`) iteration while excluding barrier time. Default: `0`.
  * `-I,--per_iter_timing <0/1>` Collect per-iteration MUSA event timing and report `i_min`, `i_max`, `i_p99`, and `i_cv%`; JSON also contains complete statistics, global times, and MPI process rows. `i_p99` uses nearest-rank percentile and may equal `i_max` with fewer than 100 summary samples. Incompatible with MUSA graph capture. Default: `0`.
  * `-K,--per_iter_skip <count>` Exclude leading samples from `-I` summary statistics. The complete raw `times_us` and `per_process_max_times_us` arrays remain unchanged in JSON v3; `skipped_iterations` records the summary offset. Valid range is `0` through `-n - 1`, and nonzero values require `-I 1`. Default: `0`.
  * `-G,--musagraph <num graph launches>` Capture iterations as a MUSA graph and then replay specified number of times. `-I 1` and `-z 3` are disabled with an explicit warning when graph capture is enabled. Default: 0.

Per-iteration timing uses MUSA device events. Each process first takes the maximum across its local threads/GPUs, and MPI output then takes the maximum process row for each iteration. `-z 1` includes its inner-iteration barrier behavior, `-z 2` waits without that barrier, and `-z 3` reports outer-iteration completion time with the barrier excluded. These modes intentionally use different synchronization/timing semantics and should not be compared as identical end-to-end wall-time measurements.

## Copyright

MCCL tests are provided under the BSD license. All source code and accompanying documentation is copyright (c) 2016-2021, MTHREADS CORPORATION. All rights reserved.


## Build and Run Script
```shell
python test.py -h
# build
python test.py -b -c [mccl_path] --enable_mpi -m [mpi_path] -a [arch_num]
# run 
python test.py -r -c [mccl_path] --enable_mpi -m [mpi_path] -a [arch_num] -g [ngpus] -p [protos]
```