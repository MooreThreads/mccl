# MCCL Inspector Plugin

The MCCL Inspector is a plugin for the Moore Threads Collective Communications Library (MCCL) that provides detailed, per-communicator, per-collective performance and metadata logging. It is designed to help users analyze and debug MCCL collective operations by generating structured JSON output for each operation.

## Related Documentation

- **[Performance Exporter](exporter/example/README.md)** - Tool for analyzing and visualizing MCCL performance data from inspector logs

## Folder Location

The Inspector plugin source is located in:

```
ext-profiler/inspector/
```

## Building the Inspector Plugin

To build the Inspector plugin, run:

```bash
make
```

The build system will automatically detect MUSA and MCCL installations from your environment. If you need to specify custom paths, you can set `MUSA_HOME` and `MCCL_HOME` environment variables or pass them as make arguments.

### Build Options

The Makefile supports several build options:

- **DEBUG=1**: Enable debug build with additional debugging information
- **ASAN=1**: Enable Address Sanitizer for memory error detection
- **UBSAN=1**: Enable Undefined Behavior Sanitizer

Example debug build:
```bash
make DEBUG=1
```

### Build Output

The build process creates:
- `libmccl-profiler-inspector.so`: The main inspector plugin library
- `version.cc`: Auto-generated version information from git

## Using MCCL Inspector

### Key Differences from Normal MCCL Usage

The main difference between running MCCL with the Inspector plugin versus running MCCL normally is the addition of environment variables that enable detailed performance logging:

**Normal MCCL Run:**
```bash
# Standard MCCL execution
./your_mccl_application
```

**MCCL Inspector Run:**
```bash
# MCCL Inspector enabled execution
export MCCL_PROFILER_PLUGIN=/path/to/mccl/ext-profiler/inspector/libmccl-profiler-inspector.so
export MCCL_INSPECTOR_ENABLE=1
export MCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
./your_mccl_application
```

### Required Environment Variables

- `MCCL_PROFILER_PLUGIN=/path/to/mccl/ext-profiler/inspector/libmccl-profiler-inspector.so`
  Loads the Inspector plugin into MCCL.
- `MCCL_INSPECTOR_ENABLE=1`
  Enables the Inspector plugin.
- `MCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=<interval>`
  Sets the interval (in microseconds) for the internal dump thread to write output. Example: `500`.
- `MCCL_INSPECTOR_DUMP_DIR=<output_dir>` (optional)
  Sets the output directory for logs. If not set, defaults to `mccl-inspector-unknown-jobid` or `mccl-inspector-<slurm_job_id>` if running under SLURM.
- `MCCL_INSPECTOR_DUMP_VERBOSE=<0|1>` (optional)
  Enables verbose output including event trace information. Set to `1` to enable, `0` to disable (default).

### Example Usage

**Single Node:**
```bash
export MCCL_PROFILER_PLUGIN=/path/to/mccl/ext-profiler/inspector/libmccl-profiler-inspector.so
export MCCL_INSPECTOR_ENABLE=1
export MCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
./build/test/perf/all_reduce_perf -b 8 -e 16G -f 2 -g 8
```

**Multi-Node (SLURM):**
```bash
# Add these environment variables to your SLURM script
export MCCL_PROFILER_PLUGIN=/path/to/mccl/ext-profiler/inspector/libmccl-profiler-inspector.so
export MCCL_INSPECTOR_ENABLE=1
export MCCL_INSPECTOR_DUMP_THREAD_INTERVAL_MICROSECONDS=500
export MCCL_INSPECTOR_DUMP_DIR=/path/to/logs/${SLURM_JOB_ID}/

# Then run your normal MCCL application
srun your_mccl_application
```

## Output Example

Each output file contains JSON objects with the following structure:

```json
{
  "header": {
    "id": "0x7f8c496ae9f661",
    "rank": 2,
    "n_ranks": 8,
    "nnodes": 1
  },
  "metadata": {
    "inspector_output_format_version": "v4.0",
    "git_rev": "",
    "rec_mechanism": "profiler_plugin",
    "dump_timestamp_us": 1748030377748202,
    "hostname": "example-hostname",
    "pid": 1639453
  },
  "coll_perf": {
    "coll": "AllReduce",
    "coll_sn": 1407,
    "coll_msg_size_bytes": 17179869184,
    "coll_exec_time_us": 61974,
    "coll_algobw_gbs": 277.210914,
    "coll_busbw_gbs": 485.119099
  }
}
```

## Output Example Verbose

To enable verbose output with event trace information, set the `MCCL_INSPECTOR_DUMP_VERBOSE=1` environment variable:

```bash
export MCCL_INSPECTOR_DUMP_VERBOSE=1
```

This will include additional event trace information in the JSON output, showing the sequence of callbacks and timestamps for each individual event.

```json
{
  "header": {
    "id": "0xe62dedaa97644a",
    "rank": 4,
    "n_ranks": 8,
    "nnodes": 1
  },
  "metadata": {
    "inspector_output_format_version": "v4.0",
    "git_rev": "9019a1912-dirty",
    "rec_mechanism": "mccl_profiler_interface",
    "dump_timestamp_us": 1752867229276385,
    "hostname": "example-hostname",
    "pid": 438776
  },
  "coll_perf": {
    "coll": "ReduceScatter",
    "coll_sn": 1231,
    "coll_msg_size_bytes": 2147483648,
    "coll_exec_time_us": 41057,
    "coll_timing_source": "kernel_gpu",
    "coll_algobw_gbs": 418.439467,
    "coll_busbw_gbs": 366.134533,
    "event_trace_sn": {
      "coll_start_sn": 1,
      "coll_stop_sn": 2,
      "kernel_events": [
        {
          "channel_id": 0,
          "kernel_start_sn": 3,
          "kernel_stop_sn": 48,
          "kernel_record_sn": 47
        }
      ]
    },
    "event_trace_ts": {
      "coll_start_ts": 1752867229235059,
      "coll_stop_ts": 1752867229235064,
      "kernel_events": [
        {
          "channel_id": 0,
          "kernel_start_ts": 1752867229235181,
          "kernel_stop_ts": 1752867229275811,
          "kernel_record_ts": 1752867229275811
        }
      ]
    }
  }
}
```

Multiple such JSON objects are written, one per collective operation per communicator.

## Output Directory

- By default, output files are written to:
  - `mccl-inspector-unknown-jobid` (if no SLURM job ID is present)
  - `mccl-inspector-<slurm_job_id>` (if running under SLURM)
- You can override this with the `MCCL_INSPECTOR_DUMP_DIR` environment variable.

## Additional Notes

- The plugin is compatible with standard MCCL workflows and can be used in both single-node and multi-node (SLURM) environments.
- For more details, see the source code and comments in `ext-profiler/inspector/`.

