# Performance

**In one sentence.** The stacking is limited by reading the inputs and
writing the stack, not by the computing: measure in the same run (one
pass) and keep the Zarr store, and the run is as short as it gets.

## The defaults are the fast path

On one node of Leonardo (CINECA), 32 cores, input and output on Lustre, 50
simulated ALMA datasets of 1000 channels, the whole run (stack, continuum
subtraction, measurement) takes:

| How it is run | Zarr (default) | `output_format="ms"` |
|---|---|---|
| one pass: `v.stack(...)`, `v.extract(...)`, `v.run()` | 28.8 s | 38.7 s |
| step by step: stack, then subtract, then measure | 46.5 s | 63.8 s |

With `extract()` called before `run()`, the continuum is subtracted and the
stack compressed into its statistics while it is written, so the stack is
never read back. Run step by step, every step reads the whole stack again.

The Zarr store is written by several writers at once and compressed, and
the empty part of the grid takes almost no space. A Measurement Set has a
single writer, which sets the pace. Use `output_format="ms"` (or a name
ending in `.ms`) only when the stack goes straight to a CASA tool, or
convert the store afterwards with `export_ms`. The two formats hold the
same numbers.

## Readers, writers, threads

The readers, the writers and the kernel threads share the cores the
process may use (its CPU affinity, a SLURM allocation, a container quota):
readers and writers about a quarter each (at most 8), the kernel the rest;
on two cores one of each. The defaults are good; change them only if the
times of every stage (`verbose="debug"`) show the readers or the writers waiting. More
workers than cores only make them compete.

On a cluster, write the stack on the fastest disk available
(`scratch_dir=`, a local disk): it is moved to `output_name` at the end.

## The kernel

The kernel takes about one second of the runs above: the time goes into
reading the inputs and writing the stack. More kernel threads do not
shorten a run that is waiting for the disks; more writers (Zarr) or a
faster disk do.
