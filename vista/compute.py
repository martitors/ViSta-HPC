"""
vista.compute -- the calls to the compiled kernel
=================================================

The kernel ``ms_ops`` (C++/OpenMP, src/ms_ops.cpp) does the three steps of
the stacking on a chunk of rows: rest-framing, re-centring and rebinning.  It
releases the Python GIL, so the readers and the writers keep working while it
runs.

    run_cpu        one chunk
    kernel_inputs  redshift and frequencies for the kernel, with or without
                   the frame correction (vista.frames)
    set_threads, cpu_threads
                   the OpenMP threads

This is the only module that imports ``ms_ops``.

Internal module of :mod:`vista.pipeline`.
"""

import numpy as np

try:
    from . import ms_ops            # installed into vista/ by pip or cmake --install
except ImportError:                 # or found on PYTHONPATH
    import ms_ops


# =============================================================================
# Settings and checks
# =============================================================================

def set_threads(n):
    """Use *n* OpenMP threads in the CPU kernel."""
    ms_ops.omp_set_threads(int(n))


def cpu_threads():
    """OpenMP threads the CPU kernel uses."""
    return ms_ops.omp_max_threads()


# =============================================================================
# The kernel
# =============================================================================

def kernel_inputs(job, info, k=None):
    """Redshift, input frequencies and widths passed to the kernel.

    Without a frame correction: z and the rest-frame input channels.  With a
    Doppler factor k: the redshift (1+z)*k - 1 and the channels times k.  For
    the kernel this is a source at a slightly different redshift, which is
    exactly what the frame correction is: the phase shift keeps using the
    observed frequency (the factors cancel), the UVW and the rebinning are
    those of the chosen frame.
    """
    if k is None:
        return job.z, info.freq, info.width
    return (1.0 + job.z) * k - 1.0, info.freq * k, info.width * k


def run_cpu(vis, flag, uvw, job, info, segments=None):
    """Rest-frame, re-centre and rebin one chunk.

    Parameters
    ----------
    vis, flag : ndarray
        Visibilities and flags of the chunk, shape (rows, channels, corr).
    uvw : ndarray
        UVW of the rows [m].
    job : EntryJob
        The entry (redshift, phase centre, output channels).
    info : EntryInfo
        What the reader found (source position, input channels).
    segments : list of (int, int, float) or None
        With a frame correction, the runs of rows with the same Doppler
        factor (see vista.frames.row_segments); None: one call for the whole
        chunk.  The rows with the same k go in one kernel call: one run in
        an MS in time order, several when the rows are not in time order
        (e.g. sorted by baseline), which are then gathered.

    Returns
    -------
    (ndarray, ndarray, ndarray)
        Visibilities and flags on the output channels, and the rest-frame
        UVW, rotated to the source.
    """
    ra0, dec0 = job.meta.phase_dir

    def kernel(v, f, u, k):
        z, freq, width = kernel_inputs(job, info, k)
        return ms_ops.full_pipeline(v, f, u, z, freq, ra0, dec0, info.ra1, info.dec1,
                                    job.freq_new, width_old_rf=width)

    if segments is None:
        return kernel(vis, flag, uvw, None)
    if len(segments) == 1:
        return kernel(vis, flag, uvw, segments[0][2])
    runs_of = {}                                # k -> its runs of rows
    for a, b, k in segments:
        runs_of.setdefault(k, []).append((a, b))
    out = None
    for k, runs in runs_of.items():
        if len(runs) == 1:
            rows = slice(*runs[0])
            part = kernel(vis[rows], flag[rows], uvw[rows], k)
        else:
            rows = np.concatenate([np.arange(a, b) for a, b in runs])
            part = kernel(vis[rows], flag[rows], uvw[rows], k)
        if out is None:
            n = vis.shape[0]
            out = tuple(np.empty((n,) + p.shape[1:], p.dtype) for p in part)
        for o, p in zip(out, part):
            o[rows] = p
    return out
