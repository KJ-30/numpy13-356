"""
FFT Helper Functions

This module provides helper functions for FFT operations, including
tools for cleaning numerical noise in FFT results.
"""
from numpy._core import asarray, where, abs as np_abs

__all__ = ['clean_fft_noise']


def _sanitize_near_zeros(a, tol=1e-10):
    """
    Sanitize near-zero values in complex array to reduce numerical noise.

    This function sets the real and imaginary parts of complex numbers to zero
    when their absolute values are below the specified tolerance. This helps
    prevent numerical noise from affecting phase calculations (e.g., via np.arctan2).

    Parameters
    ----------
    a : array_like
        Input array, typically the output of an FFT operation.
    tol : float, optional
        Tolerance threshold for considering a value as "near-zero".
        Values with absolute value less than or equal to tol are set to zero.
        Default is 1e-10.

    Returns
    -------
    out : ndarray
        Array with near-zero values sanitized.

    Notes
    -----
    This function preserves the dtype of the input array and operates
    separately on real and imaginary parts for complex inputs.

    Examples
    --------
    >>> import numpy as np
    >>> from numpy.fft.helper import _sanitize_near_zeros
    >>> arr = np.array([1e-11+1e-9j, 1.0+2.0j, -1e-12-1e-11j])
    >>> _sanitize_near_zeros(arr, tol=1e-10)
    array([0.+0.j, 1.+2.j, 0.+0.j])

    """
    a = asarray(a)

    # If tol is None or not positive, return array unchanged
    if tol is None or tol <= 0:
        return a

    if a.dtype.kind == 'c':
        # For complex arrays, sanitize real and imaginary parts separately
        real_part = a.real
        imag_part = a.imag

        # Use where to set near-zero values to 0
        sanitized_real = where(np_abs(real_part) <= tol, 0.0, real_part)
        sanitized_imag = where(np_abs(imag_part) <= tol, 0.0, imag_part)

        return sanitized_real + 1j * sanitized_imag
    else:
        # For real arrays, just sanitize the values directly
        return where(np_abs(a) <= tol, 0.0, a)


def clean_fft_noise(a, tol=1e-10):
    """
    Clean numerical noise from FFT results.

    This is a public wrapper around _sanitize_near_zeros for users who
    want to clean FFT output manually.

    Parameters
    ----------
    a : array_like
        Input array, typically the output of an FFT operation.
    tol : float, optional
        Tolerance threshold for considering a value as "near-zero".
        Default is 1e-10.

    Returns
    -------
    out : ndarray
        Array with near-zero values sanitized.

    See Also
    --------
    _sanitize_near_zeros : Internal implementation of the sanitization logic.

    """
    return _sanitize_near_zeros(a, tol=tol)
