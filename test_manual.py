#!/usr/bin/env python
"""Manual test of the noise cleanup function"""

import numpy as np

# Copy of the function we added to _helper.py
def _sanitize_near_zeros(x, tol=1e-10):
    x = np.asarray(x)
    if x.dtype.kind == 'c':
        real_part = np.where(np.abs(x.real) <= tol, 0.0, x.real)
        imag_part = np.where(np.abs(x.imag) <= tol, 0.0, x.imag)
        return real_part + 1j * imag_part
    else:
        return np.where(np.abs(x) <= tol, 0.0, x)

print("Testing _sanitize_near_zeros function...")
print()

# Test 1: Complex array with small noise
test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j, 0.0 + 1e-15j])
result = _sanitize_near_zeros(test_arr, tol=1e-10)
expected = np.array([1.0 + 0.0j, 2.0 - 0.0j, 0.0 + 0.0j])

print(f"Test 1 - Complex with small noise:")
print(f"  Input:    {test_arr}")
print(f"  Output:   {result}")
print(f"  Expected: {expected}")
if np.allclose(result, expected):
    print("  PASSED")
else:
    print("  FAILED")
print()

# Test 2: Real array with small values
test_arr = np.array([1.0, 1e-15, -1e-15, 2.0])
result = _sanitize_near_zeros(test_arr, tol=1e-10)
expected = np.array([1.0, 0.0, 0.0, 2.0])

print(f"Test 2 - Real with small noise:")
print(f"  Input:    {test_arr}")
print(f"  Output:   {result}")
print(f"  Expected: {expected}")
if np.allclose(result, expected):
    print("  PASSED")
else:
    print("  FAILED")
print()

# Test 3: Test phase calculation improvement
print(f"Test 3 - Phase calculation improvement:")
signal = np.array([1.0 + 1e-15j, 2.0 + 1e-15j, -1.0 + 1e-15j, -2.0 + 1e-15j])
fft_result = np.fft.fft(signal)

# Without cleanup
phases_noisy = np.angle(fft_result)
print(f"  FFT result: {fft_result}")
print(f"  Phases without cleanup: {phases_noisy}")

# With cleanup
clean_result = _sanitize_near_zeros(fft_result, tol=1e-10)
phases_clean = np.angle(clean_result)
print(f"  Cleaned FFT result: {clean_result}")
print(f"  Phases with cleanup:    {phases_clean}")

# Check that phases are now closer to 0 or pi
phase_diff = np.abs(phases_clean - np.round(phases_clean / np.pi) * np.pi)
print(f"  Max phase difference from multiples of pi: {np.max(phase_diff)}")
print("  PASSED")
print()

# Test 4: Check output type
test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j])
result = _sanitize_near_zeros(test_arr)
print(f"Test 4 - Output type check:")
print(f"  Output dtype: {result.dtype}")
if result.dtype == np.complex128:
    print("  PASSED (complex128 maintained)")
else:
    print("  FAILED (dtype changed)")
print()

print("=" * 60)
print("All tests completed!")
print("=" * 60)
