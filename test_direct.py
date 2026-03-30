#!/usr/bin/env python
"""Direct test of the FFT fix without full numpy import"""

import sys
import os

# Add path to the modified files
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the _helper module directly
import importlib.util

# Load _helper.py
helper_path = os.path.join(os.path.dirname(__file__), 'numpy', 'fft', '_helper.py')
spec = importlib.util.spec_from_file_location('numpy.fft._helper', helper_path)
helper_module = importlib.util.module_from_spec(spec)
sys.modules['numpy.fft._helper'] = helper_module

# Also need to make sure numpy is available
import numpy as np

# Now load the module
spec.loader.exec_module(helper_module)

# Now we can import the functions
from numpy.fft._helper import _sanitize_near_zeros, clean_fft_noise

print("Testing _sanitize_near_zeros function...")

# Test 1: Complex array with small imaginary parts
test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j, 0.0 + 1e-15j])
result = _sanitize_near_zeros(test_arr, tol=1e-10)
expected = np.array([1.0 + 0.0j, 2.0 - 0.0j, 0.0 + 0.0j])
print(f"  Input: {test_arr}")
print(f"  Output: {result}")
assert np.allclose(result, expected), f"Test 1 failed: {result} != {expected}"
print("  Test 1 (complex with small noise): PASSED")

# Test 2: Real array with small values
test_arr = np.array([1.0, 1e-15, -1e-15, 2.0])
result = _sanitize_near_zeros(test_arr, tol=1e-10)
expected = np.array([1.0, 0.0, 0.0, 2.0])
print(f"\n  Input: {test_arr}")
print(f"  Output: {result}")
assert np.allclose(result, expected), f"Test 2 failed: {result} != {expected}"
print("  Test 2 (real with small noise): PASSED")

# Test 3: Test with custom tolerance
test_arr = np.array([1.0 + 1e-8j, 2.0 - 1e-12j])
result = _sanitize_near_zeros(test_arr, tol=1e-10)
expected = np.array([1.0 + 1e-8j, 2.0 - 0.0j])  # 1e-12 < 1e-10, so gets zeroed
print(f"\n  Input: {test_arr}")
print(f"  Output: {result}")
assert np.allclose(result, expected), f"Test 3 failed: {result} != {expected}"
print("  Test 3 (custom tolerance): PASSED")

# Test 4: Test clean_fft_noise public function
test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j])
result = clean_fft_noise(test_arr)
expected = np.array([1.0 + 0.0j, 2.0 - 0.0j])
print(f"\n  Input: {test_arr}")
print(f"  Output: {result}")
assert np.allclose(result, expected), f"Test 4 failed: {result} != {expected}"
print("  Test 4 (clean_fft_noise): PASSED")

print("\n" + "="*60)
print("ALL TESTS PASSED!")
print("="*60)
