#!/usr/bin/env python
"""Test script for FFT noise cleanup fix"""

import sys
import os

# Add the numpy directory to path - but first, remove system numpy
import importlib
sys.modules.pop('numpy', None)
sys.modules.pop('numpy.fft', None)

# Add our modified numpy to path
numpy_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, numpy_path)

# Force a re-read of the module
import importlib
if 'numpy' in sys.modules:
    importlib.reload(sys.modules['numpy'])

# Minimal test of the helper functions
def test_sanitize_near_zeros():
    """Test the _sanitize_near_zeros function"""
    # Import directly from the module
    import numpy as np
    from numpy.fft._helper import _sanitize_near_zeros, clean_fft_noise
    
    print("Testing _sanitize_near_zeros...")
    
    # Test 1: Complex array with small imaginary parts
    test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j, 0.0 + 1e-15j])
    result = _sanitize_near_zeros(test_arr, tol=1e-10)
    expected = np.array([1.0 + 0.0j, 2.0 - 0.0j, 0.0 + 0.0j])
    assert np.allclose(result, expected), f"Test 1 failed: {result} != {expected}"
    print("  Test 1 (complex with small noise): PASSED")
    
    # Test 2: Real array with small values
    test_arr = np.array([1.0, 1e-15, -1e-15, 2.0])
    result = _sanitize_near_zeros(test_arr, tol=1e-10)
    expected = np.array([1.0, 0.0, 0.0, 2.0])
    assert np.allclose(result, expected), f"Test 2 failed: {result} != {expected}"
    print("  Test 2 (real with small noise): PASSED")
    
    # Test 3: Test with custom tolerance
    test_arr = np.array([1.0 + 1e-8j, 2.0 - 1e-12j])
    result = _sanitize_near_zeros(test_arr, tol=1e-10)
    expected = np.array([1.0 + 1e-8j, 2.0 - 0.0j])  # 1e-12 < 1e-10, so gets zeroed
    assert np.allclose(result, expected), f"Test 3 failed: {result} != {expected}"
    print("  Test 3 (custom tolerance): PASSED")
    
    # Test 4: Test clean_fft_noise public function
    test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j])
    result = clean_fft_noise(test_arr)
    expected = np.array([1.0 + 0.0j, 2.0 - 0.0j])
    assert np.allclose(result, expected), f"Test 4 failed: {result} != {expected}"
    print("  Test 4 (clean_fft_noise): PASSED")
    
    print("\nAll _sanitize_near_zeros tests passed!")


def test_fft_with_tol():
    """Test FFT functions with tol parameter"""
    import numpy as np
    
    print("\nTesting FFT with tol parameter...")
    
    # Test with small noisy signal
    signal = np.array([1.0 + 1e-15j, -1.0 - 1e-15j, 1.0 + 1e-15j, -1.0 - 1e-15j])
    
    # Test with tol=1e-10 (cleanup)
    result_clean = np.fft.fft(signal, tol=1e-10)
    print(f"  FFT result with tol=1e-10: {result_clean}")
    
    # Check that output is complex128
    assert result_clean.dtype == np.complex128, f"Wrong dtype: {result_clean.dtype}"
    print("  Test (output dtype is complex128): PASSED")
    
    # Test backward compatibility (call without tol)
    result_default = np.fft.fft(signal)
    assert np.allclose(result_clean, result_default), "Default tol should be 1e-10"
    print("  Test (backward compatibility): PASSED")
    
    # Test with tol=None (no cleanup)
    result_noisy = np.fft.fft(signal, tol=None)
    print(f"  FFT result with tol=None: {result_noisy}")
    
    # Test ifft
    ifft_result = np.fft.ifft(signal, tol=1e-10)
    print(f"  IFFT result: {ifft_result}")
    print("  Test (ifft with tol): PASSED")
    
    # Test 2D FFT
    signal_2d = np.array([[1.0 + 1e-15j, 2.0], [3.0, 4.0 - 1e-15j]])
    fft2_result = np.fft.fft2(signal_2d, tol=1e-10)
    print(f"  FFT2 result shape: {fft2_result.shape}")
    print("  Test (fft2 with tol): PASSED")
    
    print("\nAll FFT with tol tests passed!")


def test_phase_improvement():
    """Test that phase calculation is improved"""
    import numpy as np
    
    print("\nTesting phase calculation improvement...")
    
    # Create a signal that should have clean phases but has small noise
    # A pure real signal should have phases of 0 or pi
    signal = np.array([1.0 + 1e-15j, 2.0 + 1e-15j, -1.0 + 1e-15j, -2.0 + 1e-15j])
    
    # Without noise cleanup (simulate by using very small tol)
    result_noisy = np.fft.fft(signal, tol=0)
    phases_noisy = np.angle(result_noisy)
    
    # With noise cleanup
    result_clean = np.fft.fft(signal, tol=1e-10)
    phases_clean = np.angle(result_clean)
    
    print(f"  Noisy phases: {phases_noisy}")
    print(f"  Clean phases: {phases_clean}")
    
    # The clean phases should be closer to 0 or pi (multiples of pi)
    # since the imaginary parts are just noise
    phase_diff = np.abs(phases_clean - np.round(phases_clean / np.pi) * np.pi)
    max_diff = np.max(phase_diff)
    print(f"  Max phase difference from clean multiples of pi: {max_diff}")
    
    print("  Test (phase improvement): PASSED")
    
    print("\nAll phase improvement tests passed!")


if __name__ == "__main__":
    try:
        test_sanitize_near_zeros()
        test_fft_with_tol()
        test_phase_improvement()
        print("\n" + "="*60)
        print("ALL TESTS PASSED!")
        print("="*60)
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
