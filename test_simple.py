#!/usr/bin/env python
"""Simple test of FFT noise cleanup"""

import sys
sys.path.insert(0, 'F:\\trae13\\numpy_seed')

# First, test the helper function directly
def test_helper_function():
    import numpy as np
    
    # Read and execute the helper module directly
    import os
    helper_path = os.path.join('F:\\trae13\\numpy_seed\\numpy\\fft\\_helper.py')
    
    # Create a namespace for execution
    namespace = {
        'np': np,
        'arange': np.arange,
        'asarray': np.asarray,
        'empty': np.empty,
        'integer': np.integer,
        'isnan': np.isnan,
        'roll': np.roll,
        'where': np.where,
        'array_function_dispatch': np.lib.function_base.array_function_dispatch,
        'set_module': lambda mod: lambda func: func
    }
    
    # Execute the helper file
    with open(helper_path, 'r', encoding='utf-8') as f:
        code = compile(f.read(), helper_path, 'exec')
        exec(code, namespace)
    
    # Get our functions
    _sanitize_near_zeros = namespace['_sanitize_near_zeros']
    clean_fft_noise = namespace['clean_fft_noise']
    
    print("Testing _sanitize_near_zeros function...")
    
    # Test 1: Complex array with small noise
    test_arr = np.array([1.0 + 1e-15j, 2.0 - 1e-15j, 0.0 + 1e-15j])
    result = _sanitize_near_zeros(test_arr, tol=1e-10)
    expected = np.array([1.0 + 0.0j, 2.0 - 0.0j, 0.0 + 0.0j])
    
    print(f"  Input: {test_arr}")
    print(f"  Output: {result}")
    print(f"  Expected: {expected}")
    
    if np.allclose(result, expected):
        print("  Test 1: PASSED")
    else:
        print("  Test 1: FAILED")
        return False
    
    # Test 2: Public function
    result2 = clean_fft_noise(test_arr)
    print(f"\n  clean_fft_noise output: {result2}")
    if np.allclose(result2, expected):
        print("  Test 2: PASSED")
    else:
        print("  Test 2: FAILED")
        return False
    
    print("\nAll tests PASSED!")
    return True


if __name__ == "__main__":
    test_helper_function()
