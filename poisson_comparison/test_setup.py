#!/usr/bin/env python3
"""
Test setup script for FEONet vs FEM comparison.
This script verifies that all dependencies are available and working.
"""

import sys
import os
import traceback

def test_imports():
    """Test that all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name()}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import scipy
        print(f"✓ SciPy {scipy.__version__}")
    except ImportError as e:
        print(f"✗ SciPy import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ Matplotlib")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print(f"✓ Pandas {pd.__version__}")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    # Test FEONet models import
    try:
        sys.path.append(os.path.abspath('..'))
        from models import CNN1D, CNN2D
        print("✓ FEONet models")
    except ImportError as e:
        print(f"✗ FEONet models import failed: {e}")
        return False
    
    return True

def test_data_availability():
    """Check if required data files exist."""
    print("\nTesting data availability...")
    
    # Check 1D variable coefficient data
    data_dir = "../1D_variable_coefficient"
    mesh_dir = os.path.join(data_dir, "mesh")
    
    if not os.path.exists(data_dir):
        print(f"✗ 1D variable coefficient directory not found: {data_dir}")
        return False
    
    if not os.path.exists(mesh_dir):
        print(f"✗ Mesh directory not found: {mesh_dir}")
        return False
    
    print("✓ 1D variable coefficient directory exists")
    
    # List available mesh files
    if os.path.exists(mesh_dir):
        mesh_files = [f for f in os.listdir(mesh_dir) if f.endswith('.npz')]
        if mesh_files:
            print(f"✓ Found {len(mesh_files)} mesh files")
            for f in mesh_files[:3]:  # Show first 3
                print(f"  - {f}")
            if len(mesh_files) > 3:
                print(f"  ... and {len(mesh_files) - 3} more")
        else:
            print("⚠ No mesh files found - may need to run FeniCS_assemble.ipynb first")
    
    return True

def test_basic_functionality():
    """Test basic PyTorch functionality."""
    print("\nTesting basic functionality...")
    
    try:
        import torch
        import torch.nn as nn
        
        # Test tensor operations
        x = torch.randn(10, 1, 32)
        print(f"✓ Created test tensor: {x.shape}")
        
        # Test CNN1D model creation
        sys.path.append(os.path.abspath('..'))
        from models import CNN1D
        
        model = CNN1D(act='relu', d_in=1, filters=16, d_out=32, blocks=2)
        print("✓ Created CNN1D model")
        
        # Test forward pass
        with torch.no_grad():
            output = model(x)
        print(f"✓ Forward pass successful: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("FEONet Setup Test")
    print("=" * 50)
    
    all_passed = True
    
    # Run tests
    all_passed &= test_imports()
    all_passed &= test_data_availability()
    all_passed &= test_basic_functionality()
    
    print("\n" + "=" * 50)
    if all_passed:
        print("✓ All tests passed! Ready to run comparison.")
        return 0
    else:
        print("✗ Some tests failed. Check dependencies and data.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
