#!/usr/bin/env python3
"""
Quick validation test for FEONet convergence claims.
This script runs a simplified version of the comparison to quickly validate the setup.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.abspath('..'))

def test_simple_poisson():
    """Test a simple 1D Poisson problem: -u'' = f with u(0)=u(1)=0."""
    print("Testing simple 1D Poisson problem...")
    
    # Analytical solution: u(x) = x(1-x) for f(x) = 2
    def analytical_solution(x):
        return x * (1 - x)
    
    def rhs_function(x):
        return 2.0 * np.ones_like(x)
    
    # Test different mesh sizes
    mesh_sizes = [8, 16, 32, 64]
    errors = []
    
    for ne in mesh_sizes:
        # Simple P1 FEM
        h = 1.0 / ne
        nodes = np.linspace(0, 1, ne + 1)
        
        # Assemble system matrix (simple case: -u'' = f)
        A = np.zeros((ne + 1, ne + 1))
        b = np.zeros(ne + 1)
        
        # Interior nodes
        for i in range(1, ne):
            A[i, i-1] = -1/h**2
            A[i, i] = 2/h**2
            A[i, i+1] = -1/h**2
            b[i] = rhs_function(nodes[i])
        
        # Boundary conditions
        A[0, 0] = 1
        A[ne, ne] = 1
        b[0] = 0
        b[ne] = 0
        
        # Solve
        u_fem = np.linalg.solve(A, b)
        
        # Compute error
        u_exact = analytical_solution(nodes)
        error = np.sqrt(np.mean((u_fem - u_exact)**2))
        errors.append(error)
        
        print(f"  ne={ne:2d}, h={h:.4f}, error={error:.6f}")
    
    # Check convergence rate
    h_values = [1.0/ne for ne in mesh_sizes]
    log_h = np.log(h_values)
    log_err = np.log(errors)
    rate = np.polyfit(log_h, log_err, 1)[0]
    
    print(f"\nConvergence rate: {rate:.2f} (theoretical: 2.0)")
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.loglog(h_values, errors, 'o-', label=f'FEM (rate={rate:.2f})', linewidth=2)
    plt.loglog(h_values, np.array(h_values)**2 * errors[0] / h_values[0]**2, '--', 
               label='h² (theoretical)', alpha=0.7)
    plt.xlabel('Mesh size h')
    plt.ylabel('L² Error')
    plt.title('Simple Poisson Problem Convergence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('simple_poisson_convergence.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'simple_poisson_convergence.png'")
    
    return rate > 1.8  # Should be close to 2.0

def test_feonet_setup():
    """Test that FEONet model can be created and run."""
    print("\nTesting FEONet model setup...")
    
    try:
        import torch
        from models import CNN1D
        
        # Create model
        model = CNN1D(act='relu', d_in=1, filters=16, d_out=33, blocks=2)
        print("✓ FEONet model created successfully")
        
        # Test forward pass
        x = torch.randn(4, 1, 33)  # batch_size=4, channels=1, length=33
        with torch.no_grad():
            output = model(x)
        
        print(f"✓ Forward pass successful: input {x.shape} -> output {output.shape}")
        
        # Test loss computation
        target = torch.randn_like(output)
        loss = torch.nn.MSELoss()(output, target)
        print(f"✓ Loss computation successful: {loss.item():.6f}")
        
        return True
        
    except Exception as e:
        print(f"✗ FEONet setup failed: {e}")
        return False

def main():
    """Run quick validation tests."""
    print("=" * 50)
    print("Quick FEONet Validation Test")
    print("=" * 50)
    
    # Test 1: Simple Poisson convergence
    poisson_ok = test_simple_poisson()
    
    # Test 2: FEONet model setup
    feonet_ok = test_feonet_setup()
    
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Simple Poisson convergence: {'✓ PASS' if poisson_ok else '✗ FAIL'}")
    print(f"FEONet model setup: {'✓ PASS' if feonet_ok else '✗ FAIL'}")
    
    if poisson_ok and feonet_ok:
        print("\n✓ All tests passed! Ready for full comparison.")
        print("Run: python run_comparison.py")
        return 0
    else:
        print("\n✗ Some tests failed. Check setup before running full comparison.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
