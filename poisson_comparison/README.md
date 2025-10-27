# FEONet vs Traditional FEM Comparison

This directory contains scripts to validate the convergence claims made by the FEONet authors.

## Overview

The FEONet paper claims that their Finite Element Operator Network:
1. Converges to the finite element solution with theoretical guarantees
2. Achieves better convergence rates than traditional methods
3. Provides faster inference for multiple parameter queries
4. Shows convergence rates of ~2 for P1 basis functions in 1D problems

## Test Strategy

We validate these claims by:
1. Implementing a 1D Poisson problem with variable coefficients
2. Solving it with traditional FEM at different mesh resolutions
3. Training FEONet on the same problem
4. Comparing convergence rates, accuracy, and computational efficiency

## Files

- `test_setup.py` - Verifies dependencies and data availability
- `quick_test.py` - Quick validation of basic functionality
- `run_comparison.py` - Full comparison study
- `README.md` - This file

## Usage

### 1. Test Setup
First, verify that all dependencies are available:
```bash
python test_setup.py
```

### 2. Quick Test
Run a quick validation to ensure everything works:
```bash
python quick_test.py
```

### 3. Full Comparison
Run the complete convergence study:
```bash
python run_comparison.py
```

For a quicker test with fewer mesh sizes:
```bash
python run_comparison.py --quick
```

### 4. Submit to Cluster
Use the provided SLURM script:
```bash
sbatch ../submit_poisson_comparison.sh
```

## Expected Results

If FEONet's claims are correct, we should see:
- **Convergence Rate**: FEONet should achieve similar or better convergence rates than FEM (~2.0 for P1 elements)
- **Accuracy**: FEONet should achieve comparable or better accuracy than FEM
- **Inference Speed**: FEONet should be faster for inference once trained
- **Training Overhead**: FEONet requires training time, but this is amortized over multiple queries

## Test Problem

We use a 1D variable coefficient Poisson problem:
```
-d/dx(a(x) * du/dx) + c(x) * u = f(x)  in (0,1)
u(0) = u(1) = 0
```

Where:
- `a(x) = 1 + 0.5 * (m₀*sin(n₀*π*x) + m₁*cos(n₁*π*x))` (diffusion coefficient)
- `c(x) = 0.1 + 0.05 * (m₀*cos(n₀*π*x) + m₁*sin(n₁*π*x))` (reaction coefficient)  
- `f(x) = f₀*sin(fn₀*π*x) + f₁*cos(fn₁*π*x)` (forcing function)

The coefficients `m₀, m₁, n₀, n₁, f₀, f₁, fn₀, fn₁` are randomly sampled for each problem instance.

## Validation Criteria

The test validates FEONet's claims by checking:

1. **Convergence Rate**: Does FEONet achieve the claimed convergence rate of ~2.0?
2. **Accuracy**: Is FEONet as accurate as traditional FEM?
3. **Consistency**: Are the results consistent across different mesh sizes?
4. **Efficiency**: Is FEONet faster for inference after training?

## Output

The comparison generates:
- `convergence_comparison.png` - Convergence plots
- `comparison_results.csv` - Numerical results
- Console output with convergence rates and summary

## Interpretation

- **If FEONet converges better**: The claims are validated
- **If FEONet converges similarly**: The claims about equivalent performance are validated
- **If FEONet converges worse**: The claims may need further investigation or the implementation may need refinement

## Notes

- This is a simplified test case focusing on 1D problems
- The full FEONet paper includes more complex 2D problems and boundary layer phenomena
- Training time is not directly comparable since FEONet learns an operator while FEM solves individual instances
- The comparison focuses on the core convergence claims rather than all features of FEONet
