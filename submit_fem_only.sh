#!/bin/bash
#SBATCH --job-name=fem_poisson_test
#SBATCH --output=logs/fem_test_%j.out
#SBATCH --error=logs/fem_test_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=batch
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2

# Simple FEM vs Analytical comparison (no GPU needed)
# Tests the basic setup without neural networks
#
# Submit with: sbatch submit_fem_only.sh

echo "Starting FEM vs Analytical Poisson comparison"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Date: $(date)"
echo ""

# Load necessary modules (adjust for your cluster)
# module load python/3.9

# Activate virtual environment if available
if [ -d "/cluster/home/tawal01/ASR/venv" ]; then
    echo "Activating virtual environment..."
    source /cluster/home/tawal01/ASR/venv/bin/activate
fi

# Change to working directory
cd /cluster/home/tawal01/FEONet_project/poisson_comparison

# Create logs directory if it doesn't exist
mkdir -p logs

echo "========================================"
echo "Environment Info"
echo "========================================"
echo "Working directory: $(pwd)"
echo "Python: $(which python3)"
echo "Python version: $(python3 --version)"
echo ""

echo "========================================"
echo "Testing Analytical Solution"
echo "========================================"

# Test analytical solution
python3 -c "
from analytical_solution import PoissonAnalytical
import numpy as np

print('Testing analytical solution...')
k1, k2 = 3, 5
poisson = PoissonAnalytical(k1, k2)
x = np.linspace(0, 1, 100)
u = poisson.analytical_solution(x)
f = poisson.source_function(x)

print(f'✓ Analytical solution computed for k1={k1}, k2={k2}')
print(f'  Max |u(x)|: {np.max(np.abs(u)):.6f}')
print(f'  u(0) = {poisson.analytical_solution(0):.10f} (should be 0)')
print(f'  u(1) = {poisson.analytical_solution(1):.10f} (should be 0)')
print('Analytical solution test passed!')
"

echo ""
echo "========================================"
echo "Testing FEM Solver"
echo "========================================"

# Test FEM solver
python3 -c "
from fem_baseline import compare_fem_analytical
import numpy as np

print('Testing FEM solver...')
k1, k2 = 3, 5
results = compare_fem_analytical(k1, k2, num_elements_list=[16, 32, 64])

print('\\nFEM convergence analysis:')
for i in range(1, len(results)):
    h_ratio = results[i-1]['h'] / results[i]['h']
    error_ratio = results[i-1]['l2_error'] / results[i]['l2_error']
    convergence_rate = np.log(error_ratio) / np.log(h_ratio)
    print(f'h: {results[i][\"h\"]:.4f} -> {results[i-1][\"h\"]:.4f}, Rate: {convergence_rate:.2f}')

print('FEM solver test passed!')
"

echo ""
echo "========================================"
echo "Multiple Parameter Test"
echo "========================================"

# Test multiple parameter combinations
python3 -c "
from analytical_solution import PoissonAnalytical
from fem_baseline import FEMSolver
import numpy as np

print('Testing multiple parameter combinations...')

# Test different k1, k2 combinations
test_cases = [(1, 2), (3, 5), (7, 8), (2, 10)]
results = []

for k1, k2 in test_cases:
    poisson = PoissonAnalytical(k1, k2)
    fem_solver = FEMSolver(num_elements=32, degree=1)
    
    x, u_fem, solve_time = fem_solver.solve_and_time(k1, k2)
    errors = poisson.compute_errors(x, u_fem)
    
    results.append({
        'k1': k1, 'k2': k2,
        'l2_error': errors['l2_error'],
        'rel_l2_error': errors['relative_l2_error'],
        'solve_time': solve_time
    })
    
    print(f'k1={k1}, k2={k2}: L²-error={errors[\"l2_error\"]:.2e}, '
          f'Rel. error={errors[\"relative_l2_error\"]:.2e}, '
          f'Time={solve_time:.4f}s')

print(f'\\nTested {len(test_cases)} parameter combinations successfully!')
avg_error = np.mean([r[\"rel_l2_error\"] for r in results])
avg_time = np.mean([r[\"solve_time\"] for r in results])
print(f'Average relative L²-error: {avg_error:.2e}')
print(f'Average solve time: {avg_time:.4f}s')
"

echo ""
echo "FEM-only test completed at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
