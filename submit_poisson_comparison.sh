#!/bin/bash
#SBATCH --job-name=feonet_poisson_comparison
#SBATCH --output=logs/poisson_comparison_%j.out
#SBATCH --error=logs/poisson_comparison_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

# FEONet vs FEM Comparison for 1D Poisson Problem
# Compares FEONet neural operator with traditional FEM on simple Poisson equation
#
# Submit with: sbatch submit_poisson_comparison.sh

echo "Starting FEONet vs FEM Poisson comparison"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Date: $(date)"
echo ""

# Load necessary modules (adjust for your cluster)
# Uncomment and modify as needed for your HPC environment:
# module load python/3.9
# module load cuda/11.8
# module load pytorch/2.0

# Activate virtual environment if available
# Check common virtual environment locations
if [ -d "/cluster/home/tawal01/ASR/venv" ]; then
    echo "Activating virtual environment from ASR..."
    source /cluster/home/tawal01/ASR/venv/bin/activate
elif [ -d "/cluster/home/tawal01/venv" ]; then
    echo "Activating virtual environment from home..."
    source /cluster/home/tawal01/venv/bin/activate
elif [ -d "venv" ]; then
    echo "Activating local virtual environment..."
    source venv/bin/activate
else
    echo "No virtual environment found, using system Python"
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

# Check if GPU is available
if command -v nvidia-smi &> /dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    echo "GPU Memory: $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,units=MiB)"
else
    echo "GPU: nvidia-smi not available"
fi

# Check PyTorch installation
echo "Checking PyTorch..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch not available"

echo ""
echo "========================================"
echo "Running Setup Test"
echo "========================================"

# First run the setup test to ensure everything works
echo "Testing setup..."
python3 test_setup.py

if [ $? -eq 0 ]; then
    echo "Setup test passed!"
else
    echo "Setup test failed. Check dependencies."
    exit 1
fi

echo ""
echo "========================================"
echo "Running Full Comparison"
echo "========================================"

# Run the main comparison
echo "Starting comprehensive FEONet vs FEM comparison..."
python3 run_comparison.py

echo ""
echo "========================================"
echo "Results Summary"
echo "========================================"

# Display results if available
if [ -f "comparison_results.csv" ]; then
    echo "Comparison results saved to comparison_results.csv"
    echo "First few lines:"
    head -5 comparison_results.csv
else
    echo "No results file found"
fi

# List generated files
echo ""
echo "Generated files:"
ls -la *.png *.csv 2>/dev/null || echo "No output files found"

echo ""
echo "Comparison completed at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Check logs/ directory for detailed output"
