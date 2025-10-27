#!/usr/bin/env python3
"""
FEONet vs Traditional FEM Comparison Script

This script tests the convergence claims made by the FEONet authors by:
1. Implementing a simple 1D Poisson problem with variable coefficients
2. Solving it with traditional FEM at different mesh resolutions
3. Training FEONet on the same problem
4. Comparing convergence rates and accuracy

The goal is to validate whether FEONet truly converges better than traditional FEM.
"""

import os
import sys
import time
import pickle
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
from scipy import sparse
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import scipy.interpolate

# Add parent directory to path for imports
sys.path.append(os.path.abspath('..'))
from models import CNN1D

class PoissonProblem1D:
    """
    1D Poisson problem with variable coefficients:
    -d/dx(a(x) * du/dx) + c(x) * u = f(x)  in (0,1)
    u(0) = u(1) = 0
    """
    
    def __init__(self, ne=32, basis_order=1):
        """
        Initialize 1D Poisson problem.
        
        Args:
            ne: Number of elements
            basis_order: 1 for P1, 2 for P2 elements
        """
        self.ne = ne
        self.basis_order = basis_order
        self.setup_mesh()
        
    def setup_mesh(self):
        """Setup 1D mesh and basis functions."""
        if self.basis_order == 1:
            # P1 elements: linear basis functions
            self.nodes = np.linspace(0, 1, self.ne + 1)
            self.n_nodes = len(self.nodes)
            self.h = 1.0 / self.ne
        else:
            # P2 elements: quadratic basis functions
            self.nodes = np.linspace(0, 1, 2 * self.ne + 1)
            self.n_nodes = len(self.nodes)
            self.h = 1.0 / (2 * self.ne)
    
    def assemble_system(self, a_func, c_func, f_func):
        """
        Assemble the finite element system Ax = b.
        
        Args:
            a_func: Diffusion coefficient function a(x)
            c_func: Reaction coefficient function c(x)  
            f_func: Right-hand side function f(x)
            
        Returns:
            A: Stiffness matrix
            b: Load vector
        """
        n = self.n_nodes
        A = sparse.lil_matrix((n, n))
        b = np.zeros(n)
        
        if self.basis_order == 1:
            # P1 elements
            for i in range(self.ne):
                # Element nodes
                x_left = self.nodes[i]
                x_right = self.nodes[i + 1]
                h_e = x_right - x_left
                
                # Evaluate coefficients at element midpoint
                x_mid = (x_left + x_right) / 2
                a_val = a_func(x_mid)
                c_val = c_func(x_mid)
                f_val = f_func(x_mid)
                
                # Local stiffness matrix (2x2 for P1)
                K_local = (a_val / h_e) * np.array([[1, -1], [-1, 1]])
                M_local = (c_val * h_e / 6) * np.array([[2, 1], [1, 2]])
                A_local = K_local + M_local
                
                # Local load vector
                b_local = (f_val * h_e / 2) * np.array([1, 1])
                
                # Assembly
                for ii in range(2):
                    for jj in range(2):
                        A[i + ii, i + jj] += A_local[ii, jj]
                    b[i + ii] += b_local[ii]
        
        # Apply Dirichlet boundary conditions u(0) = u(1) = 0
        A[0, :] = 0
        A[0, 0] = 1
        b[0] = 0
        
        A[-1, :] = 0
        A[-1, -1] = 1
        b[-1] = 0
        
        return A.tocsr(), b
    
    def solve_fem(self, a_func, c_func, f_func):
        """
        Solve the FEM system.
        
        Returns:
            u: Solution vector
            nodes: Node coordinates
        """
        A, b = self.assemble_system(a_func, c_func, f_func)
        u = spsolve(A, b)
        return u, self.nodes

class VariableCoefficientDataset(Dataset):
    """Dataset for variable coefficient problems."""
    
    def __init__(self, num_samples=1000, ne=32, basis_order=1, seed=42):
        self.num_samples = num_samples
        self.ne = ne
        self.basis_order = basis_order
        
        np.random.seed(seed)
        self.generate_data()
    
    def generate_coefficient_function(self):
        """Generate random coefficient functions."""
        # Random Fourier coefficients for a(x) and c(x)
        m0, m1 = np.random.uniform(-1, 1, 2)
        n0, n1 = np.random.uniform(1, 5, 2)
        
        def a_func(x):
            return 1.0 + 0.5 * (m0 * np.sin(n0 * np.pi * x) + m1 * np.cos(n1 * np.pi * x))
        
        def c_func(x):
            return 0.1 + 0.05 * (m0 * np.cos(n0 * np.pi * x) + m1 * np.sin(n1 * np.pi * x))
        
        # Right-hand side (forcing function)
        f0, f1 = np.random.uniform(-2, 2, 2)
        fn0, fn1 = np.random.uniform(1, 3, 2)
        
        def f_func(x):
            return f0 * np.sin(fn0 * np.pi * x) + f1 * np.cos(fn1 * np.pi * x)
        
        return a_func, c_func, f_func, (m0, m1, n0, n1, f0, f1, fn0, fn1)
    
    def generate_data(self):
        """Generate training data."""
        self.data = []
        problem = PoissonProblem1D(self.ne, self.basis_order)
        
        for i in range(self.num_samples):
            a_func, c_func, f_func, params = self.generate_coefficient_function()
            
            # Solve with FEM
            u_fem, nodes = problem.solve_fem(a_func, c_func, f_func)
            
            # Store coefficient values at nodes
            a_vals = np.array([a_func(x) for x in nodes])
            c_vals = np.array([c_func(x) for x in nodes])
            f_vals = np.array([f_func(x) for x in nodes])
            
            self.data.append({
                'u': u_fem,
                'a': a_vals,
                'c': c_vals,
                'f': f_vals,
                'params': params,
                'nodes': nodes
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

class FEONetTrainer:
    """Trainer for FEONet model."""
    
    def __init__(self, ne=32, basis_order=1, device='cpu'):
        self.ne = ne
        self.basis_order = basis_order
        self.device = device
        
        # Initialize model
        self.model = CNN1D(
            act='relu',
            d_in=3,  # a(x), c(x), f(x)
            filters=32,
            d_out=ne + 1 if basis_order == 1 else 2*ne + 1,
            blocks=4,
            kernel_size=5,
            padding=2
        ).to(device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.problem = PoissonProblem1D(ne, basis_order)
        
    def compute_loss(self, coeffs_pred, a_vals, c_vals, f_vals):
        """
        Compute FEONet loss based on variational residual.
        
        Args:
            coeffs_pred: Predicted FEM coefficients
            a_vals, c_vals, f_vals: Coefficient functions at nodes
        """
        batch_size = coeffs_pred.shape[0]
        total_loss = 0
        
        for i in range(batch_size):
            # Convert to numpy for FEM assembly
            a_func = lambda x: np.interp(x, self.problem.nodes, a_vals[i].cpu().numpy())
            c_func = lambda x: np.interp(x, self.problem.nodes, c_vals[i].cpu().numpy())
            f_func = lambda x: np.interp(x, self.problem.nodes, f_vals[i].cpu().numpy())
            
            # Assemble system
            A, b = self.problem.assemble_system(a_func, c_func, f_func)
            
            # Convert to torch tensors
            A_torch = torch.tensor(A.toarray(), dtype=torch.float32, device=self.device)
            b_torch = torch.tensor(b, dtype=torch.float32, device=self.device)
            
            # Compute residual ||Au - b||^2
            residual = torch.matmul(A_torch, coeffs_pred[i, 0, :]) - b_torch
            loss = torch.sum(residual ** 2)
            total_loss += loss
        
        return total_loss / batch_size
    
    def train(self, dataset, epochs=1000, batch_size=32):
        """Train the FEONet model."""
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        losses = []
        self.model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            
            for batch in dataloader:
                # Prepare input: stack a, c, f values
                a_vals = batch['a'].float().to(self.device)
                c_vals = batch['c'].float().to(self.device)
                f_vals = batch['f'].float().to(self.device)
                
                # Stack coefficients as input channels
                inputs = torch.stack([a_vals, c_vals, f_vals], dim=1)  # [batch, 3, n_nodes]
                
                # Forward pass
                self.optimizer.zero_grad()
                coeffs_pred = self.model(inputs)
                
                # Compute loss
                loss = self.compute_loss(coeffs_pred, a_vals, c_vals, f_vals)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            losses.append(avg_loss)
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch:4d}, Loss: {avg_loss:.6f}")
        
        return losses

def run_convergence_study():
    """Run convergence study comparing FEONet vs traditional FEM."""
    print("Running FEONet vs FEM Convergence Study")
    print("=" * 50)
    
    # Test different mesh resolutions
    mesh_sizes = [16, 32, 64, 128]
    results = []
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    for ne in mesh_sizes:
        print(f"\nTesting mesh size: {ne} elements")
        
        # Generate test data
        print("Generating test data...")
        test_dataset = VariableCoefficientDataset(num_samples=100, ne=ne, seed=123)
        
        # Train FEONet
        print("Training FEONet...")
        trainer = FEONetTrainer(ne=ne, device=device)
        train_dataset = VariableCoefficientDataset(num_samples=500, ne=ne, seed=42)
        
        start_time = time.time()
        losses = trainer.train(train_dataset, epochs=500, batch_size=16)
        feonet_train_time = time.time() - start_time
        
        # Evaluate on test data
        print("Evaluating...")
        trainer.model.eval()
        
        fem_errors = []
        feonet_errors = []
        fem_times = []
        feonet_times = []
        
        with torch.no_grad():
            for i, sample in enumerate(test_dataset):
                if i >= 20:  # Test on first 20 samples
                    break
                
                # FEM solution (ground truth with finer mesh)
                fine_problem = PoissonProblem1D(ne * 4, 1)  # 4x finer mesh
                
                # Reconstruct functions
                nodes = sample['nodes']
                a_func = lambda x: np.interp(x, nodes, sample['a'])
                c_func = lambda x: np.interp(x, nodes, sample['c'])
                f_func = lambda x: np.interp(x, nodes, sample['f'])
                
                # Fine FEM solution
                start_time = time.time()
                u_fine, nodes_fine = fine_problem.solve_fem(a_func, c_func, f_func)
                fem_time = time.time() - start_time
                fem_times.append(fem_time)
                
                # Coarse FEM solution
                u_fem = sample['u']
                u_fem_interp = np.interp(nodes_fine, nodes, u_fem)
                fem_error = np.sqrt(np.mean((u_fine - u_fem_interp) ** 2))
                fem_errors.append(fem_error)
                
                # FEONet prediction
                inputs = torch.stack([
                    torch.tensor(sample['a'], dtype=torch.float32),
                    torch.tensor(sample['c'], dtype=torch.float32),
                    torch.tensor(sample['f'], dtype=torch.float32)
                ], dim=0).unsqueeze(0).to(device)  # [1, 3, n_nodes]
                
                start_time = time.time()
                u_feonet = trainer.model(inputs)[0, 0, :].cpu().numpy()
                feonet_time = time.time() - start_time
                feonet_times.append(feonet_time)
                
                # Interpolate FEONet solution to fine mesh
                u_feonet_interp = np.interp(nodes_fine, nodes, u_feonet)
                feonet_error = np.sqrt(np.mean((u_fine - u_feonet_interp) ** 2))
                feonet_errors.append(feonet_error)
        
        # Store results
        result = {
            'ne': ne,
            'h': 1.0 / ne,
            'fem_error_mean': np.mean(fem_errors),
            'fem_error_std': np.std(fem_errors),
            'feonet_error_mean': np.mean(feonet_errors),
            'feonet_error_std': np.std(feonet_errors),
            'fem_time_mean': np.mean(fem_times),
            'feonet_time_mean': np.mean(feonet_times),
            'feonet_train_time': feonet_train_time,
            'final_loss': losses[-1] if losses else float('inf')
        }
        results.append(result)
        
        print(f"FEM Error: {result['fem_error_mean']:.6f} ± {result['fem_error_std']:.6f}")
        print(f"FEONet Error: {result['feonet_error_mean']:.6f} ± {result['feonet_error_std']:.6f}")
        print(f"FEM Time: {result['fem_time_mean']:.6f}s")
        print(f"FEONet Time: {result['feonet_time_mean']:.6f}s")
    
    return results

def analyze_results(results):
    """Analyze and plot convergence results."""
    print("\n" + "=" * 50)
    print("CONVERGENCE ANALYSIS")
    print("=" * 50)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Compute convergence rates
    h_values = df['h'].values
    fem_errors = df['fem_error_mean'].values
    feonet_errors = df['feonet_error_mean'].values
    
    # Fit convergence rates (log-log slope)
    log_h = np.log(h_values)
    log_fem_err = np.log(fem_errors)
    log_feonet_err = np.log(feonet_errors)
    
    fem_rate = np.polyfit(log_h, log_fem_err, 1)[0]
    feonet_rate = np.polyfit(log_h, log_feonet_err, 1)[0]
    
    print(f"FEM Convergence Rate: {fem_rate:.2f}")
    print(f"FEONet Convergence Rate: {feonet_rate:.2f}")
    print(f"Theoretical P1 Rate: 2.0")
    
    # Create plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # Convergence plot
    ax1.loglog(h_values, fem_errors, 'o-', label=f'FEM (rate={fem_rate:.2f})', linewidth=2)
    ax1.loglog(h_values, feonet_errors, 's-', label=f'FEONet (rate={feonet_rate:.2f})', linewidth=2)
    ax1.loglog(h_values, h_values**2, '--', label='h² (theoretical)', alpha=0.7)
    ax1.set_xlabel('Mesh size h')
    ax1.set_ylabel('L² Error')
    ax1.set_title('Convergence Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Error comparison
    mesh_labels = [f'{ne}' for ne in df['ne']]
    x_pos = np.arange(len(mesh_labels))
    width = 0.35
    
    ax2.bar(x_pos - width/2, fem_errors, width, label='FEM', alpha=0.7)
    ax2.bar(x_pos + width/2, feonet_errors, width, label='FEONet', alpha=0.7)
    ax2.set_xlabel('Number of Elements')
    ax2.set_ylabel('L² Error')
    ax2.set_title('Error Comparison by Mesh Size')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(mesh_labels)
    ax2.legend()
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Timing comparison
    ax3.bar(x_pos - width/2, df['fem_time_mean'], width, label='FEM', alpha=0.7)
    ax3.bar(x_pos + width/2, df['feonet_time_mean'], width, label='FEONet', alpha=0.7)
    ax3.set_xlabel('Number of Elements')
    ax3.set_ylabel('Inference Time (s)')
    ax3.set_title('Inference Time Comparison')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(mesh_labels)
    ax3.legend()
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    # Training time
    ax4.bar(mesh_labels, df['feonet_train_time'], alpha=0.7, color='orange')
    ax4.set_xlabel('Number of Elements')
    ax4.set_ylabel('Training Time (s)')
    ax4.set_title('FEONet Training Time')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('convergence_comparison.png', dpi=300, bbox_inches='tight')
    print("\nPlot saved as 'convergence_comparison.png'")
    
    # Save results
    df.to_csv('comparison_results.csv', index=False)
    print("Results saved as 'comparison_results.csv'")
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    better_convergence = feonet_rate > fem_rate
    print(f"Does FEONet converge better than FEM? {'YES' if better_convergence else 'NO'}")
    print(f"FEONet convergence rate: {feonet_rate:.2f}")
    print(f"FEM convergence rate: {fem_rate:.2f}")
    print(f"Difference: {feonet_rate - fem_rate:.2f}")
    
    # Check if FEONet is faster for inference
    faster_inference = df['feonet_time_mean'].iloc[-1] < df['fem_time_mean'].iloc[-1]
    print(f"Is FEONet faster for inference? {'YES' if faster_inference else 'NO'}")
    
    return df

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='FEONet vs FEM Comparison')
    parser.add_argument('--quick', action='store_true', help='Run quick test with fewer samples')
    args = parser.parse_args()
    
    if args.quick:
        print("Running quick test...")
        # Modify parameters for quick test
        global mesh_sizes
        mesh_sizes = [16, 32]
    
    try:
        # Run convergence study
        results = run_convergence_study()
        
        # Analyze results
        df = analyze_results(results)
        
        print("\nComparison completed successfully!")
        
    except Exception as e:
        print(f"Error during comparison: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
