# Finite Element Operator Network for Solving Elliptic-type parametric PDEs

This is an official FeniCS and PyTorch implementation of the (1) [Finite Element Operator Network for Solving Elliptic-type parametric PDEs](https://arxiv.org/abs/2308.04690) paper and (2) [Error analysis for finite element operator learning methods for solving parametric second-order elliptic PDEs](https://arxiv.org/abs/2404.17868)  by Jae Yong Lee, Seungchan Ko, Youngjoon Hong.


## 1. 1D_variable_coefficient (p.13 & eq.(3.3) in the paper (1)).

In the folder "1D_variable_coefficient":

### Step1 - Assemble and save the matrices
To assemble the matrices, use the FeniCS-based code
```
FeniCS_assemble.ipynb
```

### Step2 - Save the train and test data by interpolation.
Using the 'create_data_interpol.py' code, you can interpolate using exact data.
```
python3 create_data_interpol.py --type varcoeff --num_data 1000 --basis_order 2 --kind train --ne 32 --ne_exact 300
```
```
python3 create_data_interpol.py --type varcoeff --num_data 1000 --basis_order 2 --kind validate --ne 32 --ne_exact 300
```

### Step3 - Train the FEONet
```
python3 -u FEONet_1D.py test --seed 0 --gpu 0 --type varcoeff --num_train_data 1000 --num_validate_data 1000 --basis_order 2 --ne 32 --model CNN1D --blocks 4 --ks 5 --filters 32 --epochs 100000 > train/log.out
```



## 2. 1D_nonlinear_Burgers (p.13 & eq.(3.4) in the paper(1)).

In the folder "1D_nonlinear_Burgers":

### Step1 - Assemble and save the matrices
To assemble the matrices, use the FeniCS-based code
```
FeniCS_assemble.ipynb
```

### Step2 - Save the train and test data by interpolation.
Using the 'create_data_interpol.py' code, you can interpolate using exact data.
```
python3 create_data_interpol.py --type burgers --num_data 3000 --basis_order 1 --kind train --ne 128 --ne_exact 512
```
```
python3 create_data_interpol.py --type burgers --num_data 3000 --basis_order 1 --kind validate --ne 128 --ne_exact 512
```

### Step3 - Train the FEONet
```
python3 -u FEONet_1D.py test --seed 0 --gpu 0 --type burgers --num_train_data 3000 --num_validate_data 3000 --basis_order 1 --ne 128 --model CNN1D --blocks 4 --ks 5 --filters 32 --epochs 100000 > train/log.out
```


## 3. 2D_circlehole (p.19 & eq.(5.2) in the paper(2)).

In the folder "2D_circlehole":

### Step1 - Assemble and save the matrices
To assemble the matrices, use the FeniCS-based code
```
FeniCS_assemble.ipynb
```

### Step2 - Save the train and test data by interpolation.
Using the 'create_data_interpol.py' code, you can interpolate using exact data.
```
python3 create_data_interpol.py --type circlehole --num_data 1000 --basis_order 2 --kind train --ne 555 --ne_exact 1530
```
```
python3 create_data_interpol.py --type circlehole --num_data 1000 --basis_order 2 --kind validate --ne 555 --ne_exact 1530
```

### Step3 - Train the FEONet
W/o preconditioning
```
python3 -u FEONet_2D.py test --seed 0 --gpu 1 --type circlehole --num_train_data 1000 --num_validate_data 1000 --basis_order 2 --ne 555 --model CNN2D --resol_in 20 --blocks 4 --ks 5 --filters 32 --epochs 100000 > train/log.out
```

With preconditioning
```
python3 -u FEONet_2D.py test_precond --seed 0 --gpu 2 --type circlehole --num_train_data 1000 --num_validate_data 1000 --basis_order 2 --ne 555 --model CNN2D --resol_in 20 --blocks 4 --ks 5 --filters 32 --epochs 100000 --do_precond > train/log_precond.out
```

## 4. 2D_stokes (p.15 & eq.(3.7) in the paper(1)).

In the folder "2D_stokes":

### Step1 - Assemble and save the matrices
To assemble the matrices, use the FeniCS-based code
```
FeniCS_assemble.ipynb
```

### Step2 - Save the train and test data by interpolation.
Using the 'create_data_interpol.py' code, you can interpolate using exact data.
```
python3 create_data_interpol.py --type stokes --num_data 1000 --basis_order 2x1 --kind train --ne 72 --ne_exact 450
```
```
python3 create_data_interpol.py --type stokes --num_data 1000 --basis_order 2x1 --kind validate --ne 72 --ne_exact 450
```

### Step3 - Train the FEONet
```
python3 -u FEONet_2D.py test_re --seed 1 --gpu 4 --type stokes --num_train_data 1000 --num_validate_data 1000 --basis_order 2x1 --ne 72 --model CNN2D --resol_in 50 --blocks 4 --ks 5 --filters 32 --epochs 100000 > train/log.out
```
## Citations

```
@article{lee2023finite,
  title={Finite Element Operator Network for Solving Elliptic-type parametric PDEs},
  author={Lee, Jae Yong and Ko, Seungchan and Hong, Youngjoon},
  journal={To apper in SIAM Journal on Scientific Computing},
  year={2025}
}
@article{hong2024error,
  title={Error analysis for finite element operator learning methods for solving parametric second-order elliptic PDEs},
  author={Hong, Youngjoon and Ko, Seungchan and Lee, Jaeyong},
  journal={arXiv preprint arXiv:2404.17868},
  year={2024}
}
```

## Architecture Comparison

### Traditional FEM Architecture

```mermaid
graph TD

    A["PDE Input:<br/>f, boundary conditions, parameters"] --> B["Domain Triangulation<br/>Mesh Generation"]

    B --> C["Basis Functions<br/>P1 or P2 elements"]

    C --> D["Variational Formulation<br/>Weak Form"]

    D --> E["Assemble System<br/>A_{ik} = B(φ_k, φ_i)<br/>F_i = ℓ(φ_i)"]

    E --> F["Linear System<br/>Aα = F"]

    F --> G["Solve Linear System<br/>LU / GMRES / CG<br/>O(N^3) cost"]

    G --> H["Extract Coefficients α"]

    H --> I["Reconstruct Solution<br/>u_h = Σ α_k φ_k"]



    style A fill:#e1f5e1

    style B fill:#e1e5f5

    style C fill:#e1e5f5

    style D fill:#f5e1e1

    style E fill:#f5e1e1

    style F fill:#f5f0e1

    style G fill:#fff0e1

    style H fill:#f5f0e1

    style I fill:#e1f5e1
```

**Key Characteristics:**
- Deterministic: Each new parameter requires solving a new linear system
- Computational Cost: O(N³) for direct solvers
- Well-established convergence theory
- Must re-solve for each parameter change

### FEONet Architecture

```mermaid
graph TD

    A["PDE Input:<br/>f, boundary conditions, parameters"] --> B["Domain Triangulation<br/>Mesh Generation"]

    B --> C["Basis Functions<br/>P1 or P2 elements"]

    C --> D["Variational Formulation<br/>Weak Form<br/>Pre-compute A and F"]

    D --> E["Neural Network Input<br/>Load vector F or PDE parameters"]

    E --> F["CNN1D/CNN2D Model<br/>Convolutional Layers"]

    F --> G["Neural Network Prediction<br/>α̂ = CNN(F)"]

    G --> H["Reconstruct Solution<br/>û_h = Σ α̂_k φ_k"]

    H --> I["Compute Loss<br/>L = ||Aα̂ - F||²<br/>Variational Residual"]

    I --> J{"Training?"}

    J -->|Yes| K["Update Network Parameters<br/>Backpropagation"]

    K --> F

    J -->|No| L["Predicted Solution<br/>O(1) inference cost"]



    style A fill:#e1f5e1

    style B fill:#e1e5f5

    style C fill:#e1e5f5

    style D fill:#f5e1e1

    style E fill:#f0e1f5

    style F fill:#fff0e1

    style G fill:#fff0e1

    style H fill:#e1f5e1

    style I fill:#f5e1f0

    style K fill:#fff0e1

    style L fill:#e1f5e1
```

**Key Characteristics:**
- Unsupervised: No paired training data needed
- Fast Inference: O(1) after training
- Maintains FEM structure and boundary conditions
- 267x faster for parameter sweeps

### Neural Network Model Detail

```mermaid
graph LR
    A[Input:<br/>Load Vector F<br/>1×N or grid] --> B[Convolutional Layer 1<br/>Conv + Activation]
    B --> C{Residual Blocks<br/>Optional}
    C -->|Yes| D[Conv Block 1<br/>Conv + Activation]
    D --> E[Conv Block 2<br/>Conv + Activation]
    E --> F[Conv Block N<br/>Conv + Activation]
    F --> G[Head Conv Layer<br/>Conv]
    C -->|No| G
    G --> H[Flatten]
    H --> I[Fully Connected<br/>Linear Layer]
    I --> J[Output:<br/>Coefficients α̂<br/>1×N]
    
    style A fill:#e1f5e1
    style B fill:#fff0e1
    style D fill:#fff0e1
    style E fill:#fff0e1
    style F fill:#fff0e1
    style G fill:#fff0e1
    style H fill:#f0e1f5
    style I fill:#f0e1f5
    style J fill:#e1f5e1
```

### Comparison Table

| Aspect | Traditional FEM | FEONet |
|--------|----------------|--------|
| **Solution Method** | Direct linear solver | Neural network prediction |
| **Training Data** | None needed | Unsupervised (no solution pairs) |
| **Computational Cost** | O(N³) per solve | O(1) inference after training |
| **Time for 10,000 solves** | ~100 seconds | ~0.37 seconds |
| **Parameter Variation** | Re-solve each time | Instant prediction |
| **Accuracy** | Exact (within discretization) | Approximation with learned patterns |
| **Boundary Conditions** | Exactly satisfied | Exactly satisfied (inherited) |
| **Use Case** | Single solves | Parameter sweeps, real-time |