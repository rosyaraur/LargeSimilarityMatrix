# Landmark-Clustering for Large-Scale Similarity Matrices

This repository contains high-performance Python and R implementations of the Landmark-Clustering algorithm. It is designed to rapidly compute massive similarity matrices (such as Genomic Relationship Matrices or GRMs) by bypassing the computational bottleneck of $O(N^2)$ operations.

---

## 🧠 Algorithm Details

Computing an exact pairwise similarity matrix for a massive dataset is a mathematically quadratic problem. For $N$ samples and $M$ variables, exact calculation requires $O(N^2 \times M)$ operations. The Landmark-Clustering algorithm (drawing heavily from Nyström approximation techniques) circumvents this by assuming that biological and structured data lies on a lower-dimensional manifold.

Instead of calculating every pair exactly, the algorithm computes exact distances within dense local neighborhoods and approximates the vast, distant relationships using representative proxies. This reduces the time complexity from $O(N^2)$ down to approximately $O(N \cdot K \cdot L)$, where $K$ is the number of clusters and $L$ is the number of landmarks.

### The Five-Step Iterative Workflow

1. **Initialization:** The algorithm randomly distributes the $N$ total samples into $K$ distinct clusters.
2. **Landmark Selection:** A small, fixed number of individuals, $L$, are randomly sampled from each cluster to act as "landmarks" or anchors for that group.
3. **Iterative Refinement:** The exact similarity is computed between all $N$ samples and the $K \times L$ landmarks. Every sample is then reassigned to the cluster of its most similar landmark. This repeats until cluster populations stabilize.
4. **Centroid Approximation:** Once converged, the mean genome (centroid) for each cluster is computed. The distance between any two disparate clusters is accurately estimated by the dot-product of their respective centroids.
5. **Block-Matrix Assembly:** The final matrix is assembled in blocks. Individuals in the same cluster undergo an exact $O(N_{cluster}^2)$ pairwise calculation (diagonal blocks). Individuals in different clusters simply inherit the approximated centroid distance between their respective clusters (off-diagonal blocks).

### Mathematical Structure of the Output

The resulting matrix $S_{approx}$ takes the form of a heavily structured block matrix. Let $C_1, C_2, ... C_K$ represent the finalized clusters:

$$S_{approx} =  \begin{pmatrix} \mathbf{Exact}(C_1, C_1) & Approx(C_1, C_2) & \dots & Approx(C_1, C_K) \\ Approx(C_2, C_1) & \mathbf{Exact}(C_2, C_2) & \dots & Approx(C_2, C_K) \\ \vdots & \vdots & \ddots & \vdots \\ Approx(C_K, C_1) & Approx(C_K, C_2) & \dots & \mathbf{Exact}(C_K, C_K) \end{pmatrix}$$

---

## 🌍 Relevance and Applications

This algorithm is purpose-built to solve the physical limitations of modern bioinformatics and large-scale data science.

* **Biobank-Scale GWAS:** Modern biobanks (like the UK Biobank or All of Us) contain genetic data for hundreds of thousands of individuals. Performing genome-wide association studies (GWAS) using Mixed Linear Models (MLMs) requires a GRM to correct for population stratification and cryptic relatedness. This algorithm generates an approximation accurate enough for MLM variance component estimation without requiring a supercomputer.
* **Overcoming RAM Limits:** A standard $100,000 \times 100,000$ double-precision similarity matrix requires roughly **80 GB** of contiguous RAM just to instantiate. By building the matrix in completely independent cluster blocks, the memory footprint remains tiny, allowing blocks to be flushed to disk (e.g., HDF5 formats) iteratively.
* **Massive Speedups:** An exact calculation for a $100K \times 300K$ genomic matrix demands approximately $3 \times 10^{15}$ floating-point operations. By heavily leaning on parallelized block assembly and hardware SIMD vectorization, execution time shrinks from days down to minutes.

---

## 🚀 Key Features

* **C++ Backend:** Both Python and R implementations drop down into C++ for all heavy mathematical lifting.
* **True Multithreading:** Utilizes OpenMP to completely bypass the Python GIL and R's single-threaded limitations.
* **SIMD Vectorization:** Hardware-level vectorization forces CPU registers to process multiple markers in a single clock cycle.
* **Zero-Copy Memory:** Python implementation uses Pybind11 to read NumPy arrays directly from RAM without duplicating massive datasets.

---

## 🐍 Python Implementation Guide

The Python implementation relies on **Pybind11** to dynamically compile the C++ code at runtime and interface directly with **NumPy** arrays.

### Prerequisites

You will need a C++ compiler installed on your system (GCC for Linux, Clang for macOS, or MSVC for Windows) that supports OpenMP.

Install the required Python packages using pip:
`pip install numpy pybind11`

> **macOS Note:** Apple's default Clang does not include OpenMP natively. You must install it via Homebrew (`brew install libomp`) before executing the script.

### Running the Code

The Python script is completely self-contained. It will dynamically generate the C++ source, compile the shared library, and execute the benchmark. Simply run:
`python landmark_benchmark.py`

---

## 📊 R Implementation Guide

The R implementation utilizes **Rcpp** and **RcppArmadillo** for seamless C++ integration and fast matrix operations natively within the R environment.

### Prerequisites

You will need Rtools (Windows) or standard compiler tools (macOS/Linux) installed on your system.

Open your R console and install the necessary libraries:
`install.packages(c("Rcpp", "RcppArmadillo"))`

### Running the Code

The R script uses `sourceCpp` to compile the C++ logic on the fly. You can run it directly from your terminal or source it inside RStudio:
`Rscript landmark_benchmark.R`

---

## ⚙️ Configuration & Hyperparameters

Both scripts allow you to tune the algorithm to your specific hardware and dataset size. Look for the following variables in the execution block of either script:

| Parameter | Description | Recommended Default |
| --- | --- | --- |
| `K` | The number of distinct clusters to initialize. | **50 - 100** |
| `L` | The number of landmark representatives to sample per cluster. | **5 - 10** |
| `max_iter` | Maximum iterations for cluster reassignment before stabilization. | **5** |
| `num_cores` | Number of CPU threads to allocate for OpenMP multithreading. | **Max physical cores** |

---

## 📈 Expected Benchmarks

On a standard 4-core machine running the provided toy dataset ($5,000$ samples $\times$ $10,000$ markers), you can expect:

* **Exact Calculation:** ~1.5 to 3.0 seconds
* **Landmark Approximation:** ~0.2 to 0.5 seconds
* **Accuracy:** Mean Squared Error (MSE) typically $< 0.05$ relative to the exact matrix.
