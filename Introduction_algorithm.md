# Landmark-Clustering Algorithm for Large-Scale Similarity Matrices

 Issue: large matrix - Computing a $100,000 \times 100,000$ exact similarity matrix with $300,000$ variables naively requires roughly $3 \times 10^{15}$ operations, which is computationally brutal.

The approach here describing is a highly effective approximation technique, closely related to **Nyström approximation** and **Landmark-based clustering**. By calculating exact distances locally (within clusters) and approximating globally (between clusters using sampled representatives), you drastically reduce the computational burden from $O(N^2)$ to a much more manageable scale.

Since ywe  variables are discrete (e.g., $1, 0, -1$, which strongly implies genomic SNP data or ternary data), we can formalize your idea into a highly efficient iterative algorithm.

### The "Landmark-Cluster" Approximation Algorithm

Here is how you can formalize and implement your exact idea into a mathematically sound algorithm:

1. **Initialize Random Clusters:** O(N) complexity.
Randomly assign your $100,000$ samples into $K = 100$ clusters. Each cluster $C_k$ will initially contain roughly $1,000$ individuals.


2. **Sample Representatives (Landmarks):** Choosing the anchors.
From each cluster, randomly sample $L$ individuals (e.g., $L = 10$). These $100 \times 10 = 1,000$ individuals are your "landmarks" or "anchors."

*Optional optimization:* Instead of random sampling, calculate the centroid of the cluster and pick the $L$ individuals closest to the centroid to ensure they truly represent the cluster core.


3. **Calculate Between-Cluster Similarities:** Global approximation.
Calculate the exact similarity matrix between all $1,000$ landmarks across all clusters. This is a tiny $1,000 \times 1,000$ matrix.

To find the distance between any two clusters $C_A$ and $C_B$, average the distances between their respective landmarks. You now have a rough map of how far apart every cluster is from one another.


4. **Calculate Within-Cluster Similarities:** Local exact calculation.
For each of the $100$ clusters, calculate the exact pairwise similarity matrix for the $1,000$ individuals inside it.

Instead of one massive $100,000 \times 100,000$ matrix, you are computing one hundred $1,000 \times 1,000$ matrices. This is significantly faster and easily parallelized across multiple CPU cores.


5. **Iterate and Reassign:** Refining the clusters.
Now that you know the exact similarities within clusters and the approximate locations of other clusters, check if any individuals on the "edge" of their current cluster are actually closer to the landmarks of a neighboring cluster.

If they are, reassign them to the closer cluster. Repeat Steps 2 through 5 until fewer than $1\%$ of samples change clusters (convergence).


6. **Construct the Final Matrix:** Block matrix assembly.
Once converged, assemble your final similarity matrix. The diagonal blocks (within-cluster) are populated with our exact calculations. The off-diagonal blocks (between-cluster) are populated using the approximate distances derived from the landmarks.


---



## A Scalable Approach to Genomic Relationship Matrices (GRMs)

---

## 1. The Core Concept

Computing a full exact similarity matrix (such as a Genomic Relationship Matrix) for a massively large cohort is computationally devastating. For $N$ samples (e.g., $100,000$) and $M$ variables/markers (e.g., $300,000$), calculating the exact distance between every pair requires computing $O(N^2 \times M)$ operations. Naively, this demands trillions of calculations and astronomical memory allocations ($80+$ GB just to store the output matrix).

The **Landmark-Clustering Algorithm** (often referred to as a "shotgun" or "nyström-inspired" approximation) solves this by recognizing that human genomic data—and biological data at large—is highly structured. Instead of computing every pairwise distance exactly, it limits exact calculations to dense local neighborhoods (clusters) and estimates distant relationships using representative proxies (landmarks).

### 1.1 Algorithmic Workflow

The algorithm operates iteratively through the following phases:

1.  **Initialization:** Randomly assign $N$ individuals into $K$ distinct clusters.
2.  **Landmark Selection:** Sample a small number of representatives, $L$ (landmarks), from each cluster. 
3.  **Iterative Refinement (The "Shotgun" Phase):** 
    *   Compute the exact similarity between every sample ($N$) and every landmark ($K \times L$).
    *   Reassign each sample to the cluster containing its most similar landmark.
    *   Repeat this process until cluster assignments stabilize (convergence).
4.  **Centroid Approximation:** Calculate the "mean" genome (centroid) for each converged cluster. The distance between any two clusters is mathematically estimated by the exact dot-product of their respective centroids.
5.  **Block-Matrix Assembly:** 
    *   **Within-Cluster (Diagonal Blocks):** Calculate exact pairwise similarities for individuals belonging to the same cluster.
    *   **Between-Cluster (Off-Diagonal Blocks):** Populate the distances between individuals in different clusters using the centroid-approximated distance.

### 1.2 Mathematical Representation of the Final Matrix

The resulting matrix $S_{approx}$ has a block structure. Let $C_1, C_2, ... C_K$ represent clusters:

$$
S_{approx} = 
\begin{pmatrix}
\mathbf{Exact}(C_1, C_1) & Approx(C_1, C_2) & \dots & Approx(C_1, C_K) \\
Approx(C_2, C_1) & \mathbf{Exact}(C_2, C_2) & \dots & Approx(C_2, C_K) \\
\vdots & \vdots & \ddots & \vdots \\
Approx(C_K, C_1) & Approx(C_K, C_2) & \dots & \mathbf{Exact}(C_K, C_K)
\end{pmatrix}
$$

---

## 2. Importance and Application

The primary importance of this algorithm lies in its ability to **break the $O(N^2)$ computational bottleneck**.

*   **Massive Scalability:** By reducing global exact calculations to local neighborhoods, an operation that would normally take days on a supercomputer can be completed in minutes on a standard multicore server.
*   **Memory Efficiency:** Dense matrices cannot easily fit in RAM. Because the algorithm calculates disjoint blocks, matrices can be streamed to disk (e.g., via HDF5) one block at a time.
*   **Biobank-Scale GWAS:** Modern biobanks (e.g., UK Biobank) contain hundreds of thousands of genomes. Mixed Linear Models (MLMs) require GRMs to correct for population structure and cryptic relatedness. This algorithm provides a highly accurate approximation of population structure without the exponential computational tax.

---

## 3. Strategies for Deep Optimization

To achieve millisecond-level block computations, the algorithm must be optimized heavily at the software and hardware levels.

### 3.1 Hardware-Level: Bit-Packing & Population Counts (POPCOUNT)
Genomic SNP data is inherently discrete, typically restricted to four states: Homozygous Reference (0), Heterozygous (1), Homozygous Alternate (2), and Missing. 
*   **Compression:** Instead of storing each SNP as a 64-bit float, pack them into **2-bit integers**. A single 64-bit CPU register can hold 32 SNPs simultaneously.
*   **Execution:** Instead of floating-point arithmetic (multiplication), distance is calculated using bitwise **XOR (`^`)** to find mismatches, followed by hardware **POPCOUNT** to tally the differences. This yields a massive ~30x speedup over float math.

### 3.2 Threading & Concurrency: OpenMP & SIMD
Matrix block assemblies are mutually exclusive; no two clusters write to the same memory block simultaneously.
*   **OpenMP (Dynamic Scheduling):** Because cluster sizes vary naturally during iterative refinement, using `#pragma omp parallel for schedule(dynamic)` ensures that idle CPU cores instantly pull the next available sub-matrix block from the queue, maximizing CPU utilization.
*   **SIMD Vectorization:** Wrapping inner loops with `#pragma omp simd` forces modern processors (using AVX-256 or AVX-512 instruction sets) to compute multiple mathematical operations within a single clock cycle.

### 3.3 Memory Management: Zero-Copy Interfaces
When operating across languages (e.g., calling C++ from Python via **Pybind11** or R via **Rcpp**):
*   Avoid data duplication. Use memory buffers (`py::buffer_info`) to pass the raw memory pointer of the dataset directly to the C++ engine.
*   Bypass high-level language constraints (like Python's Global Interpreter Lock - GIL) to allow the embedded C++ runtime to utilize native multithreading.

----------
### Alternative Optimizations 

Because our data is restricted to three values (e.g., $1, 0, -1$), we have massive opportunities for hardware optimization during the similarity calculations:

**1. Bit-Packing (Hamming Distance)**
If we map your values to integers, we can pack them into 8-bit or 16-bit integers. Even better, if you represent them in binary, we can compute similarities using bitwise `XOR` and `POPCOUNT` operations. CPUs can process these instructions at blistering speeds compared to standard floating-point math.

**2. Matrix Multiplication over Loops**
Never use `for` loops to calculate the similarities. The dot product of two matrices mathematically represents unnormalized cosine similarity (or covariance). If your data matrix is $X$ (size $N \times M$), the similarity matrix is simply $X \cdot X^T$. You can use highly optimized BLAS libraries (like OpenBLAS or Intel MKL) to multiply the block matrices in seconds.

**3. GPU Acceleration**
Because matrix multiplication of ternary data is mathematically uniform, it is the perfect workload for a GPU. Using a library like CuPy in Python, you can calculate a $1,000 \times 1,000$ similarity block across $300,000$ variables in milliseconds.