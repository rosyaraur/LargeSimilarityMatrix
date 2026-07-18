# 1. Load required libraries
if (!requireNamespace("Rcpp", quietly = TRUE)) install.packages("Rcpp")
if (!requireNamespace("RcppArmadillo", quietly = TRUE)) install.packages("RcppArmadillo")

library(Rcpp)
library(RcppArmadillo)

# 2. Compile the C++ Landmark-Clustering Algorithm
sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>

using namespace Rcpp;
using namespace arma;

// [[Rcpp::export]]
List run_landmark_clustering(const arma::mat& X, int K, int L, int max_iter) {
    int N = X.n_rows;
    int M = X.n_cols;
    
    // 1. Randomly initialize cluster assignments (0 to K-1)
    arma::uvec assignments = arma::randi<arma::uvec>(N, arma::distr_param(0, K - 1));
    
    // 2. Iterative Landmark refinement
    for (int iter = 0; iter < max_iter; iter++) {
        arma::uvec landmarks;
        arma::uvec landmark_clusters;
        
        // Sample L landmarks from each cluster
        for (int k = 0; k < K; k++) {
            arma::uvec cluster_idx = arma::find(assignments == k);
            if (cluster_idx.n_elem > 0) {
                arma::uvec sampled = arma::shuffle(cluster_idx);
                int num_to_take = std::min((int)sampled.n_elem, L);
                arma::uvec picked = sampled.head(num_to_take);
                
                landmarks = arma::join_cols(landmarks, picked);
                landmark_clusters = arma::join_cols(landmark_clusters, arma::uvec(num_to_take, arma::fill::value(k)));
            }
        }
        
        // Compute exact similarity of all samples to all landmarks (N x (K*L))
        arma::mat X_landmarks = X.rows(landmarks);
        arma::mat sim_to_landmarks = X * X_landmarks.t(); 
        
        // Reassign samples to the cluster of their most similar landmark
        arma::uvec new_assignments(N);
        for (int i = 0; i < N; i++) {
            arma::uword best_idx = sim_to_landmarks.row(i).index_max();
            new_assignments(i) = landmark_clusters(best_idx);
        }
        assignments = new_assignments;
    }
    
    // 3. Construct the approximated similarity matrix
    arma::mat approx_sim(N, N, arma::fill::zeros);
    
    // Calculate cluster centroids for between-cluster approximations
    arma::mat cluster_means(K, M, arma::fill::zeros);
    for(int k = 0; k < K; k++) {
        arma::uvec idx = arma::find(assignments == k);
        if(idx.n_elem > 0) {
            cluster_means.row(k) = arma::mean(X.rows(idx), 0);
        }
    }
    arma::mat between_cluster_sim = cluster_means * cluster_means.t();
    
    // Populate the matrix
    for (int k1 = 0; k1 < K; k1++) {
        arma::uvec idx1 = arma::find(assignments == k1);
        if (idx1.n_elem == 0) continue;
        
        for (int k2 = 0; k2 < K; k2++) {
            arma::uvec idx2 = arma::find(assignments == k2);
            if (idx2.n_elem == 0) continue;
            
            if (k1 == k2) {
                // Exact calculation within the cluster
                arma::mat X_sub = X.rows(idx1);
                approx_sim.submat(idx1, idx1) = X_sub * X_sub.t();
            } else {
                // Approximated calculation between clusters
                approx_sim.submat(idx1, idx2).fill(between_cluster_sim(k1, k2));
            }
        }
    }
    
    return List::create(Named("assignments") = assignments,
                        Named("approx_matrix") = approx_sim);
}
')

# 3. Simulate Toy Dataset (5K samples, 10K markers)
set.seed(42)
N <- 5000
M <- 10000

message("Simulating ", N, " samples and ", M, " markers...")
# Simulating allele dosages (0, 1, 2) using binomial distribution
X <- matrix(rbinom(N * M, 2, 0.2), nrow = N, ncol = M)

# 4. Run exact "Single" Approach
message("Running Exact (Single) calculation...")
exact_time <- system.time({
  # standard unnormalized covariance/similarity
  exact_matrix <- X %*% t(X) 
})

# 5. Run approximation "Shotgun" Approach
K <- 50       # Number of clusters
L <- 5        # Landmarks per cluster
max_iter <- 5 # Number of iterations to stabilize clusters

message("Running Approximated (Shotgun) calculation in C++...")
shotgun_time <- system.time({
  shotgun_result <- run_landmark_clustering(X, K, L, max_iter)
  approx_matrix <- shotgun_result$approx_matrix
})

# 6. Compare Results
message("\n--- PERFORMANCE ---")
message(sprintf("Exact Time:   %.3f seconds", exact_time["elapsed"]))
message(sprintf("Shotgun Time: %.3f seconds", shotgun_time["elapsed"]))
message(sprintf("Speedup:      %.2fx faster", exact_time["elapsed"] / shotgun_time["elapsed"]))

message("\n--- ACCURACY ---")
# Mean Squared Error between the exact and approximated matrices
mse <- mean((exact_matrix - approx_matrix)^2)
mean_val <- mean(exact_matrix)
message(sprintf("Mean matrix value: %.2f", mean_val))
message(sprintf("Mean Squared Error: %.2f", mse))
message(sprintf("Error Relative to Mean: %.2f%%", (sqrt(mse)/mean_val)*100))

# The Parallelized Rcpp Implementation
# 1. Load required libraries
if (!requireNamespace("Rcpp", quietly = TRUE)) install.packages("Rcpp")
if (!requireNamespace("RcppArmadillo", quietly = TRUE)) install.packages("RcppArmadillo")

library(Rcpp)
library(RcppArmadillo)

# 2. Compile the Parallel C++ Algorithm
sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(openmp)]]
#include <RcppArmadillo.h>
#include <omp.h>

using namespace Rcpp;
using namespace arma;

// [[Rcpp::export]]
List run_landmark_clustering_parallel(const arma::mat& X, int K, int L, int max_iter, int threads) {
    // Set the number of threads for OpenMP
    omp_set_num_threads(threads);
    
    int N = X.n_rows;
    int M = X.n_cols;
    
    // 1. Randomly initialize cluster assignments
    arma::uvec assignments = arma::randi<arma::uvec>(N, arma::distr_param(0, K - 1));
    
    // 2. Iterative Landmark refinement
    for (int iter = 0; iter < max_iter; iter++) {
        arma::uvec landmarks;
        arma::uvec landmark_clusters;
        
        // Sample L landmarks from each cluster
        for (int k = 0; k < K; k++) {
            arma::uvec cluster_idx = arma::find(assignments == k);
            if (cluster_idx.n_elem > 0) {
                arma::uvec sampled = arma::shuffle(cluster_idx);
                int num_to_take = std::min((int)sampled.n_elem, L);
                arma::uvec picked = sampled.head(num_to_take);
                
                landmarks = arma::join_cols(landmarks, picked);
                landmark_clusters = arma::join_cols(landmark_clusters, arma::uvec(num_to_take, arma::fill::value(k)));
            }
        }
        
        // Compute exact similarity of all samples to all landmarks
        arma::mat X_landmarks = X.rows(landmarks);
        arma::mat sim_to_landmarks = X * X_landmarks.t(); 
        
        // Reassign samples in parallel
        arma::uvec new_assignments(N);
        
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            arma::uword best_idx = sim_to_landmarks.row(i).index_max();
            new_assignments(i) = landmark_clusters(best_idx);
        }
        assignments = new_assignments;
    }
    
    // 3. Construct the approximated similarity matrix
    arma::mat approx_sim(N, N, arma::fill::zeros);
    
    // Calculate cluster centroids
    arma::mat cluster_means(K, M, arma::fill::zeros);
    for(int k = 0; k < K; k++) {
        arma::uvec idx = arma::find(assignments == k);
        if(idx.n_elem > 0) {
            cluster_means.row(k) = arma::mean(X.rows(idx), 0);
        }
    }
    arma::mat between_cluster_sim = cluster_means * cluster_means.t();
    
    // Populate the matrix blocks IN PARALLEL
    // schedule(dynamic) is used because cluster sizes may vary, balancing the CPU load
    #pragma omp parallel for schedule(dynamic)
    for (int k1 = 0; k1 < K; k1++) {
        arma::uvec idx1 = arma::find(assignments == k1);
        if (idx1.n_elem == 0) continue;
        
        for (int k2 = 0; k2 < K; k2++) {
            arma::uvec idx2 = arma::find(assignments == k2);
            if (idx2.n_elem == 0) continue;
            
            if (k1 == k2) {
                // Exact calculation within the cluster
                arma::mat X_sub = X.rows(idx1);
                // Writing to disjoint submatrices is thread-safe
                approx_sim.submat(idx1, idx1) = X_sub * X_sub.t();
            } else {
                // Approximated calculation between clusters
                approx_sim.submat(idx1, idx2).fill(between_cluster_sim(k1, k2));
            }
        }
    }
    
    return List::create(Named("assignments") = assignments,
                        Named("approx_matrix") = approx_sim);
}
')

# 3. Simulate Toy Dataset (5K samples, 10K markers)
set.seed(42)
N <- 5000
M <- 10000

message("Simulating ", N, " samples and ", M, " markers...")
X <- matrix(rbinom(N * M, 2, 0.2), nrow = N, ncol = M)

# 4. Run exact "Single" Approach for baseline
message("Running Exact calculation...")
exact_time <- system.time({
  exact_matrix <- X %*% t(X) 
})

# 5. Run the Parallel Approximated Approach
K <- 50
L <- 5
max_iter <- 5
num_cores <- 4 # Adjust this based on your machine (e.g., 8 or 16 for a server)

message(sprintf("Running Parallel Approximated calculation on %d threads...", num_cores))
shotgun_time <- system.time({
  shotgun_result <- run_landmark_clustering_parallel(X, K, L, max_iter, threads = num_cores)
  approx_matrix <- shotgun_result$approx_matrix
})

# 6. Compare Results
message("\n--- PERFORMANCE ---")
message(sprintf("Exact Time:   %.3f seconds", exact_time["elapsed"]))
message(sprintf("Parallel Time: %.3f seconds", shotgun_time["elapsed"]))
message(sprintf("Speedup:      %.2fx faster", exact_time["elapsed"] / shotgun_time["elapsed"]))

