
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <omp.h>
#include <vector>
#include <random>
#include <algorithm>
#include <iostream>

namespace py = pybind11;

py::dict run_landmark_clustering_parallel(py::array_t<double, py::array::c_style | py::array::forcecast> X_in, int K, int L, int max_iter, int threads) {

    // =========================================================================
    // STEP A: ALLOCATE PYTHON MEMORY (MUST BE DONE WHILE HOLDING THE GIL)
    // =========================================================================

    py::buffer_info bufX = X_in.request();
    if (bufX.ndim != 2) throw std::runtime_error("Input must be a 2D matrix");

    int N = bufX.shape[0];
    int M = bufX.shape[1];
    const double* X = static_cast<const double*>(bufX.ptr);

    // Allocate output arrays natively in Python space
    py::array_t<double> approx_sim_arr({N, N});
    double* approx_sim = static_cast<double*>(approx_sim_arr.request().ptr);

    py::array_t<int> assignments_arr(N);
    int* assignments_ptr = static_cast<int*>(assignments_arr.request().ptr);

    // =========================================================================
    // STEP B: RELEASE GIL AND DO HEAVY C++ MULTITHREADING
    // =========================================================================
    {
        // The GIL is released only within this strict block
        py::gil_scoped_release release;
        omp_set_num_threads(threads);

        // 1. Randomly initialize cluster assignments (0 to K-1)
        std::vector<int> assignments(N);
        std::mt19937 gen(42); 
        std::uniform_int_distribution<> dist(0, K - 1);
        for(int i = 0; i < N; i++) assignments[i] = dist(gen);
        std::vector<int> new_assignments(N);

        // 2. Iterative Landmark refinement
        for (int iter = 0; iter < max_iter; iter++) {
            std::vector<int> landmarks;
            std::vector<int> landmark_clusters;

            // Sample L landmarks from each cluster
            for (int k = 0; k < K; k++) {
                std::vector<int> cluster_idx;
                for (int i = 0; i < N; i++) {
                    if (assignments[i] == k) cluster_idx.push_back(i);
                }
                if (!cluster_idx.empty()) {
                    std::shuffle(cluster_idx.begin(), cluster_idx.end(), gen);
                    int num_take = std::min((int)cluster_idx.size(), L);
                    for (int i = 0; i < num_take; i++) {
                        landmarks.push_back(cluster_idx[i]);
                        landmark_clusters.push_back(k);
                    }
                }
            }

            int num_landmarks = landmarks.size();
            std::vector<double> sim_to_landmarks(N * num_landmarks, 0.0);

            // Compute exact similarity of all samples to all landmarks
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                for (int l = 0; l < num_landmarks; l++) {
                    int l_idx = landmarks[l];
                    double sum = 0.0;

                    #pragma omp simd
                    for (int j = 0; j < M; j++) {
                        sum += X[i * M + j] * X[l_idx * M + j];
                    }
                    sim_to_landmarks[i * num_landmarks + l] = sum;
                }
            }

            // Reassign samples to the cluster of their most similar landmark
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                double max_sim = -1.0;
                int best_k = assignments[i];
                for (int l = 0; l < num_landmarks; l++) {
                    double sim = sim_to_landmarks[i * num_landmarks + l];
                    if (sim > max_sim) {
                        max_sim = sim;
                        best_k = landmark_clusters[l];
                    }
                }
                new_assignments[i] = best_k;
            }
            assignments = new_assignments;
        }

        // 3. Construct the approximated similarity matrix
        std::vector<double> cluster_means(K * M, 0.0);
        std::vector<int> cluster_counts(K, 0);

        for(int i = 0; i < N; i++) {
            int k = assignments[i];
            cluster_counts[k]++;
            for(int j = 0; j < M; j++) {
                cluster_means[k * M + j] += X[i * M + j];
            }
        }

        for(int k = 0; k < K; k++) {
            if(cluster_counts[k] > 0) {
                for(int j = 0; j < M; j++) {
                    cluster_means[k * M + j] /= cluster_counts[k];
                }
            }
        }

        std::vector<double> between_sim(K * K, 0.0);
        for(int k1 = 0; k1 < K; k1++) {
            for(int k2 = 0; k2 < K; k2++) {
                double sum = 0.0;
                for(int j = 0; j < M; j++) {
                    sum += cluster_means[k1 * M + j] * cluster_means[k2 * M + j];
                }
                between_sim[k1 * K + k2] = sum;
            }
        }

        // Populate the final matrix blocks IN PARALLEL
        #pragma omp parallel for schedule(dynamic)
        for (int k1 = 0; k1 < K; k1++) {
            std::vector<int> idx1;
            for (int i = 0; i < N; i++) if (assignments[i] == k1) idx1.push_back(i);
            if (idx1.empty()) continue;

            for (int k2 = 0; k2 < K; k2++) {
                std::vector<int> idx2;
                for (int i = 0; i < N; i++) if (assignments[i] == k2) idx2.push_back(i);
                if (idx2.empty()) continue;

                if (k1 == k2) {
                    for (size_t a = 0; a < idx1.size(); a++) {
                        for (size_t b = 0; b < idx2.size(); b++) {
                            int iA = idx1[a];
                            int iB = idx2[b];
                            double sum = 0.0;
                            #pragma omp simd
                            for (int j = 0; j < M; j++) sum += X[iA * M + j] * X[iB * M + j];
                            approx_sim[iA * N + iB] = sum; // Write directly to Python Memory
                        }
                    }
                } else {
                    double val = between_sim[k1 * K + k2];
                    for (size_t a = 0; a < idx1.size(); a++) {
                        for (size_t b = 0; b < idx2.size(); b++) {
                            approx_sim[idx1[a] * N + idx2[b]] = val; // Write directly to Python Memory
                        }
                    }
                }
            }
        }

        // Copy final assignments to Python array
        for(int i = 0; i < N; i++) assignments_ptr[i] = assignments[i];

    } // <-- GIL is automatically and safely re-acquired here

    // =========================================================================
    // STEP C: RETURN DATA TO PYTHON (GIL IS HELD)
    // =========================================================================
    py::dict results;
    results["assignments"] = assignments_arr;
    results["approx_matrix"] = approx_sim_arr;
    return results;
}

PYBIND11_MODULE(landmark_core_fb03c6, m) {
    m.def("run_landmark_clustering_parallel", &run_landmark_clustering_parallel, "Parallel landmark clustering");
}
