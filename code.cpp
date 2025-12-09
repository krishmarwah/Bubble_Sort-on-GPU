// bubblesort_gpu.cu
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t err = call;                                                  \
        if (err != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err));                \
            exit(EXIT_FAILURE);                                                  \
        }                                                                        \
    } while (0)

// Odd-Even Transposition Sort (parallel bubble-sort-like) on GPU
__global__ void oddEvenSortKernel(int *data, int n) {
    // We use a single block; each thread is responsible for a pair.
    int tid = threadIdx.x;

    // Number of possible pairs per phase is ceil(n/2)
    // So we launch blockDim.x >= ceil(n/2)
    for (int phase = 0; phase < n; ++phase) {
        // If phase is even: compare (0,1), (2,3), ...
        // If phase is odd : compare (1,2), (3,4), ...
        int start = phase & 1;        // 0 for even phase, 1 for odd
        int i = 2 * tid + start;      // starting index for this thread

        if (i + 1 < n) {
            int a = data[i];
            int b = data[i + 1];
            if (a > b) {
                data[i]     = b;
                data[i + 1] = a;
            }
        }

        __syncthreads(); // make sure all comparisons for this phase are done
    }
}

int main(int argc, char **argv) {
    int n = 16; // default size
    if (argc > 1) {
        n = std::atoi(argv[1]);
        if (n <= 0) {
            fprintf(stderr, "Invalid n\n");
            return EXIT_FAILURE;
        }
    }

    if (n > 2048) {
        fprintf(stderr, "For this simple demo, please use n <= 2048.\n");
        return EXIT_FAILURE;
    }

    size_t bytes = n * sizeof(int);

    // Allocate host memory
    int *h_data = (int*)malloc(bytes);
    if (!h_data) {
        fprintf(stderr, "Host malloc failed\n");
        return EXIT_FAILURE;
    }

    // Initialize array with random numbers
    printf("Unsorted array:\n");
    for (int i = 0; i < n; ++i) {
        h_data[i] = rand() % 100;
        printf("%d ", h_data[i]);
    }
    printf("\n");

    // Allocate device memory
    int *d_data = nullptr;
    CUDA_CHECK(cudaMalloc(&d_data, bytes));

    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));

    // Launch kernel
    int threads = (n + 1) / 2; // ceil(n/2)
    dim3 block(threads);
    dim3 grid(1);

    oddEvenSortKernel<<<grid, block>>>(d_data, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy back to host
    CUDA_CHECK(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost));

    // Print sorted result
    printf("Sorted array:\n");
    for (int i = 0; i < n; ++i) {
        printf("%d ", h_data[i]);
    }
    printf("\n");

    // Clean up
    CUDA_CHECK(cudaFree(d_data));
    free(h_data);

    return 0;
}
