# Bubble_Sort-on-GPU

Here’s a simple CUDA GPU Bubble Sort / Odd-Even Sort implementation you can compile with nvcc.
(It runs all passes inside a single kernel using one block.)

This version assumes n <= 2048 (since we use one block and threads = ceil(n/2)).

# To run

nvcc bubblesort_gpu.cu -o bubblesort_gpu
./bubblesort_gpu 16    # or any n <= 2048
