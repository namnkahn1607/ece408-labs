#include <cassert>

#include "common/check.cuh"
#include "kernel.cuh"

namespace {

constexpr int kTileWidth = 16;

// Compute C = A * B.
__global__ void MatrixMultiply(float* A, float* B, float* C, int numARows, int numAColumns,
                               int numBRows, int numBColumns, int numCRows, int numCColumns) {
    //@@ Insert code to implement matrix multiplication here
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < numCRows && j < numCColumns) {
        float sum = 0.0f;
        for (int k = 0; k < numAColumns; ++k) {
            sum += A[i * numAColumns + k] * B[k * numBColumns + j];
        }
        C[i * numCColumns + j] = sum;
    }
}

// Counts the number of tiles needed to cover a dimension side using predifined `kTileWidth`.
unsigned int CountTile(int dimension) {
    return static_cast<unsigned int>((dimension + kTileWidth - 1) / kTileWidth);
}

} // namespace

void Sol2(float* A, float* B, float* C, int numARows, int numAColumns, int numBRows,
          int numBColumns, int numCRows, int numCColumns) {
    dim3 dim_grid{CountTile(numBColumns), CountTile(numARows), 1};
    dim3 dim_block{kTileWidth, kTileWidth, 1};
    MatrixMultiply<<<dim_grid, dim_block>>>(A, B, C, numARows, numAColumns, numBRows, numBColumns,
                                            numCRows, numCColumns);
    CUDA_CHECK_LAUNCH();
}
