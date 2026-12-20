// MP 2
#include <cstdlib>
#include <wb.h>

#include "common/check.cuh"
#include "kernel.cuh"

int main(int argc, char** argv) {
    wbArg_t args;
    float*  hostA; // The A matrix
    float*  hostB; // The B matrix
    float*  hostC; // The output C matrix
    float*  deviceA;
    float*  deviceB;
    float*  deviceC;
    int     numARows, numAColumns;
    int     numBRows, numBColumns;
    int     numCRows, numCColumns;

    args = wbArg_read(argc, argv);

    wbTime_start(Generic, "Importing data and creating memory on host");
    hostA = (float*)wbImport(wbArg_getInputFile(args, 0), &numARows, &numAColumns);
    hostB = (float*)wbImport(wbArg_getInputFile(args, 1), &numBRows, &numBColumns);

    auto sizeA = numARows * numAColumns * sizeof(float);
    auto sizeB = numBRows * numBColumns * sizeof(float);

    //@@ Set numCRows and numCColumns
    numCRows    = numARows;
    numCColumns = numBColumns;
    auto sizeC  = numCRows * numCColumns * sizeof(float);
    //@@ Allocate the hostC matrix
    hostC = (float*)std::malloc(sizeC);
    wbTime_stop(Generic, "Importing data and creating memory on host");

    wbLog(TRACE, "The dimensions of A are ", numARows, " x ", numAColumns);
    wbLog(TRACE, "The dimensions of B are ", numBRows, " x ", numBColumns);

    wbTime_start(GPU, "Allocating GPU memory.");
    //@@ Allocate GPU memory here
    CUDA_CHECK(cudaMalloc(&deviceA, sizeA));
    CUDA_CHECK(cudaMalloc(&deviceB, sizeB));
    CUDA_CHECK(cudaMalloc(&deviceC, sizeC));
    wbTime_stop(GPU, "Allocating GPU memory.");

    wbTime_start(GPU, "Copying input memory to the GPU.");
    //@@ Copy memory to the GPU here
    CUDA_CHECK(cudaMemcpy(deviceA, hostA, sizeA, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(deviceB, hostB, sizeB, cudaMemcpyHostToDevice));
    wbTime_stop(GPU, "Copying input memory to the GPU.");

    //@@ Initialize the grid and block dimensions here

    wbTime_start(Compute, "Performing CUDA computation");
    //@@ Launch the GPU Kernel here
    Sol2(deviceA, deviceB, deviceC, numARows, numAColumns, numBRows, numBColumns, numCRows,
         numCColumns);
    cudaDeviceSynchronize();
    wbTime_stop(Compute, "Performing CUDA computation");

    wbTime_start(Copy, "Copying output memory to the CPU");
    //@@ Copy the GPU memory back to the CPU here
    CUDA_CHECK(cudaMemcpy(hostC, deviceC, sizeC, cudaMemcpyDeviceToHost));
    wbTime_stop(Copy, "Copying output memory to the CPU");

    wbTime_start(GPU, "Freeing GPU Memory");
    //@@ Free the GPU memory here
    cudaFree(deviceA);
    cudaFree(deviceB);
    cudaFree(deviceC);
    wbTime_stop(GPU, "Freeing GPU Memory");

    wbSolution(args, hostC, numCRows, numCColumns);

    std::free(hostA);
    std::free(hostB);
    std::free(hostC);

    return 0;
}
