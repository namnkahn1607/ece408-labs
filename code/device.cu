#include <cuda_runtime.h>

#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "common/check.cuh"

namespace {

int GetAttr(int dev, cudaDeviceAttr attr) {
    int value = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, dev));
    return value;
}

bool TryGetAttr(int dev, cudaDeviceAttr attr, int& out) {
    const cudaError_t err = cudaDeviceGetAttribute(&out, attr, dev);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
        cudaGetLastError();
        return false;
    }
    std::fprintf(stderr, "cudaDeviceGetAttribute(%d) failed on device %d: %s\n",
                 static_cast<int>(attr), dev, cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
}

bool TryGetLimit(cudaLimit limit, std::size_t& out) {
    const cudaError_t err = cudaDeviceGetLimit(&out, limit);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorInvalidValue || err == cudaErrorUnsupportedLimit ||
        err == cudaErrorNotSupported) {
        cudaGetLastError();
        return false;
    }
    std::fprintf(stderr, "cudaDeviceGetLimit(%d) failed: %s\n", static_cast<int>(limit),
                 cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
}

std::string FormatBytes(std::size_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char             buf[96];
    const double     b = static_cast<double>(bytes);
    if (b >= kGiB) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB (%zu B)", b / kGiB, bytes);
    } else if (b >= kMiB) {
        std::snprintf(buf, sizeof(buf), "%.2f MiB (%zu B)", b / kMiB, bytes);
    } else if (b >= kKiB) {
        std::snprintf(buf, sizeof(buf), "%.2f KiB (%zu B)", b / kKiB, bytes);
    } else {
        std::snprintf(buf, sizeof(buf), "%zu B", bytes);
    }
    return std::string{buf};
}

std::string FormatCudaVersion(int version) {
    const int major = version / 1000;
    const int minor = (version % 1000) / 10;
    char      buf[32];
    std::snprintf(buf, sizeof(buf), "%d.%d (%d)", major, minor, version);
    return std::string{buf};
}

std::string FormatUuid(const cudaUUID_t& uuid) {
    char        buf[64];
    const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
    std::snprintf(buf, sizeof(buf),
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0],
                  b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
                  b[14], b[15]);
    return std::string{buf};
}

const char* YesNo(int flag) { return flag ? "Yes" : "No"; }

const char* ArchName(int major, int minor) {
    switch (major) {
    case 3: return "Kepler";
    case 5: return "Maxwell";
    case 6: return "Pascal";
    case 7: return (minor == 5) ? "Turing" : "Volta";
    case 8: return (minor == 9) ? "Ada Lovelace" : "Ampere";
    case 9: return "Hopper";
    case 10:
    case 12: return "Blackwell";
    default: return "Unknown";
    }
}

int Fp32CoresPerSm(int major, int minor) {
    switch (major) {
    case 3: return 192;
    case 5: return 128;
    case 6: return (minor == 0) ? 64 : 128;
    case 7: return 64;
    case 8: return (minor == 0) ? 64 : 128;
    case 9: return 128;
    case 10:
    case 12: return 128;
    default: return 0;
    }
}

const char* ComputeModeName(int mode) {
    switch (mode) {
    case cudaComputeModeDefault: return "Default (multi-thread)";
    case cudaComputeModeExclusive: return "Exclusive thread (deprecated)";
    case cudaComputeModeProhibited: return "Prohibited";
    case cudaComputeModeExclusiveProcess: return "Exclusive process";
    default: return "Unknown";
    }
}

const char* NumaConfigName(int cfg) {
    switch (cfg) {
    case cudaDeviceNumaConfigNone: return "None (not a NUMA node)";
    case cudaDeviceNumaConfigNumaNode: return "NUMA node";
    default: return "Unknown";
    }
}

const char* RdmaOrderingName(int ordering) {
    switch (ordering) {
    case cudaGPUDirectRDMAWritesOrderingNone: return "None";
    case cudaGPUDirectRDMAWritesOrderingOwner: return "Owner";
    case cudaGPUDirectRDMAWritesOrderingAllDevices: return "AllDevices";
    default: return "Unknown";
    }
}

std::string FormatRdmaFlushOptions(unsigned int mask) {
    if (mask == 0) return "None (0x0)";
    std::string out;
    if (mask & cudaFlushGPUDirectRDMAWritesOptionHost) out += "Host";
    if (mask & cudaFlushGPUDirectRDMAWritesOptionMemOps) {
        if (!out.empty()) out += " | ";
        out += "MemOps";
    }
    const unsigned int known =
        cudaFlushGPUDirectRDMAWritesOptionHost | cudaFlushGPUDirectRDMAWritesOptionMemOps;
    if (mask & ~known) {
        if (!out.empty()) out += " | ";
        char buf[24];
        std::snprintf(buf, sizeof(buf), "0x%x", mask & ~known);
        out += buf;
    }
    return out;
}

std::string FormatMemPoolHandles(unsigned int mask) {
    if (mask == cudaMemHandleTypeNone) return "None (0x0)";
    struct Entry {
        unsigned int bit;
        const char*  name;
    };
    constexpr Entry kEntries[] = {
        {cudaMemHandleTypePosixFileDescriptor, "PosixFD"},
        {cudaMemHandleTypeWin32, "Win32"},
        {cudaMemHandleTypeWin32Kmt, "Win32Kmt"},
        {cudaMemHandleTypeFabric, "Fabric"},
    };
    std::string  out;
    unsigned int known = 0;
    for (const auto& e : kEntries) {
        known |= e.bit;
        if (mask & e.bit) {
            if (!out.empty()) out += " | ";
            out += e.name;
        }
    }
    if (mask & ~known) {
        if (!out.empty()) out += " | ";
        char buf[24];
        std::snprintf(buf, sizeof(buf), "0x%x", mask & ~known);
        out += buf;
    }
    return out;
}

void PrintSection(const char* title) { std::printf("\n[%s]\n", title); }

void PrintKey(const char* key) { std::printf("  %-40s : ", key); }

void PrintStr(const char* key, const char* value) {
    PrintKey(key);
    std::printf("%s\n", value);
}

void PrintStr(const char* key, const std::string& value) { PrintStr(key, value.c_str()); }

void PrintInt(const char* key, int value, const char* unit = nullptr) {
    PrintKey(key);
    if (unit != nullptr) {
        std::printf("%d %s\n", value, unit);
    } else {
        std::printf("%d\n", value);
    }
}

void PrintBytes(const char* key, std::size_t bytes) { PrintStr(key, FormatBytes(bytes)); }

void PrintDim2(const char* key, int x, int y) {
    PrintKey(key);
    std::printf("%d x %d\n", x, y);
}

void PrintDim3(const char* key, int x, int y, int z) {
    PrintKey(key);
    std::printf("%d x %d x %d\n", x, y, z);
}

void PrintLimitRow(const char* key, cudaLimit limit, bool is_bytes) {
    std::size_t val = 0;
    if (!TryGetLimit(limit, val)) {
        PrintStr(key, "N/A (unsupported)");
        return;
    }
    if (is_bytes) {
        PrintBytes(key, val);
    } else {
        PrintKey(key);
        std::printf("%zu\n", val);
    }
}

void PrintDeviceSpecs(int dev) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

    const int clock_khz      = GetAttr(dev, cudaDevAttrClockRate);
    const int mem_clock_khz  = GetAttr(dev, cudaDevAttrMemoryClockRate);
    const int compute_mode   = GetAttr(dev, cudaDevAttrComputeMode);
    const int exec_timeout   = GetAttr(dev, cudaDevAttrKernelExecTimeout);
    const int sp_dp_ratio    = GetAttr(dev, cudaDevAttrSingleToDoublePrecisionPerfRatio);
    const int max_tex1d_lin  = GetAttr(dev, cudaDevAttrMaxTexture1DLinearWidth);
    const int can_flush_rdma = GetAttr(dev, cudaDevAttrCanFlushRemoteWrites);

    std::printf(
        "================================================================================\n");
    std::printf("Device %d: %s\n", dev, p.name);
    std::printf(
        "================================================================================\n");

    // 1. Identification & Topology
    PrintSection("1. Identification & Topology");
    PrintInt("Device Index", dev);
    PrintStr("Name", p.name);
    PrintStr("UUID", FormatUuid(p.uuid));
    {
        char cc_buf[64];
        std::snprintf(cc_buf, sizeof(cc_buf), "%d.%d (sm_%d%d, %s)", p.major, p.minor, p.major,
                      p.minor, ArchName(p.major, p.minor));
        PrintStr("Compute Capability", cc_buf);
    }
    PrintStr("Device Type", p.integrated ? "Integrated (shares host memory)" : "Discrete");
    PrintStr("TCC Driver", YesNo(p.tccDriver));
    if (p.isMultiGpuBoard) {
        char mgpu[64];
        std::snprintf(mgpu, sizeof(mgpu), "Yes (board group ID %d)", p.multiGpuBoardGroupID);
        PrintStr("Multi-GPU Board", mgpu);
    } else {
        PrintStr("Multi-GPU Board", "No");
    }
    {
        char bdf[32];
        std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID,
                      p.pciDeviceID);
        PrintStr("PCI Bus ID (domain:bus:dev)", bdf);
    }
    int pci_dev_id = 0;
    if (TryGetAttr(dev, cudaDevAttrGpuPciDeviceId, pci_dev_id)) {
        const unsigned int raw    = static_cast<unsigned int>(pci_dev_id);
        const unsigned int vendor = raw & 0xFFFFu;
        const unsigned int dev_id = (raw >> 16) & 0xFFFFu;
        char               buf[48];
        std::snprintf(buf, sizeof(buf), "0x%04x : 0x%04x", vendor, dev_id);
        PrintStr("PCI Vendor : Device ID", buf);
    }
    int pci_subsys_id = 0;
    if (TryGetAttr(dev, cudaDevAttrGpuPciSubsystemId, pci_subsys_id)) {
        const unsigned int raw        = static_cast<unsigned int>(pci_subsys_id);
        const unsigned int sub_vendor = raw & 0xFFFFu;
        const unsigned int sub_dev    = (raw >> 16) & 0xFFFFu;
        char               buf[48];
        std::snprintf(buf, sizeof(buf), "0x%04x : 0x%04x", sub_vendor, sub_dev);
        PrintStr("PCI Subsystem Vendor : ID", buf);
    }
    int numa_cfg = 0;
    if (TryGetAttr(dev, cudaDevAttrNumaConfig, numa_cfg)) {
        PrintStr("NUMA Configuration", NumaConfigName(numa_cfg));
    }
    int numa_id = 0;
    if (TryGetAttr(dev, cudaDevAttrNumaId, numa_id)) {
        PrintInt("GPU NUMA Node ID", numa_id);
    }
    int host_numa_id = 0;
    if (TryGetAttr(dev, cudaDevAttrHostNumaId, host_numa_id)) {
        PrintInt("Closest Host NUMA Node ID", host_numa_id);
    }
    PrintStr("Compute Mode", ComputeModeName(compute_mode));
    PrintStr("Kernel Exec Timeout Enabled", YesNo(exec_timeout));
    int mps_enabled = 0;
    if (TryGetAttr(dev, cudaDevAttrMpsEnabled, mps_enabled)) {
        PrintStr("MPS Enabled", YesNo(mps_enabled));
    }

    // 2. Compute & Occupancy Resources
    PrintSection("2. Compute & Occupancy Resources");
    PrintInt("Streaming Multiprocessors (SMs)", p.multiProcessorCount);
    PrintInt("Warp Size", p.warpSize, "threads");
    const int max_warps_per_sm =
        (p.warpSize > 0) ? (p.maxThreadsPerMultiProcessor / p.warpSize) : 0;
    const int max_threads_gpu = p.multiProcessorCount * p.maxThreadsPerMultiProcessor;
    PrintInt("Max Resident Threads / SM", p.maxThreadsPerMultiProcessor);
    PrintInt("Max Resident Warps / SM", max_warps_per_sm);
    PrintInt("Max Resident Threads / GPU", max_threads_gpu);
    PrintInt("Max Resident Blocks / SM", p.maxBlocksPerMultiProcessor);
    PrintInt("Max Threads / Block", p.maxThreadsPerBlock);
    PrintDim3("Max Block Dimensions", p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
    PrintDim3("Max Grid Dimensions", p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);

    {
        char reg_sm[64];
        std::snprintf(reg_sm, sizeof(reg_sm), "%d (%.1f KiB)", p.regsPerMultiprocessor,
                      static_cast<double>(p.regsPerMultiprocessor) * 4.0 / 1024.0);
        PrintStr("32-bit Registers / SM", reg_sm);
    }
    PrintInt("32-bit Registers / Block", p.regsPerBlock);
    if (p.maxThreadsPerMultiProcessor > 0) {
        PrintInt("Max Regs / Thread (full occupancy)",
                 p.regsPerMultiprocessor / p.maxThreadsPerMultiProcessor);
    }
    PrintBytes("Shared Memory / SM", p.sharedMemPerMultiprocessor);
    PrintBytes("Shared Memory / Block (default)", p.sharedMemPerBlock);
    PrintBytes("Shared Memory / Block (opt-in max)", p.sharedMemPerBlockOptin);
    PrintBytes("Driver-Reserved Shared Mem / Block", p.reservedSharedMemPerBlock);

    {
        char clk[64];
        std::snprintf(clk, sizeof(clk), "%.2f MHz (%.3f GHz)", static_cast<double>(clock_khz) / 1e3,
                      static_cast<double>(clock_khz) / 1e6);
        PrintStr("GPU Boost Clock Rate", clk);
    }
    PrintInt("FP32:FP64 Perf Ratio", sp_dp_ratio);

    const int cores_per_sm     = Fp32CoresPerSm(p.major, p.minor);
    double    peak_fp32_gflops = 0.0;
    if (cores_per_sm > 0) {
        const int total_cores = p.multiProcessorCount * cores_per_sm;
        peak_fp32_gflops =
            static_cast<double>(total_cores) * 2.0 * (static_cast<double>(clock_khz) * 1e-6);
        {
            char cores_buf[64];
            std::snprintf(cores_buf, sizeof(cores_buf), "%d / SM (%d total)", cores_per_sm,
                          total_cores);
            PrintStr("FP32 Cores [arch table]", cores_buf);
        }
        {
            char fp32_buf[64];
            std::snprintf(fp32_buf, sizeof(fp32_buf), "%.2f GFLOPS", peak_fp32_gflops);
            PrintStr("Theoretical Peak FP32 [boost]", fp32_buf);
        }
        if (sp_dp_ratio > 0) {
            char fp64_buf[64];
            std::snprintf(fp64_buf, sizeof(fp64_buf), "%.2f GFLOPS",
                          peak_fp32_gflops / static_cast<double>(sp_dp_ratio));
            PrintStr("Theoretical Peak FP64 [boost]", fp64_buf);
        }
    } else {
        PrintStr("FP32 Cores [arch table]", "Unknown for this Compute Capability");
    }

    // 3. Memory Hierarchy & Roofline Metrics
    PrintSection("3. Memory Hierarchy & Roofline Metrics");
    PrintBytes("Total Global Memory", p.totalGlobalMem);

    const bool can_create_ctx = (compute_mode != cudaComputeModeProhibited);
    if (can_create_ctx) {
        CUDA_CHECK(cudaSetDevice(dev));
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        PrintBytes("Free Global Memory (now)", free_bytes);
        PrintBytes("Used Global Memory (now)", total_bytes - free_bytes);
    } else {
        PrintStr("Free Global Memory (now)", "N/A (compute-prohibited mode)");
    }

    {
        char mclk[64];
        std::snprintf(mclk, sizeof(mclk), "%.2f MHz", static_cast<double>(mem_clock_khz) / 1e3);
        PrintStr("Memory Clock Rate", mclk);
    }
    PrintInt("Memory Bus Width", p.memoryBusWidth, "bits");

    const double peak_bw_gbps =
        2.0 * (static_cast<double>(mem_clock_khz) * 1e3) * (p.memoryBusWidth / 8.0) / 1e9;
    {
        char bw_buf[64];
        std::snprintf(bw_buf, sizeof(bw_buf), "%.2f GB/s", peak_bw_gbps);
        PrintStr("Theoretical Peak DRAM BW [DDR 2x]", bw_buf);
    }
    if (peak_fp32_gflops > 0.0 && peak_bw_gbps > 0.0) {
        char ridge_buf[64];
        std::snprintf(ridge_buf, sizeof(ridge_buf), "%.2f FLOP/byte",
                      peak_fp32_gflops / peak_bw_gbps);
        PrintStr("FP32 Roofline Ridge Point [derived]", ridge_buf);
    }

    PrintBytes("L2 Cache Size", p.l2CacheSize > 0 ? static_cast<std::size_t>(p.l2CacheSize) : 0);
    PrintBytes("Max Persisting L2 Cache Size",
               p.persistingL2CacheMaxSize > 0 ? static_cast<std::size_t>(p.persistingL2CacheMaxSize)
                                              : 0);
    PrintBytes("Max Access Policy Window Size",
               p.accessPolicyMaxWindowSize > 0
                   ? static_cast<std::size_t>(p.accessPolicyMaxWindowSize)
                   : 0);
    PrintStr("Global L1 Cache Supported", YesNo(p.globalL1CacheSupported));
    PrintStr("Local L1 Cache Supported", YesNo(p.localL1CacheSupported));
    PrintBytes("Total Constant Memory", p.totalConstMem);
    PrintStr("ECC Enabled", YesNo(p.ECCEnabled));
    PrintBytes("Max Memory Copy Pitch", p.memPitch);
    PrintBytes("Texture Alignment", p.textureAlignment);
    PrintBytes("Texture Pitch Alignment", p.texturePitchAlignment);
    PrintBytes("Surface Alignment", p.surfaceAlignment);

    // 4. Execution, Concurrency & Streams
    PrintSection("4. Execution, Concurrency & Streams");
    PrintInt("Async Copy Engines", p.asyncEngineCount);
    PrintStr("Concurrent Kernels", YesNo(p.concurrentKernels));
    PrintStr("Stream Priorities Supported", YesNo(p.streamPrioritiesSupported));
    if (p.streamPrioritiesSupported && can_create_ctx) {
        int least_prio = 0, greatest_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        char prio_buf[64];
        std::snprintf(prio_buf, sizeof(prio_buf), "least=%d, greatest=%d", least_prio,
                      greatest_prio);
        PrintStr("Stream Priority Range", prio_buf);
    }
    PrintStr("Compute Preemption Supported", YesNo(p.computePreemptionSupported));
    PrintStr("Cooperative Launch Supported", YesNo(p.cooperativeLaunch));
    PrintStr("Cluster Launch Supported", YesNo(p.clusterLaunch));
    int mem_sync_domains = 0;
    if (TryGetAttr(dev, cudaDevAttrMemSyncDomainCount, mem_sync_domains)) {
        PrintInt("Memory Sync Domain Count", mem_sync_domains);
    }

    // 5. Memory Capabilities, Host Interop & IPC
    PrintSection("5. Memory Capabilities, Host Interop & IPC");
    PrintStr("Unified Addressing (UVA)", YesNo(p.unifiedAddressing));
    PrintStr("Managed Memory Supported", YesNo(p.managedMemory));
    PrintStr("Concurrent Managed Access", YesNo(p.concurrentManagedAccess));
    PrintStr("Direct Managed Mem Access from Host", YesNo(p.directManagedMemAccessFromHost));
    PrintStr("Pageable Memory Access", YesNo(p.pageableMemoryAccess));
    PrintStr("Pageable Access Uses Host Page Tables",
             YesNo(p.pageableMemoryAccessUsesHostPageTables));
    PrintStr("Can Map Host Memory", YesNo(p.canMapHostMemory));
    PrintStr("Host Register Supported", YesNo(p.hostRegisterSupported));
    PrintStr("Host Register Read-Only Supported", YesNo(p.hostRegisterReadOnlySupported));
    PrintStr("Can Use Host Ptr for Registered Mem", YesNo(p.canUseHostPointerForRegisteredMem));
    PrintStr("Host Native Atomics Supported", YesNo(p.hostNativeAtomicSupported));
    PrintStr("Can Flush Remote Writes", YesNo(can_flush_rdma));
    PrintStr("Memory Pools (cudaMallocAsync)", YesNo(p.memoryPoolsSupported));
    PrintStr("MemPool Supported Handle Types",
             FormatMemPoolHandles(p.memoryPoolSupportedHandleTypes));
    PrintStr("IPC Events Supported", YesNo(p.ipcEventSupported));
    PrintStr("Timeline Semaphore Interop Supported", YesNo(p.timelineSemaphoreInteropSupported));
    int host_numa_ipc = 0;
    if (TryGetAttr(dev, cudaDevAttrHostNumaMultinodeIpcSupported, host_numa_ipc)) {
        PrintStr("Host NUMA Multinode IPC Supported", YesNo(host_numa_ipc));
    }
    PrintStr("GPUDirect RDMA Supported", YesNo(p.gpuDirectRDMASupported));
    PrintStr("GPUDirect RDMA Flush Options",
             FormatRdmaFlushOptions(p.gpuDirectRDMAFlushWritesOptions));
    PrintStr("GPUDirect RDMA Writes Ordering", RdmaOrderingName(p.gpuDirectRDMAWritesOrdering));
    PrintStr("Sparse CUDA Arrays Supported", YesNo(p.sparseCudaArraySupported));
    PrintStr("Deferred Mapping CUDA Arrays", YesNo(p.deferredMappingCudaArraySupported));
    PrintStr("Unified Function Pointers", YesNo(p.unifiedFunctionPointers));

    // 6. Texture & Surface Limits
    PrintSection("6. Texture & Surface Limits");
    PrintInt("Max Texture 1D", p.maxTexture1D);
    PrintInt("Max Texture 1D Mipmap", p.maxTexture1DMipmap);
    PrintInt("Max Texture 1D Linear", max_tex1d_lin);
    PrintDim2("Max Texture 1D Layered [w x layers]", p.maxTexture1DLayered[0],
              p.maxTexture1DLayered[1]);
    PrintDim2("Max Texture 2D", p.maxTexture2D[0], p.maxTexture2D[1]);
    PrintDim2("Max Texture 2D Mipmap", p.maxTexture2DMipmap[0], p.maxTexture2DMipmap[1]);
    PrintDim3("Max Texture 2D Linear [w x h x pitch]", p.maxTexture2DLinear[0],
              p.maxTexture2DLinear[1], p.maxTexture2DLinear[2]);
    PrintDim2("Max Texture 2D Gather", p.maxTexture2DGather[0], p.maxTexture2DGather[1]);
    PrintDim3("Max Texture 2D Layered [w x h x layers]", p.maxTexture2DLayered[0],
              p.maxTexture2DLayered[1], p.maxTexture2DLayered[2]);
    PrintDim3("Max Texture 3D", p.maxTexture3D[0], p.maxTexture3D[1], p.maxTexture3D[2]);
    PrintDim3("Max Texture 3D Alt", p.maxTexture3DAlt[0], p.maxTexture3DAlt[1],
              p.maxTexture3DAlt[2]);
    PrintInt("Max Texture Cubemap", p.maxTextureCubemap);
    PrintDim2("Max Texture Cubemap Layered [w x layers]", p.maxTextureCubemapLayered[0],
              p.maxTextureCubemapLayered[1]);
    PrintInt("Max Surface 1D", p.maxSurface1D);
    PrintDim2("Max Surface 1D Layered [w x layers]", p.maxSurface1DLayered[0],
              p.maxSurface1DLayered[1]);
    PrintDim2("Max Surface 2D", p.maxSurface2D[0], p.maxSurface2D[1]);
    PrintDim3("Max Surface 2D Layered [w x h x layers]", p.maxSurface2DLayered[0],
              p.maxSurface2DLayered[1], p.maxSurface2DLayered[2]);
    PrintDim3("Max Surface 3D", p.maxSurface3D[0], p.maxSurface3D[1], p.maxSurface3D[2]);
    PrintInt("Max Surface Cubemap", p.maxSurfaceCubemap);
    PrintDim2("Max Surface Cubemap Layered [w x layers]", p.maxSurfaceCubemapLayered[0],
              p.maxSurfaceCubemapLayered[1]);

    // 7. Default Runtime Limits
    PrintSection("7. Default Runtime Limits");
    if (can_create_ctx) {
        PrintLimitRow("cudaLimitStackSize", cudaLimitStackSize, true);
        PrintLimitRow("cudaLimitPrintfFifoSize", cudaLimitPrintfFifoSize, true);
        PrintLimitRow("cudaLimitMallocHeapSize", cudaLimitMallocHeapSize, true);
        PrintLimitRow("cudaLimitDevRuntimeSyncDepth", cudaLimitDevRuntimeSyncDepth, false);
        PrintLimitRow("cudaLimitDevRuntimePendingLaunchCount",
                      cudaLimitDevRuntimePendingLaunchCount, false);
        PrintLimitRow("cudaLimitMaxL2FetchGranularity", cudaLimitMaxL2FetchGranularity, true);
        PrintLimitRow("cudaLimitPersistingL2CacheSize", cudaLimitPersistingL2CacheSize, true);
    } else {
        PrintStr("Runtime Limits", "N/A (compute-prohibited mode)");
    }
    std::printf("\n");
}

void PrintPeerMatrix(int device_count) {
    std::printf(
        "================================================================================\n");
    std::printf("Peer-to-Peer Access Matrix (cudaDeviceCanAccessPeer)\n");
    std::printf(
        "================================================================================\n");
    std::printf("  src\\dst");
    for (int dst = 0; dst < device_count; ++dst) std::printf("  %4d", dst);
    std::printf("\n");

    for (int src = 0; src < device_count; ++src) {
        std::printf("  %7d", src);
        for (int dst = 0; dst < device_count; ++dst) {
            if (src == dst) {
                std::printf("     -");
            } else {
                int can_access = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, src, dst));
                std::printf("   %s", can_access ? "Yes" : " No");
            }
        }
        std::printf("\n");
    }
    std::printf("\n");
}

bool ParseDeviceIndex(std::string_view arg, int& out) {
    if (arg.empty()) return false;
    const char* begin = arg.data();
    const char* end   = begin + arg.size();
    auto [ptr, ec]    = std::from_chars(begin, end, out);
    return ec == std::errc{} && ptr == end;
}

void PrintUsage(std::FILE* stream, const char* prog) {
    std::fprintf(stream,
                 "Usage: %s [device_id]\n"
                 "  With no arguments, prints full CUDA specifications for all GPUs.\n"
                 "  With <device_id>, prints specifications for the specified device.\n",
                 prog);
}

} // namespace

int main(int argc, char** argv) {
    int target_device = -1;
    if (argc == 2) {
        const std::string_view arg{argv[1]};
        if (arg == "-h" || arg == "--help") {
            PrintUsage(stdout, argv[0]);
            return EXIT_SUCCESS;
        }
        if (!ParseDeviceIndex(arg, target_device)) {
            std::fprintf(stderr, "Invalid device index: '%s'\n", argv[1]);
            PrintUsage(stderr, argv[0]);
            return EXIT_FAILURE;
        }
    } else if (argc > 2) {
        PrintUsage(stderr, argv[0]);
        return EXIT_FAILURE;
    }

    int driver_ver  = 0;
    int runtime_ver = 0;
    int dev_count   = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));

    int               active_dev  = -1;
    const cudaError_t get_dev_err = cudaGetDevice(&active_dev);
    if (get_dev_err != cudaSuccess) cudaGetLastError();

    std::printf("CUDA Environment\n");
    PrintStr("CUDA Driver Version", FormatCudaVersion(driver_ver));
    PrintStr("CUDA Runtime Version", FormatCudaVersion(runtime_ver));
    PrintInt("Detected CUDA Devices", dev_count);
    if (get_dev_err == cudaSuccess) {
        PrintInt("Initial Active Device", active_dev);
    }
    std::printf("\n");

    if (dev_count == 0) {
        std::fprintf(stderr, "No CUDA-capable devices detected.\n");
        return EXIT_FAILURE;
    }

    if (target_device >= 0) {
        if (target_device >= dev_count) {
            std::fprintf(stderr, "Device index %d out of range [0, %d).\n", target_device,
                         dev_count);
            return EXIT_FAILURE;
        }
        PrintDeviceSpecs(target_device);
    } else {
        for (int dev = 0; dev < dev_count; ++dev) {
            PrintDeviceSpecs(dev);
        }
        if (dev_count > 1) {
            PrintPeerMatrix(dev_count);
        }
    }

    std::printf("Note: Theoretical FP32/FP64 and DRAM bandwidth figures use rated boost clocks "
                "and architecture\n"
                "core counts. Sustained laptop clocks depend on TGP and thermals; verify live "
                "clocks with nvidia-smi / ncu.\n");
    return EXIT_SUCCESS;
}
