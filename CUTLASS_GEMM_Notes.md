# CUTLASS GEMM 代码精讲（自顶向下）

## 核心思路

> **先定义矩阵乘法问题 → 选择 CUTLASS 高性能实现配置 → 把数据送到 GPU 执行 → 验证结果**

---

## 一、头文件分类

### 1. C++ 标准库
```cpp
#include <iostream>  // 打印信息（如 Max error）
#include <vector>    // 主机端存储矩阵数据
```

### 2. CUDA 运行时
```cpp
#include <cuda_runtime.h>  // CUDA API：cudaMalloc, cudaMemcpy 等
#include <cuda_fp16.h>     // 半精度相关定义
```

### 3. CUTLASS 核心
```cpp
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>      // Device-level GEMM 封装（最重要）
#include <cutlass/numeric_types.h>         // cutlass::half_t 等数值类型
```

### 4. CUTLASS 工具与参考实现
```cpp
#include <cutlass/util/host_tensor.h>
#include <cutlass/util/reference/host/gemm.h>  // CPU 参考 GEMM，用于验证
#include <cutlass/util/tensor_view_io.h>
```

---

## 二、错误检查宏

```cpp
#define CUDA_CHECK(status)   // 检查 CUDA Runtime API
#define CUTLASS_CHECK(status) // 检查 CUTLASS API
```

**作用**：防止"静默失败"，保护主流程正确性的护栏。

---

## 三、问题定义

```cpp
const int M = 4096;
const int N = 4096;
const int K = 4096;
```

计算：
$$C(M \times N) = A(M \times K) \times B(K \times N)$$

---

## 四、数据类型设计（混合精度）

```cpp
using ElementA = cutlass::half_t;       // FP16 输入
using ElementB = cutlass::half_t;       // FP16 输入
using ElementC = cutlass::half_t;       // FP16 输出
using ElementAccumulator = float;       // FP32 累加
```

| 阶段 | 类型 | 原因 |
|------|------|------|
| 输入 | FP16 | 显存占用小，Tensor Core 支持好 |
| 累加 | FP32 | 避免大量累加时误差累积 |
| 输出 | FP16 | 保持与输入一致的精度 |

> **面试金句**：采用 FP16 输入、FP32 累加、FP16 输出的混合精度方案，兼顾 Tensor Core 性能和数值稳定性。

---

## 五、矩阵布局（TN 布局）

```cpp
using LayoutA = cutlass::layout::ColumnMajor;  // A 转置
using LayoutB = cutlass::layout::RowMajor;     // B 不转置
using LayoutC = cutlass::layout::RowMajor;     // C 不转置
```

| 布局类型 | 内存顺序 | 示例 (2×2 矩阵) |
|---------|---------|----------------|
| RowMajor | 行连续 | `a b c d` |
| ColumnMajor | 列连续 | `a c b d` |

---

## 六、内存管理流程

### 1. 主机内存（CPU）
```cpp
std::vector<ElementA> h_A(M * K);  // 输入 A
std::vector<ElementB> h_B(K * N);  // 输入 B
std::vector<ElementC> h_C(M * N);  // 输出 C
std::vector<ElementC> h_C_ref(M * N); // 参考结果
```

### 2. 设备内存（GPU）
```cpp
ElementA *d_A, *d_B;
ElementC *d_C;
cudaMalloc(&d_A, M * K * sizeof(ElementA));
cudaMalloc(&d_B, K * N * sizeof(ElementB));
cudaMalloc(&d_C, M * N * sizeof(ElementC));
```

### 3. 数据拷贝
```cpp
cudaMemcpy(d_A, h_A.data(), ..., cudaMemcpyHostToDevice);
cudaMemcpy(d_B, h_B.data(), ..., cudaMemcpyHostToDevice);
cudaMemcpy(d_C, h_C.data(), ..., cudaMemcpyHostToDevice);
```

---

## 七、核心：CUTLASS GEMM 配置

```cpp
using Gemm = cutlass::gemm::device::Gemm<
    // 1. 数据类型与布局
    ElementA, LayoutA,
    ElementB, LayoutB,
    ElementC, LayoutC,
    ElementAccumulator,
    
    // 2. 执行硬件
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    
    // 3. 三层 Tile 设计
    cutlass::gemm::GemmShape<256, 128, 32>,  // ThreadblockShape
    cutlass::gemm::GemmShape<64, 64, 32>,    // WarpShape
    cutlass::gemm::GemmShape<16, 8, 8>,      // InstructionShape
    
    // 4. Epilogue（结果写回）
    cutlass::epilogue::thread::LinearCombination<...>,
    
    // 5. Threadblock 调度
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    
    // 6. 流水线深度
    3
>;
```

---

## 八、三层 Tile 设计（CUTLASS 灵魂）

```
大问题 → Threadblock Tile → Warp Tile → Instruction Tile
```

| 层级 | 尺寸 | 说明 |
|------|------|------|
| ThreadblockShape | 256×128×32 | 一个 CTA 负责的子问题规模 |
| WarpShape | 64×64×32 | 一个 warp 负责的子 tile |
| InstructionShape | 16×8×8 | 一条 Tensor Core MMA 指令的形状 |

### Warp 数量计算
```
Threadblock: 256×128
Warp:        64×64
M 方向：256/64 = 4
N 方向：128/64 = 2
总计：4×2 = 8 个 warp (8×32 = 256 线程)
```

---

## 九、运行参数（Arguments）

```cpp
typename Gemm::Arguments args(
    {M, N, K},      // 问题规模
    {d_A, K},       // A 指针 + leading dimension
    {d_B, N},       // B 指针 + leading dimension
    {d_C, N},       // 输入 C
    {d_C, N},       // 输出 D（与 C 同址，in-place）
    {1.0f, 0.0f}    // alpha=1, beta=0 → D = AB
);
```

---

## 十、执行流程

```cpp
Gemm gemm_op;                                    // 1. 创建 GEMM 对象
CUTLASS_CHECK(gemm_op.can_implement(args));      // 2. 检查可行性
size_t ws_size = Gemm::get_workspace_size(args); // 3. 查询 workspace 大小
void* workspace = nullptr;
if (ws_size > 0) {
    cudaMalloc(&workspace, ws_size);             // 4. 申请 workspace
}
CUTLASS_CHECK(gemm_op(args, workspace));         // 5. 执行 GEMM
cudaDeviceSynchronize();                         // 6. 等待 GPU 完成
```

---

## 十一、结果验证

```cpp
// 1. 拷回 GPU 结果
cudaMemcpy(h_C.data(), d_C, ..., cudaMemcpyDeviceToHost);

// 2. CPU 参考实现计算标准答案
cutlass::reference::host::Gemm<...>(
    {M, N, K}, 1.0f, h_A.data(), K, h_B.data(), N, 
    0.0f, h_C_ref.data(), N, h_C_ref.data(), N
);

// 3. 比较最大绝对误差
float max_error = 0.0f;
for (int i = 0; i < M * N; ++i) {
    float diff = std::abs((float)h_C[i] - (float)h_C_ref[i]);
    max_error = std::max(max_error, diff);
}
std::cout << "Max error: " << max_error << std::endl;
```

---

## 十二、资源清理

```cpp
if (workspace) cudaFree(workspace);
cudaFree(d_A); 
cudaFree(d_B); 
cudaFree(d_C);
```

---

## 十三、完整执行流水线

```
┌─────────────────────────────────────────────────────────┐
│ 1. 定义问题：M=N=K=4096                                │
│ 2. 定义类型：FP16 输入/输出，FP32 累加                    │
│ 3. 定义布局：A 列主序，B/C 行主序                          │
│ 4. 主机准备数据：随机初始化 A,B，C 置零                   │
│ 5. 分配 GPU 显存并拷贝数据                               │
│ 6. 定义 CUTLASS GEMM 类型（编译期配置）                   │
│ 7. 构造 Arguments（运行期参数）                         │
│ 8. can_implement 检查                                  │
│ 9. 申请 workspace（如需）                               │
│ 10. 执行 gemm_op                                       │
│ 11. 同步并拷回结果                                      │
│ 12. CPU 参考实现验证                                    │
│ 13. 释放资源                                           │
└─────────────────────────────────────────────────────────┘
```

---

## 十四、核心思想总结

> **编译期描述高性能实现策略，运行期提供具体问题实例**

### 面试标准回答

> 这段代码展示了 CUTLASS 的典型 device GEMM 用法。它先在编译期通过模板参数定义一个针对 SM80 Tensor Core 的 GEMM 内核，包括输入输出类型、矩阵布局、threadblock/warp/instruction 多级 tile、epilogue 以及流水线深度；然后在运行期通过 Arguments 传入具体矩阵尺寸、设备指针和 alpha/beta 参数，最后调用 gemm_op 发射 kernel。

### 一句话总纲

> 这段代码用 CUTLASS 在 Ampere SM80 GPU 上配置并执行了一个 FP16 输入、FP32 累加、FP16 输出的 Tensor Core GEMM，通过多级 tile 和流水线实现高性能，并用 CPU 参考实现验证结果正确性。

---

## 十五、易错点提醒

| # | 易错点 | 正确理解 |
|---|--------|----------|
| 1 | CUTLASS 是自动黑盒 | 需手动决定类型/布局/tile/epilogue 等 |
| 2 | 布局只是内存摆法 | 布局影响 leading dimension 理解和转置语义 |
| 3 | 只有一层 tile | 三层 tile（Threadblock/Warp/Instruction）是精华 |
| 4 | 全是 half 计算 | 输入/输出 half，累加器 float（混合精度） |

---

## 十六、深入学习的 5 个方向

1. **`Arguments` 和 `TensorRef/TensorCoord`**：把 leading dimension、layout、stride 的关系彻底搞明白
2. **ThreadblockShape / WarpShape / InstructionShape 的性能含义**：比如为什么是 `256x128x32`，不是 `128x128x64`
3. **Epilogue 的融合能力**：例如 bias、ReLU、clamp、类型转换
4. **Tensor Core 指令级别理解**：比如 `mma.sync`、`wmma`、`ldmatrix`、`cp.async`
5. **Benchmark and Profile**：用 Nsight Compute 看 Tensor Core utilization、shared memory throughput、global load efficiency、stall 原因
