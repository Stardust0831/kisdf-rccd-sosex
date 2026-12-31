# 基于 k-ISDF 的闭式直接环耦合簇（drCCD）与周期 SOSEX

[English](README.md) | **中文**

本仓库提供闭壳层直接环耦合簇双激发（drCCD）的 Python 研究实现，同时包含精确稠密求解器与面向周期体系的压缩求解器，用于计算直接随机相近似（dRPA）与二阶屏蔽交换（SOSEX）。两套求解器可共用同一份拟合库仑相互作用，便于将振幅压缩误差与插值拟合误差严格分开度量。

在金刚石硅 $`4^3`$ 网格、208 个插值点上，对压缩振幅因子施加 3% 奇异值截断后，单卡 V100 的 SOSEX 计算阶段耗时从 16.69 秒降至 6.83 秒，相对无截断结果的交换能偏差仅 −0.028 meV/atom。详见[V100 实测](#v100-实测)与[金刚石硅状态方程](#金刚石硅状态方程)。

## 快速开始

需要 Python 3.10 及以上版本。在虚拟环境中检出后运行：

```bash
python -m pip install -e '.[test,plots]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -m "not slow and not gpu"
python -m pytest -q -rs
python benchmarks/plot.py
```

第一条测试命令运行轻量 CPU 校验。完整测试套件另含周期 PySCF 测试与 CUDA 对比测试，当本机缺少 CuPy 或 GPU 设备时自动跳过。绘图脚本只读取 [`benchmarks/`](benchmarks/) 下的 CSV 文件，打印拟合参数并重新生成全部三张图表，无需重新运行 SCF。

下面给出在等能隙小矩阵块上对比两套求解器的最小示例：

```python
import numpy as np
from kisdf_rccd.compressed import woodbury
from kisdf_rccd.direct import closed, residual

gap = np.ones(3)
u = np.array([[0.3], [0.1], [0.2]])
b = u @ u.T
t = closed(gap, b)
energy, f = woodbury(gap, u)
assert residual(gap, b, t) < 1e-13
np.testing.assert_allclose(t, -f @ f.T, atol=1e-13, rtol=0)
print(energy, np.vdot(b, t).real / 2)
```

## 方法简介

### 精确稠密闭式解

对每个动量转移 $`q`$，以 $`(i,k)\to(a,k+q)`$ 标记粒子–空穴跃迁。记正对角能隙矩阵为 $`D`$，自旋求和后的直接库仑块为 $`B=2J/N_k`$，交换矩阵 $`K`$ 已包含因子 $`1/N_k`$。将第二个跃迁与其时间反演配对即可得到厄米矩阵块。Riccati 方程的稳定化解可写成闭式形式：

```math
\begin{aligned}
0 &= B+(D+B)T+T(D+B)+TBT,\\
W &= D^{1/2}(D+2B)D^{1/2},\qquad Z=D^{-1/2}W^{1/2}D^{-1/2},\\
T &= (I+Z)^{-1}(I-Z).
\end{aligned}
```

[稠密求解器](kisdf_rccd/direct.py)通过 Sylvester 方程 $`W^{1/2}L+LD=W-D^2`$ 直接求取小差量 $`L=W^{1/2}-D`$，以抑制数值相消。交换矩阵仅在最终能量收缩时进入计算。将下列单动量块能量对完整动量转移网格取平均，即得总关联能与 SOSEX 校正：

```math
E_{d,q}=\tfrac12\mathrm{Re}\,\mathrm{Tr}(B^\dagger T),
\qquad E_{x,q}=-\tfrac12\mathrm{Re}\,\mathrm{Tr}(K^\dagger T).
```

### 确定性多 k 点 ISDF 选点与拟合

[选点与拟合模块](kisdf_rccd/isdf.py)在整张均匀实空间网格上执行确定性无随机选点。对跨**全部**动量对的占据轨道与虚轨道，概念上构造乘积特征：

```math
A_{r,ikak'}=o_{ki}(r)^*v_{k'a}(r)\sqrt{w_{ikak'}},
\qquad w_{ikak'}=1\quad\text{or}\quad
(\epsilon_{k'a}-\epsilon_{ki})^{-1}.
```

主元 Cholesky 每次选取 $`\mathrm{Re}(AA^\dagger)`$ 中剩余对角元最大的格点，并按需仅生成当前列。逆能隙加权选点模式（`weighted=True`）通过薄 SVD 分解轨道对权重矩阵。选定一组原胞插值点后，对每个动量转移 $`q`$ 做最小二乘拟合与 FFT 库仑投影，得到插值点上的有效核 $`V_q`$。记采样后的跃迁密度为 $`\rho_q`$，则直接块自动分解为 $`B=(2/N_k)\rho_q^\dagger V_q\rho_q=UU^\dagger`$。

在完全保留默认无权行为的前提下，本模块新增两项可选改进：

- **逆能隙加权最小二乘拟合（`weighted_fit=True`）**：求解 $`Z = (A W B^\dagger)(B W B^\dagger)^+`$（$`W=\mathrm{diag}(1/\Delta)`$），使拟合目标与静态独立粒子响应的 $`1/\Delta`$ 权重对齐。在硅（GTH-DZVP、$`4^3`$ 网格）上，保持 104 个普通选点并开启 `weighted_fit=True`，即可将 104 与 208 点的 dRPA 差从 **96.18 压低至 1.80 meV/atom**（SOSEX 从 22.16 降至 5.53 meV/atom），而仅加权选点为 74.13 / 21.06 meV/atom；相对 $`2^3`$ 精确 FFTDF 真值，`weighted_fit=True` 在 156 点即达 **−0.68 / −0.014 meV/atom**（同时开启选点与拟合加权为 **−0.14 / −0.067**），且将五体积硅状态方程的插值点数减半（156 加权点对比原 312 普通点）后，各网格对齐后的能量曲线偏差不超过 **0.742 meV/atom**。
- **无权 GPU 建核的 $`k`$-FFT 互相关优化**：默认无权 GPU 路径通过沿 $`k`$ 网格的 $`O(N_k\log N_k)`$ FFT 互相关一次构建所有时间反演独立转移的交叉 Gram（超出 1/4 可用显存预算自动平滑回退逐 $`q`$ 路径），并复用实原子基在 $`(k,-k)`$ 上的共轭对称性，使 $`4^3\text{–}5^3`$ 硅体系的无权 GPU `Factors.build` 提速 **2.15×–3.21×**。

![随插值点数增加，硅 dRPA 与 SOSEX 的相邻档位能量变化](benchmarks/convergence.png)

插值点数从 312 增至 416 时，普通选点下的 dRPA 与 SOSEX 相邻变化幅值分别为 0.055 与 0.035 meV/atom。完整扫点数据见 [Si 与 LiH 扫点表](benchmarks/convergence.csv)。

### 虚频 Woodbury 与 Nyström 低秩振幅

令 $`R_\omega=(D^2+\omega^2 I)^{-1}U`$ 且 $`\Pi_\omega=2U^\dagger D R_\omega`$，由矩阵行列式引理直接给出 dRPA 能量，对平方根积分应用 Woodbury 恒等式则给出响应算子 $`H=Z-I`$ 的虚频表示：

```math
\begin{aligned}
E_{d,q} &= \frac{1}{2\pi}\int_0^\infty
  [\log\det(I+\Pi_\omega)-\mathrm{Tr}\,\Pi_\omega]\,d\omega,\\
H &= Z-I = \frac{4}{\pi}\int_0^\infty
  \omega^2 R_\omega (I+\Pi_\omega)^{-1} R_\omega^\dagger\,d\omega.
\end{aligned}
```

[压缩求解器](kisdf_rccd/compressed.py)采用映射 Gauss–Legendre 积分，默认在 $`U`$ 张成的探测空间 $`Q`$ 上累积 $`Y=HQ`$，并将 Nyström 近似代入 Cayley 变换，全程不显式组装大矩阵 $`T`$：

```math
H\approx Y(Q^\dagger Y)^+Y^\dagger,\qquad
T\approx -Y(2Q^\dagger Y+Y^\dagger Y)^+Y^\dagger=-FF^\dagger.
```

对数行列式 dRPA 能量不依赖振幅压缩，迹能量 $`-\lVert U^\dagger F\rVert_F^2/2`$ 作为独立诊断量保留。需要说明的是，不等能隙体系会产生超出默认 $`U`$ 探测空间的方向，即使 dRPA 已经收敛，仍需注意振幅子空间的完备性。

### 单次 FFT 周期 SOSEX 与谱截断

对小矩阵 $`F^\dagger F=Q_f\mathrm{diag}(\sigma_j^2)Q_f^\dagger`$ 做对角化，保留 $`FQ_f`$ 中满足 $`\sigma_j\ge\tau\sigma_1`$ 的列，截断部分对应的振幅 Frobenius 范数为 $`(\sum_{\rm discarded}\sigma_j^4)^{1/2}`$。对每个保留列 $`f`$ 定义：

```math
C_k(r,s)=\sum_{ia}o_{ki}(r)^* f_{kia} v_{k+q,a}(s).
```

在 $`n^3`$ 网格上对动量执行不归一化正向 FFT，利用交换动量转移 $`-k-l-q`$ 直接完成收缩：

```math
E_{x,q}=\frac{1}{2N_k^2}\mathrm{Re}
\sum_{f,g,r,s} e^{-2\pi i g\cdot q/n}
\widehat C_{-g}(r,s)^* \widehat V_g(r,s) \widehat C_g(s,r).
```

核变换 $`\widehat V_g`$ 预先缓存，每批压缩列只需一次正向 FFT 并查取反频索引。代码同时保留双 FFT 卷积与显式稠密交换路径以供对拍。

### 插值基上的 Laplace–Galerkin 振幅和 SOSEX

[Laplace–Galerkin 求解器](kisdf_rccd/convolution.py)原生支持 NumPy 与 CuPy 版 `Factors`（按 `xp = factors.xp` 自动分派），要求间接带隙为正。所有转移共用 $`m`$ 个虚时间节点，振幅核心 `Z[q,t,I,u,J]` **只有一个动量指标**。以下 $`D_q`$ 为对角能隙矩阵，$`Z_q`$ 表示该基下的振幅核心。

```math
\begin{aligned}
R^q_{kia,I} &= o_{ki}(I)\,v_{k+q,a}(I)^*, &
W_t^q &= e^{-\tau_t D_q}R^q,\\
M_j^q(s)&=R^{q\dagger} D_q^j e^{-sD_q}R^q, &
T_q &\approx W^q Z_q W^{q\dagger}.
\end{aligned}
```

对每个时间和，用占据态与虚态传播子的 FFT 互相关一次得到所有转移的 $`M_0`$ 和 $`M_1`$。它们分别给出库仑加权前的重叠矩阵与能隙矩阵块。求解器对加权基 $`[e^{-\tau_t D_q}U_q]_t`$ 做正交化，舍去重叠矩阵的小本征值，再调用 `direct.closed` 求解投影后的 Riccati 方程。`iter_solve(x, taus, diagnostics=True)` 逐个返回各转移的能量，并用 $`M_2`$ 估计完整残差。对 `block.energy` 做 $`q`$ 平均即得直接相关能。请分别检查时间网格与重叠阈值 `s_tol` 的收敛性：跨 9 组 Si/DZVP 组合（$`2^3\text{–}4^3`$、$`P=104\text{–}208`$），**6 个共享 Laplace 节点**即可将总能压至相对各自拟合稠密解 **0.041 meV/atom** 以内（2 节点为 `11.27`、4 节点为 `3.22 meV/atom`）。

```python
from pathlib import Path
from kisdf_rccd import convolution, sosex
from kisdf_rccd.isdf import Factors
from kisdf_rccd.systems import orbitals

mf = orbitals("Si", "szv", 2, Path("."))
x = Factors.build(mf, (2, 2, 2), 32, weighted_fit=True)
taus = convolution.shared_taus(x, 6)
cores = convolution.solve_cores(x, taus)  # (8, 6, 32, 6, 32)
print(sosex.exchange(x, cores, taus))  # Ha/cell（默认全 FP64）
print(sosex.prepare(x, cores, taus, bounds="gram").shells().cumsum())
```

若已保存核心，可用原始轨道数据和时间网格调用 `convolution.core_element(x, cores, taus, q, left, right)` 读取单个振幅。左右跃迁分别用 `(k, i, a)` 表示，其中 `k` 为一维网格编号。该函数只读取选定的转移，支持 NumPy 内存映射数组。

[SOSEX](kisdf_rccd/sosex.py) 已对 $`q`$ 取平均。将一条占据态传播子按晶格位移展开后，每个位移上交换动量 $`x=-k-l-q`$ 与 $`q`$ 的求和分成两组 FFT。默认保留全部位移，结果与**同一组振幅**的显式交换收缩一致。指定 `radius` 时，按最短周期晶格坐标的最大范数截断。可用逐壳累积能量检查收敛性。`prepare(...)`、`shells(...)` 与 `exchange(...)` 的主要选项与运行特性如下：

- **更紧致的 Gram 收缩截断上界（`bounds="gram"`）**：先通过 $`M_0(q, \tau_u + \tau_v)`$ 收缩右侧一条跃迁线再取范数，避免旧版逐元素绝对值求和（`bounds=True`）丢失相消。在 $`2^3\text{–}4^3`$ 硅算例上，`bounds="gram"` 将保守截断上界收紧 **30×–2,800×**，并把 $`2^3`$ SZV 独立核 CPU/GPU 漂移从 `4.12e-6` 降至 `4.01e-9 Ha/cell`，且完全不改变振幅、秩与壳层能量。
- **多位移批处理 cuFFT 与对称性守卫（`workspace_bytes`）**：CUDA 路径将至多 4 个位移与点块合批计算（默认临时显存预算至多 2 GiB，可通过 `workspace_bytes` 下调），采用连续尾维原地 cuFFT 与单次 `cuBLAS GEAM` 转置。相反位移 $`(R,-R)`$ **仅**在动量空间张量经精确校验全实或偶对称时才合并——仅有时间反演对称性只能证明单个 $`C_R^*=C_R`$，**不足以**推出 $`E_{-R}=E_R`$（[详见严格推导与反例](REPORT.md)）。FP64 路径首批次还会自动监测壳层相消强度，遇到强相消体系时保持串行求和次序以防舍入放大。
- **单精度内层 FFT（`fft_precision="fp32"`，带自动相消护栏）**：仅将内层 3D FFT 工作数组降为 `complex64`，保持 `moments`、核心求解与矩阵乘法全 FP64（默认仍为 `"fp64"`）。在 Si、BN、SiC 上可带来 **1.15×–1.56×** 端到端提速且 SOSEX 偏差低于 0.02 meV/atom。类型转换前会执行一次轻量尺度检查（中位耗时约 0.5 ms，默认 FP64 零开销）估算 $`s = \varepsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2 r(A)^2 r(V) r(Z) / 4`$：当 $`s > 10^{-4}`$ 时——例如 MgO 因 ISDF 样本基底近线性相关（$`\mathrm{cond}(G)\approx 7\times 10^{11}`$）出现正负大壳层相消（`+131.785` 与 `−131.672 Ha/cell` 抵消为 `+0.113 Ha/cell`）——模块自动发出 `RuntimeWarning` 并无缝回退到 FP64（实际生效精度可通过 `Exchange.fft_precision` 查看，详见[病态诊断与护栏报告](benchmarks/conditioning.md)）。

| ISDF 拟合后的步骤 | 固定单胞、插值点数和时间网格时的开销 |
|---|---|
| 求出全部振幅核心，插值点数为 $`P`$ | 时间 $`O(N_k\log N_k)`$，存储 $`O(N_k m^2 P^2)`$，每个转移的求解维数至多为 $`mP`$ |
| 一条占据线保留 $`L`$ 个位移 | $`O(L N_k\log N_k)`$，全量求和时 $`L=N_k`$ |
| [三条传播子同时截断](kisdf_rccd/sosex_local.py) | 固定半径时部分 DFT 为 $`O(N_k)`$，另需收缩 $`L^3`$ 个位移三元组 |

所需半径与材料及精度要求有关。三线截断的误差和计算前因子都可能更大。运行 `python -m benchmarks.galerkin --full --local`，可在[双带模型](benchmarks/galerkin.py)上对比两种截断与全量结果。[硅晶体测试](tests/test_sosex.py)在同一组拟合积分下分别检查投影误差和收缩误差。

#### Tesla V100 CUDA 实测基准（`convolution` + `sosex`，拟合后阶段）

传入 CuPy 版 `Factors`（`xp=cupy`）即可将全转移 FFT 矩、投影 Riccati 求解与批处理 SOSEX 收缩全程留在 GPU 上执行。以下为单张 16 GiB Tesla V100（默认 `s_tol=1e-10`、完整壳层、硅原胞 PBE/GTH-PBE、21³ 网格、固定无权 ISDF 拟合；详见[最新批处理与多材料报告](REPORT.md)及[早期 CPU 与 Tensor Core 对照](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)）的实测结果：

| 基组 | $`k`$ 网格 | $`P`$ | 节点数 | CPU (s) | V100 FP64 (s) | 批处理较 `421b333` | V100 `FFT32` (s) | `FFT32` 较 `421b333` | FP64 能量差 (Ha/cell) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GTH-DZVP | 3³ | 104 | 2 | 35.397 | 1.452 | 1.08× | 1.275 | 1.04× | 1.39e−17 |
| GTH-DZVP | 4³ | 104 | 2 | 167.099 | 7.601 | 0.96× | 5.736 | **1.15×** | 5.55e−17 |
| GTH-DZVP | 4³ | 208 | 2 | — | 54.678 | 1.08× | 39.744 | **1.24×** | 1.11e−16 |
| GTH-DZVP | 5³ | 48 | 2 | 65.233 | 3.925 | **1.37×** | 3.104 | **1.25×** | 1.39e−17 |
| GTH-DZVP | 5³ | 104 | 2 | — | **28.400** | **1.74×** | **20.605** | **1.48×** | 0 |

- **为何实测后刻意不把 FP16 Tensor Core 纳入主库**：我们在同款 V100 上通过运行时跟踪与 SASS 反汇编实锤触发 `HMMA.884.F32.F32`，尽管 `4096×4096` 稠密复数方阵可达 **9.41×**（`56.1 TFLOP/s`），但全部五组硅 SOSEX 实测端到端均**变慢**（单切片 `0.80×–0.93×`，双切片 `0.67×–0.82×`），因为内层 3D FFT 占 **49.6%–72.0%** 耗时、SOSEX 矩阵乘输出仅 $`N=N_{\mathrm{occ}}=4`$ 列（约 `2 FLOP/byte`），且高秩（`3³/320`）低精度 `moments` 在 $`1/\sqrt{\lambda}`$ 正交化后出现负投影能隙（[完整证据](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)）。
- **精度与多材料汇总**：默认 FP64 下，批处理与参考 GPU 逐壳层差异 `<= 5.55e-15 Ha/cell`（两种截断上界精确零差），CPU/GPU 差异 `<= 2.05e-15 Ha/cell`（dRPA）与 `<= 6.89e-15 Ha/cell`（SOSEX）。开启 `weighted_fit=True`（`2³`、`P=208`、`m=8`）后，对全网格 FFTDF 的总误差在 LiH、BN、SiC 上分别为 `+0.001`、`+0.421`、`−0.125 meV/atom`；MgO 请保持 FP64（FP64 为 `−6.75 meV/atom`，FP32 会因强相消失真）。极小双带模型（`<= 4×4`）仍以 CPU 更快（`0.06×–0.11×`）。

## 数值精度校验

以下双精度校验涵盖 [RHF/def2-SVP 分子](benchmarks/precision.csv) 与 $`2^3`$ 网格上的 [周期 GDF 体系](benchmarks/periodic.csv)。能量单位为每分子或每原胞 Hartree，残差为 Riccati 方程的 Frobenius 范数，后两列为相对闭式解的 dRPA 绝对能量差（周期体系取全部动量转移中的最大值）。

| 体系 | dRPA | SOSEX | Riccati 残差 | Casida 差 | 迭代法差 |
|---|---:|---:|---:|---:|---:|
| H₂O | −0.22829554 | 0.08029483 | 1.05e−14 | 7.77e−16 | 1.67e−16 |
| N₂ | −0.32395650 | 0.11156347 | 2.03e−14 | 2.22e−16 | 0 |
| LiH | −0.03719750 | 0.01843324 | 9.00e−16 | 2.71e−16 | 6.94e−18 |
| He | −0.04380152 | 0.02190076 | 1.45e−16 | 1.53e−16 | 6.25e−17 |
| H₂ | −0.04470591 | 0.02235295 | 6.13e−16 | 5.55e−17 | 2.08e−17 |
| LiH 晶体, SZV | −0.00707612 | 0.00352992 | 2.82e−16 | 7.29e−17 | 3.99e−17 |
| Si 晶体, SZV | −0.10558218 | 0.04454989 | 5.85e−16 | 5.00e−16 | 8.33e−17 |
| LiH 晶体, DZVP | −0.10063615 | 0.04579133 | 4.08e−15 | 1.94e−15 | 未运行 |
| Si 晶体, DZVP | −0.28343996 | 0.10035700 | 1.55e−14 | 4.88e−15 | 未运行 |

一阶振幅在同一组轨道上严格复现 MP2 直接项 $`2E_{\rm OS}`$ 与交换项 $`E_{\rm SS}-E_{\rm OS}`$，并在 He 与 H₂ 双电子体系下精确抵消同自旋自相互作用。测试还逐项核对了非自反动量转移处的复数交换矩阵元与 PySCF `FFTDF` 的一致性。上述机器精度吻合针对**固定积分下的稠密代数校验**，ISDF 拟合、虚频积分、振幅压缩与有限网格各自引入独立近似误差。

## V100 实测

GPU 基准在 [Open-SAI 集群](https://www.open-sai.com/?lang=en-US) 的单张 Tesla V100-SXM2 16 GiB 上运行，软件环境为 PySCF 2.15.1、NumPy 2.5.5、SciPy 1.18.1 与 CuPy 13.6.0。除另行说明外，周期算例均使用 PBE 轨道、GTH-PBE 赝势与 $`21^3`$ 实空间网格。计时均为预热后的单次同步墙钟时间（`Factors.build` 对照取 3 次中位数）。

### 全流程求解标度

[初版标度测试](benchmarks/scaling.csv)早于确定性全网格选点与单 FFT 优化。两套求解器共用同一拟合核，并对全部动量转移（含时间反演对）完整求解，压缩路径使用 32 个虚频点。求解耗时包含 SOSEX，最后一列将共用 ISDF 建核耗时计入两路对比（不含 SCF）。

| 体系 | 网格 | 插值点数 | 单动量跃迁数 | 建核 (s) | 压缩求解 (s) | 稠密求解 (s) | 求解加速 | 含建核加速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LiH DZVP | 3³ | 76 | 918 | 3.106 | 2.180 | 1.142 | 0.52× | 0.80× |
| Si SZV | 3³ | 32 | 432 | 2.617 | 1.618 | 0.661 | 0.41× | 0.77× |
| Si SZV | 4³ | 32 | 1024 | 2.723 | 3.659 | 3.974 | 1.09× | 1.05× |
| Si DZVP | 3³ | 104 | 2376 | 2.907 | 2.656 | 6.757 | 2.54× | 1.74× |
| Si DZVP | 3³ | 208 | 2376 | 3.125 | 6.473 | 6.784 | 1.05× | 1.03× |
| Si DZVP | 4³ | 104 | 5632 | 3.563 | 6.574 | 138.357 | 21.05× | 14.00× |
| Si DZVP | 4³ | 208 | 5632 | 4.064 | 35.880 | 141.525 | 3.94× | 3.64× |

在 Si DZVP $`4^3`$、208 点下，压缩与稠密求解的 CuPy 活跃显存峰值分别为 536.7 MiB 与 4465.8 MiB（不含空闲缓存与池外分配），固定拟合核下的 SOSEX 偏差为 +0.0893 meV/atom。小矩阵块仍以稠密求解更快，且 104 点档位的 ISDF 拟合尚未收敛。

### 单 FFT 交换与奇异值截断

[单 FFT 测试序列](benchmarks/sosex.csv)使用确定性普通选点、Si DZVP、208 点与 32 个虚频点，两路均利用时间反演对称性（$`3^3`$ 与 $`4^3`$ 网格分别计算 14 与 36 个独立动量转移）。$`4^3`$ 双 FFT 参考耗时 16.694 秒，无截断单 FFT 能量与其吻合至 1.39e−17 Ha。下表偏差为相对同网格无截断单 FFT 结果的有符号差值：

| 截断阈值 | 平均保留秩 | 能量偏差 (meV/atom) | 耗时含 SVD (s) | 相对双 FFT 加速 |
|---:|---:|---:|---:|---:|
| 0 | 208.00 | 0 | 10.517 | 1.59× |
| 1% | 187.44 | +0.001384 | 9.632 | 1.73× |
| 3% | 131.59 | −0.027832 | 6.829 | 2.44× |
| 5% | 99.30 | −0.255334 | 5.184 | 3.22× |
| 10% | 67.63 | −3.013955 | 3.598 | 4.64× |

例如 3% 阈值下 `16.694 / (6.700 + 0.129) = 2.44`。该加速比仅针对交换阶段，0.3% 及以下阈值在本算例中保留了全部列。下图展示产生秩压缩的各档位帕累托曲线：

![两种网格下 SOSEX 保留秩、能量误差与加速比](benchmarks/sosex.png)

## 金刚石硅状态方程

[五体积测试数据](benchmarks/si_eos.csv)取晶格常数 5.35、5.395、5.44、5.53 与 5.62 Å，两原子原胞体积为 $`V=a^3/4`$。在每个体积与网格上使用 GTH-DZVP、$`25^3`$ 实空间网格与 1e−9 Ha SCF 收敛容差重新收敛 PBE 轨道。关联计算取 312 个普通插值点、全部活性虚轨道、32 个虚频点与 1% SOSEX 奇异值阈值。

精确交换采用 PySCF `FFTDF` 的 Ewald 约定，在固定 PBE 轨道上替换 PBE 交换关联能得到后自洽参考能：

```math
E_{\rm ref}=E_{\rm PBE}-E_{\rm xc}^{\rm PBE}+E_{\rm x}^{\rm exact}[\phi_{\rm PBE}],
\qquad E_{\rm RPA}=E_{\rm ref}+E_d,
\qquad E_{\rm RPA+SOSEX}=E_{\rm RPA}+E_x.
```

对每个体积与能量分量按 $`1/N_k`$（$`N_k=n^3`$）做一阶截距外推，由两组网格 $`M>N`$ 得到：

```math
E_N=E_\infty+c/N+o(N^{-1}),\qquad
E_\infty^{(N,M)}=\frac{M E_M-N E_N}{M-N}.
```

采用三阶 Birch–Murnaghan 拟合（关于 $`V^{-2/3}`$ 的三次多项式）提取平衡晶格常数与体弹模量。下表每格格式为 **Å / GPa**。绘图将各曲线平移至自身极小值。CSV 中能量单位为每原胞 Hartree（1 Ha/cell = 27211.386 / 2 = 13605.693 meV/atom）。

| 网格或外推方式 | PBE | EXX + dRPA | EXX + dRPA + SOSEX |
|---|---:|---:|---:|
| 5³ | 5.51219 / 84.72 | 5.48635 / 90.63 | 5.46518 / 98.16 |
| 3³ 与 4³ 外推 | 5.50100 / 85.72 | 5.47581 / 91.29 | 5.45519 / 98.93 |
| 4³ 与 5³ 外推 | 5.50387 / 84.79 | 5.47892 / 90.61 | 5.45847 / 97.89 |

![外推前后五体积金刚石硅能量曲线与拟合极小值](benchmarks/si_eos.png)

**一阶有限尺寸余差仍然可见。** 在 5.44 Å 处，用 $`3^3`$ 与 $`4^3`$ 外推预测实测 $`5^3`$ 总能仍有 −16.39 meV/atom 偏差（EXX −17.37、其余参考能 −11.27、dRPA +12.27、SOSEX −0.016 meV/atom）。用一半点数的逆能隙加权拟合复跑全套五体积状态方程（156 点对比 312 点，[`benchmarks/si_eos_weighted.csv`](benchmarks/si_eos_weighted.csv)）后，该外推余差几乎不变（−16.35 meV/atom），同时各网格曲线形状吻合至 0.742 meV/atom 以内——表明该余差源于真实的长波有限尺寸物理效应而非 ISDF 拟合误差。较小的拟合残差仅反映采样体积区间内的曲线形状，并不代表总能已达亚 meV 绝对收敛，基组、实空间网格、温度与零点振动效应同样有待进一步评估。

## 运行周期算例

请安装与本机 CUDA 运行时匹配的 CuPy 版本（例如 CUDA 12 可运行 `python -m pip install -e '.[cuda12]'`）。可在合适硬件上独立运行以下命令，第一条仅需 CPU，用于生成可复用的 PBE 轨道缓存：

```bash
mkdir -p orbitals
python -m kisdf_rccd.reference LiH szv 2 orbitals
python -m kisdf_rccd.bench Si dzvp 3 orbitals 4,8 32 compressed dense
python -m kisdf_rccd.scan Si 4 orbitals 4,8,12,16 0 sweep
python -m kisdf_rccd.scan Si 4 orbitals 8 0 pareto
python -m kisdf_rccd.eos 5.44 5 12 0 0.01 25
```

网格参数为单轴点数，比例参数乘以 AO 数决定目标插值点数。扫点与 EOS 命令中的权重标志 `0` 表示普通轨道对权重、`1` 表示逆能隙加权（追加 `--weighted-fit` 可启用逆能隙加权最小二乘拟合）。EOS 依次接受晶格常数、网格大小、选点比例、权重标志、SVD 阈值与实空间网格尺寸。运行 `bench` 将执行当前版本求解器，耗时与早期的初版标度表会有所不同。GDF 参考脚本调用了 [PySCF KMP2](https://pyscf.org/_modules/pyscf/pbc/mp/kmp2.html) 内部接口，因此依赖范围限定在对应 PySCF 版本区间。

## 适用边界与开放问题

- 当前周期实现假定有能隙的闭壳层参考行列式、时间反演对称以及有序的 Γ 中心 PySCF 网格，开壳层自旋分辨扩展尚需独立验证。
- 关联核省略了库仑零模，经验外推同时吸收了普通布里渊区采样误差，后续需补齐解析 $`q\to 0`$ 头项与翼项修正并单独处理交换动量转移。
- 更紧凑的有理探测空间或新的闭式分解能否直接刻画不等能隙引入的振幅方向？[测试集](tests/test_rccd.py)已包含一个小型有理 Krylov 示例。固定相互作用下同时度量振幅范数与 SOSEX 误差，将是非常有价值的对照方向。

本项目采用 [Apache-2.0](LICENSE) 开源协议。
