# 基于 k-ISDF 的闭式直接环耦合簇（drCCD）、SOSEX 与量子嵌入

[English](README.md) | **中文**

本仓库提供直接环耦合簇双激发（drCCD）、二阶屏蔽交换（SOSEX）与 **k-ISDF 量子嵌入**的 Python 研究实现，同时支持分子与周期晶体的**闭壳层（RHF/RKS）**与**共线自旋非限制开壳层（UHF/UKS）**参考态。基于统一的多 k 点确定性 ISDF 因子底座（`kisdf_rccd/isdf.py`），它将精确稠密求解器与压缩 Woodbury–Nyström / Laplace–Galerkin 周期求解器配对，并直接复用同一套 GPU 因子拓展出三条量子嵌入路线：

1. **WFT-in-dRPA(SOSEX)**（`kisdf_rccd/embedding*.py`）：基于 DMET / MP2-BNO / dRPA-BNO 局域浴与无双重计数减法修正，将 `CCSD(T)` / `CCSD` / `FCI` 嵌入 dRPA 或 dRPA + SOSEX 环境。
2. **约束随机相近似（cRPA）**（`kisdf_rccd/crpa.py`）：不求 $`V_q^{-1}`$ 的 $`O(P^3)`$ Cholesky 虚频屏蔽张量 $`W_r(i\omega)`$ 求解器，支持能带窗口、简并子空间规范无关投影与自旋分辨体系。
3. **GPU 周期 DMET**（`kisdf_rccd/gpu_dmet.py`）：全链路 CuPy 浴构造、无需 $`k`$ 三元表的全轨道对 k-ISDF 局域积分变换与全局化学势电荷匹配。

在金刚石硅 $`4^3`$ 网格、208 个插值点上，3% 奇异值截断将单卡 V100 的 SOSEX 耗时从 16.69 秒降至 6.83 秒（偏差 −0.028 meV/atom）；批处理 CUDA Laplace–Galerkin 路径下，$`5^3/104`$ 硅全壳层拟合后总耗时仅 **28.40 秒**（FP64）或 **20.61 秒**（`fft_precision="fp32"`）。在 $`5^3`$ 硅与氮化硼周期 DMET 上，双原子片段 GPU 拟合加积分变换仅需 **0.445 秒 / 0.467 秒**，相对同节点 CPU `FFTDF` 加速 **28.0× / 34.8×**。详见[量子嵌入](#量子嵌入)、[V100 实测](#v100-实测)与[金刚石硅状态方程](#金刚石硅状态方程)。

## 快速开始

需要 Python 3.10 及以上版本。在虚拟环境中检出后运行：

```bash
python -m pip install -e '.[test,plots]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -m "not slow and not gpu"
python -m pytest -q -rs
python benchmarks/plot.py
```

第一条测试命令运行轻量 CPU 校验。完整测试套件（CUDA 下共 156 项）另含周期 PySCF 测试、自旋分辨测试、冻结芯与光学极限测试、量子嵌入 / cRPA / GPU DMET 回归以及 CUDA 对比测试（缺少 CuPy 或 GPU 时自动跳过）。绘图脚本仅读取 [`benchmarks/`](benchmarks/) 下的 CSV 文件重新生成主图，无需重新运行 SCF。

下面给出在等能隙小矩阵块上对比两套环求解器的最小示例：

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

### 精确稠密闭式解（闭壳层与自旋分辨开壳层）

对每个动量转移 $`q`$，以 $`(i,k)\to(a,k+q)`$（共线开壳层为 $`(\sigma,i,k)\to(\sigma,a,k+q)`$，按 $`\alpha,\beta`$ 顺序堆叠，支持 $`N_{o,\alpha}\neq N_{o,\beta}`$ 及空通道）标记粒子–空穴跃迁。记正对角能隙矩阵为 $`D`$。闭壳层下 $`B=2J/N_k`$、$`K`$ 含因子 $`1/N_k`$；自旋非限制下直接块 $`B`$ 通过自旋无关的库仑核耦合全部自旋通道，而交换块 $`K=\mathrm{diag}(K_{\alpha\alpha},K_{\beta\beta})/N_k`$ 仅耦合同自旋跃迁。将第二个跃迁与其时间反演配对即可得到厄米矩阵块，Riccati 方程的稳定化解可写成闭式形式：

```math
\begin{aligned}
0 &= B+(D+B)T+T(D+B)+TBT,\\
W &= D^{1/2}(D+2B)D^{1/2},\qquad Z=D^{-1/2}W^{1/2}D^{-1/2},\\
T &= (I+Z)^{-1}(I-Z).
\end{aligned}
```

[稠密求解器](kisdf_rccd/direct.py)通过 Sylvester 方程 $`W^{1/2}L+LD=W-D^2`$ 直接求取小差量 $`L=W^{1/2}-D`$ 以抑制数值相消（可选 `refine=True` 叠加一次 Newton 精修）。交换矩阵仅在最终能量收缩时进入计算，将单动量块能量对完整转移网格取平均即得 dRPA 与 SOSEX：

```math
E_{d,q}=\tfrac12\mathrm{Re}\,\mathrm{Tr}(B^\dagger T),
\qquad E_{x,q}=-\tfrac12\mathrm{Re}\,\mathrm{Tr}(K^\dagger T).
```

当 $`\alpha,\beta`$ 轨道相同时，开壳层求解器精确退化为闭壳层解（误差 `<= 1e-13 Ha`）；在单电子体系（`H`、`H₂⁺`）上满足 $`B=K`$ 并实现自相互作用精确清零（$`E_d+E_x=0`$）；一阶振幅严格复现 PySCF `UMP2` 的同自旋与异自旋能量（误差 `<= 1.12e-16 Ha`）。

### 确定性多 k 点 ISDF、全轨道对/局域拟合、冻结芯与自旋支持

[选点与拟合模块](kisdf_rccd/isdf.py)在整张均匀实空间网格上执行确定性选点。对跨**全部**动量对的占据轨道与虚轨道（开壳层对活跃自旋 Gram 取平均），概念上构造乘积特征：

```math
A_{r,ikak'}=o_{ki}(r)^*v_{k'a}(r)\sqrt{w_{ikak'}},
\qquad w_{ikak'}=1\quad\text{or}\quad
(\epsilon_{k'a}-\epsilon_{ki})^{-1}.
```

主元 Cholesky 每次选取 $`\mathrm{Re}(AA^\dagger)`$ 中剩余对角元最大的格点并按需生成当前列；逆能隙选点（`weighted=True`）通过薄 SVD 分解权重矩阵。对每个转移 $`q`$ 做最小二乘拟合与 FFT 库仑投影即可得有效核 $`V_q`$。

在完全保留默认全价无权 OV 行为的前提下，`Factors.build(...)` 提供四项可选能力：

- **逆能隙加权最小二乘拟合（`weighted_fit=True`）**：求解 $`Z = (A W B^\dagger)(B W B^\dagger)^+`$（$`W=\mathrm{diag}(1/\Delta)`$），使拟合目标与静态独立粒子响应的 $`1/\Delta`$ 权重对齐。在硅（GTH-DZVP、$`4^3`$ 网格）上，104 与 208 点的 dRPA 差从 **96.18 压低至 1.80 meV/atom**（SOSEX 从 22.16 降至 5.53 meV/atom）；相对 $`2^3`$ 精确 FFTDF 在 156 点即达 **−0.68 / −0.014 meV/atom**，半点数（156 vs. 312）五体积硅 EOS 对齐曲线偏差不超过 **0.742 meV/atom**。
- **全轨道对与局域目标联合拟合（`all_pairs=True`、`targets=...`）**：将同一套 k-ISDF 选点与拟合引擎扩展至占据–占据、虚–虚与局域目标轨道乘积，使 WFT-in-dRPA、cRPA 与 GPU 周期 DMET 共享同一底座（亦覆盖无 OV 跃迁时的裸相互作用极限）。
- **冻结芯轨道（`frozen=f`）**：在选点与拟合前排除每个 $`k`$ 点最低的 $`f`$ 条占据带（默认 `0` 或 `None` 与 `f018c4e` 逐字节一致，对 PySCF FFTDF 与 KMP2/KRPA 对拍至 `<= 1e-13 Ha`）。实测显示在 MgO 中冻结 Mg 半芯（`frozen=4` 或 `5`）并不能消除其大壳层相消（原点壳层由 `131.78` 增至 `207.52 Ha/cell`）。
- **无权 GPU 建核的 $`k`$-FFT 互相关优化**：默认无权 GPU 路径通过沿 $`k`$ 网格的 $`O(N_k\log N_k)`$ FFT 互相关与实 AO 共轭对称性，使 $`4^3\text{–}5^3`$ 硅无权 GPU `Factors.build` 提速 **2.15×–3.21×**（超 1/4 可用显存自动回退逐 $`q`$）。

![随插值点数增加，硅 dRPA 与 SOSEX 的相邻档位能量变化](benchmarks/convergence.png)

插值点数从 312 增至 416 时，普通选点下的 dRPA 与 SOSEX 相邻变化幅值分别为 0.055 与 0.035 meV/atom。完整扫点数据见 [Si 与 LiH 扫点表](benchmarks/convergence.csv)。

### 虚频 Woodbury、Nyström 低秩振幅与光学 $`q\to 0`$ 诊断

令 $`R_\omega=(D^2+\omega^2 I)^{-1}U`$ 且 $`\Pi_\omega=2U^\dagger D R_\omega`$（开壳层按自旋求和），由矩阵行列式引理与 Woodbury 恒等式可得：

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

仓库另提供可选的**兼容 GTH 非局域赝势的 $`q\to 0`$ 光学头/翼项诊断**（[`kisdf_rccd/long_wavelength.py`](kisdf_rccd/long_wavelength.py)，`eos`/`scan` 追加 `--q0`，默认关闭）：通过三轴移位占据投影子导数 $`D_{ia}^{\hat e} = -\partial_{\hat e} P_{ia}`$ 构造偶极极限矩阵元（Schur 补与全增广对数行列式吻合至 `1.12e-16 Ha/cell`）。由于在 $`2^3\text{–}5^3`$ 粗网格上用常值光学极限填满整个缺失微元会高估粗网格贡献（将 Si 312 点 `3³,4³ → 5³` 外推余差从 `−16.39` 扩大至 `−21.87 meV/atom`，同时测出 `5³` 下 SOSEX 光学极限贡献实为 `+2.10 meV/atom`），因此保持**默认关闭**，作为显式诊断工具使用（[先前光学极限报告](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/6b68308569400257352b3a467a93dadbc585cb1e/REPORT.md)）。

### 单次 FFT 周期 SOSEX 与谱截断

对小矩阵 $`F^\dagger F=Q_f\mathrm{diag}(\sigma_j^2)Q_f^\dagger`$ 做对角化，保留 $`FQ_f`$ 中满足 $`\sigma_j\ge\tau\sigma_1`$ 的列（开壳层按自旋通道分别收缩）。对每个保留列 $`f`$ 定义：

```math
C_k(r,s)=\sum_{ia}o_{ki}(r)^* f_{kia} v_{k+q,a}(s).
```

在 $`n^3`$ 网格上对动量执行不归一化正向 FFT，利用交换动量转移 $`-k-l-q`$ 直接完成收缩：

```math
E_{x,q}=\frac{1}{2N_k^2}\mathrm{Re}
\sum_{f,g,r,s} e^{-2\pi i g\cdot q/n}
\widehat C_{-g}(r,s)^* \widehat V_g(r,s) \widehat C_g(s,r).
```

核变换 $`\widehat V_g`$ 预先缓存，代码同时保留双 FFT 卷积与显式稠密交换路径以供对拍。

### 插值基上的 Laplace–Galerkin 振幅和 SOSEX

[Laplace–Galerkin 求解器](kisdf_rccd/convolution.py)原生支持 NumPy 与 CuPy 版 `Factors`（按 `xp = factors.xp` 自动分派），同时支持闭壳层与共线自旋非限制开壳层（要求各同自旋间接带隙为正）。所有转移共用 $`m`$ 个虚时间节点，由自旋求和矩 $`M_j(s) = \sum_\sigma R_\sigma^\dagger D_\sigma^j e^{-sD_\sigma} R_\sigma`$ 一次求得单个共享振幅核心 `Z[q,t,I,u,J]`：

```math
\begin{aligned}
R^q_{kia,I} &= o_{ki}(I)\,v_{k+q,a}(I)^*, &
W_t^q &= e^{-\tau_t D_q}R^q,\\
M_j^q(s)&=R^{q\dagger} D_q^j e^{-sD_q}R^q, &
T_q &\approx W^q Z_q W^{q\dagger}.
\end{aligned}
```

对每个时间和，用占据态与虚态传播子的 FFT 互相关一次得到所有转移的 $`M_0`$ 和 $`M_1`$，正交化后调用 `direct.closed` 求解投影 Riccati 方程。跨 9 组 Si/DZVP 组合（$`2^3\text{–}4^3`$、$`P=104\text{–}208`$），**6 个共享 Laplace 节点**即可将总能压至相对各自拟合稠密解 **0.041 meV/atom** 以内。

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

[SOSEX](kisdf_rccd/sosex.py) 已对 $`q`$ 取平均，在开壳层下按自旋通道分别收缩并共享核与核心变换。`prepare(...)`、`shells(...)` 与 `exchange(...)` 的核心选项如下：

- **更紧致的 Gram 收缩截断上界（`bounds="gram"`）**：先通过 $`M_0(q, \tau_u + \tau_v)`$ 收缩右侧一条跃迁线再取范数，将硅上的保守截断上界收紧 **30×–2,800×**，并把 $`2^3`$ SZV 独立核漂移从 `4.12e-6` 降至 `4.01e-9 Ha/cell`。
- **多位移批处理 cuFFT 与对称性守卫（`workspace_bytes`）**：CUDA 路径将至多 4 个位移与点块合批（默认临时显存预算至多 2 GiB，可通过 `workspace_bytes` 下调），采用连续尾维原地 cuFFT 与单次 `cuBLAS GEAM` 转置。相反位移 $`(R,-R)`$ **仅**在动量空间张量经精确校验全实或偶对称时合并——仅有时间反演对称性只能证明单个 $`C_R^*=C_R`$，**不足以**推出 $`E_{-R}=E_R`$。
- **单精度内层 FFT（`fft_precision="fp32"`，带自动相消护栏）**：仅将内层 3D FFT 工作数组降为 `complex64`，保持 `moments`、核心求解与矩阵乘法全 FP64（默认仍为 `"fp64"`）。在 Si、BN、SiC 上可带来 **1.15×–1.56×** 提速且 SOSEX 偏差低于 0.02 meV/atom。类型转换前执行约 `0.5 ms` 的轻量尺度检查（开壳层按自旋求和）估算 $`s = \varepsilon_{32}\sqrt{N_k}\,mP^2\,r(O)^2 r(A)^2 r(V) r(Z) / 4`$：当 $`s > 10^{-4}`$（如 MgO 或低点数 LiH）时自动发出 `RuntimeWarning` 并回退到 FP64（实际生效精度见 `Exchange.fft_precision`，详见[病态诊断与护栏报告](benchmarks/conditioning.md)）。

| ISDF 拟合后的步骤 | 固定单胞、插值点数和时间网格时的开销 |
|---|---|
| 求出全部振幅核心，插值点数为 $`P`$ | 时间 $`O(N_k\log N_k)`$，存储 $`O(N_k m^2 P^2)`$，每个转移的求解维数至多为 $`mP`$ |
| 一条占据线保留 $`L`$ 个位移 | $`O(L N_k\log N_k)`$，全量求和时 $`L=N_k`$ |
| [三条传播子同时截断](kisdf_rccd/sosex_local.py) | 固定半径时部分 DFT 为 $`O(N_k)`$，另需收缩 $`L^3`$ 个位移三元组 |

## 量子嵌入

三条量子嵌入路线统一构建在共享的 `Factors.build(..., all_pairs=True, targets=...)` k-ISDF 底座上（[完整统一 V100 报告](REPORT.md)）。

### WFT-in-dRPA(SOSEX)（`kisdf_rccd/embedding*.py`）

[`embed(...)`](kisdf_rccd/embedding.py) 支持自旋分辨 Löwdin DMET Schmidt 浴及可选 MP2-BNO / dRPA-BNO 扩浴，将分子四中心积分或周期全轨道对 k-ISDF 积分投影到局域簇上，按无双重计数减法公式计算嵌入能量：

```math
E_{\mathrm{emb}}^{L}=E_{\mathrm{EXX}}+E_{\mathrm{corr,full}}^{L}
+\sum_F\left(E_{\mathrm{corr},F}^{\mathrm{WFT}}-E_{\mathrm{corr},F}^{L}\right),
\qquad L\in\{\mathrm{dRPA},\,\mathrm{dRPA+SOSEX}\},
```

其中 `WFT` 可选 `"CCSD"`、`"CCSD(T)"` 或 `"FCI"`，与低级环求解器严格共用同一活性 Fock 算符与参考行列式（含无跃迁/全满自旋通道下的跃迁密度投影 FCI 与冻结旁观自旋三激发处理）。全空间精确极限测试对拍 PySCF 分子与周期超胞参考至 **`<= 5.7e-14 Ha`**（减法残差 `<= 1.22e-15 Ha/cell`）。

- **PBE 轨道开壳层 O₂ 解离（`def2-SVP`）**：纯 `dRPA + SOSEX` 相对同轨道全 `CCSD(T)`（`4.716 eV`）低估 `−0.803 eV`；在 MP2-BNO 阈值 `0.001` 下将 `CCSD(T)` 嵌入 `dRPA + SOSEX` 后解离能恢复至 **`4.745 eV`（仅偏 `+0.029 eV`）**。
- **周期晶体（$`2^3`$ 网格、GTH-SZV、96 个全轨道对插值点，对拍全周期 `FFTDF KCCSD`）**：在 LiH、Si、BN、SiC 上，最小浴平均绝对误差从纯簇投影 `CCSD(T)` 的 **291.30 meV/atom** 降至 `in dRPA` 的 **39.34 meV/atom**；首档 BNO 扩浴叠加 `dRPA + SOSEX` 后进一步压低至 **7.88 meV/atom**，且运行速度比全周期 `KCCSD` 快 **3×–11×**（继续扩浴后会显现相对 `KCCSD` 的 `−35` 至 `−47 meV/atom` 三激发差异与 `0.3–2.0 meV/atom` 有限秩拟合偏移，详见 [REPORT.md](REPORT.md)）。

![分子嵌入相对全空间 CCSD(T) 的误差](benchmarks/embedding_molecules.png)

![周期晶体嵌入相对全周期 FFTDF KCCSD 的误差](benchmarks/embedding_periodic.png)

### 约束随机相近似 cRPA（`kisdf_rccd/crpa.py`）

[`LocalSpace.from_mf`](kisdf_rccd/crpa.py) 与 [`interactions`](kisdf_rccd/crpa.py) 通过对正定介电矩阵 $`I+\Pi_r(q,i\omega)`$ 做 Cholesky 分解，以单动量单频率 $`O(P^3)`$ 的代价求取裸与 cRPA 屏蔽局域相互作用张量 $`W_r^{\mathcal A}(i\omega)`$，全程不求 $`V_q^{-1}`$。在简并 Bloch 能带子空间内，`_projector` 对 $`BB^\dagger`$ 做厄米本征分解实现规范无关投影，且 `interactions` 在同一库仑根基下先合并正向（$`q`$）与反向（$`-q`$）极化率再解 Dyson 方程，将简并旋转规范漂移压至 **`<= 3.5e-18 Ha`**，并把 MgO 屏蔽张量交换对称偏差 $`|W_{0011}-W_{1100}|`$ 压低至 **`2.54e-30 eV`**。

- **精确极限与 FFTDF 对拍**：空活性窗口与全活性窗口分别与全 dRPA（差值 `0 Ha`）和裸相互作用 $`V`$（差值 `0 Ha`）严格吻合；在 Si、BN、SiC、MgO（$`2^3`$ GTH-DZVP、局域 p 壳层）上，`P=384` 加权 `k-ISDF cRPA` 相对独立全网格 `FFTDF cRPA` 全部 81 个四指标张量分量的最大误差仅 **`0.385 meV`**。
- **静态屏蔽幅值与诚实局限**：$`4^3`$ 网格下静态 cRPA 将在位 $`U(0)`$ 屏蔽 **61.5%–69.2%**（Si `7.22 → 2.22 eV`、BN `14.78 → 5.68 eV`、SiC `12.12 → 4.03 eV`、MgO `17.94 → 6.91 eV`；三重态 O₂ `31.21 → 21.20 eV`），并随虚频 $`\omega\to\infty`$ 平滑回升至 $`U_{\mathrm{bare}}`$。但在 10 组 H₂/LiH 分子活性空间 FCI 测试中，直接把静态 $`W_r(0)`$ 代入固定 Fock 有效哈密顿量反而使单重态–三重态能隙 MAE 从 **474 升至 623 meV**——印证静态 cRPA 更适合研究模型参数与频率色散，分子定量能量仍需频率依赖自能或减法 WFT-in-dRPA。

### GPU 周期 DMET（`kisdf_rccd/gpu_dmet.py`）

[`gpu_dmet.kernel`](kisdf_rccd/gpu_dmet.py) 在 CuPy 上完成 Löwdin / meta-Löwdin 局域化、Schmidt 浴构造（电荷匹配时自动校验原胞片段无重叠完整划分）、全轨道对 k-ISDF 拟合、无需 $`k`$ 三元表的 $`L_q^\dagger V_q L_q`$ 局域积分收缩以及 HF 环境投影，仅把小型杂质哈密顿量交给 PySCF（`RHF`/`MP2`/`CCSD`）并通过 `brentq` 匹配全局化学势：

```python
import cupy as cp
import numpy as np
from kisdf_rccd import gpu_dmet

fragments = [np.arange(lo, hi) for lo, hi in mf.cell.aoslice_by_atom()[:, 2:]]
result = gpu_dmet.kernel(
    mf,
    mesh,
    fragments,
    24 * mf.cell.nao,
    cp,
    solver="CCSD",
    weighted_fit=True,
    target=mf.cell.nelectron,
)
```

| 晶体 | $`k`$ 网格 | CPU `FFTDF` (ms) | GPU 拟合+变换 (ms) | 积分阶段加速 | 宿主机峰值 RSS vs. CuPy 池 (MiB) | 含拟合 HF 单次 CCSD 偏差 (meV/atom) |
|---|---:|---:|---:|---:|---:|---:|
| Si | 3³ | 1,619 | 180 | 9.03× | 833 vs. 273 | — |
| Si | 4³ | 4,797 | 293 | 16.41× | 2,158 vs. 383 | — |
| Si | 5³ | 12,470 | **445** | **28.04×** | 6,812 vs. 532 | +0.333 |
| BN | 4³ | 6,759 | 333 | 20.32× | 2,164 vs. 383 | — |
| BN | 5³ | 16,255 | **467** | **34.78×** | 6,815 vs. 532 | +3.235 |

- 在 $`2^3\text{–}3^3`$ 网格、每 AO 24 个插值点下，固定总 HF 时的 CCSD 偏差不超过 **`0.023 meV/atom`**（含拟合 HF 为 `0.06–0.87 meV/atom`），18 组化学势电荷匹配全部收敛至 `4.1e-12` 电子以内。在 64 原子显式 Γ 点硅超胞（`P=1024`）上，GPU 拟合加变换耗时 `2.47 秒`（峰值池 `6.81 GiB`），对比 PySCF `GDF` 为 `243.5 秒`（单片段 `FFTDF` 为 `0.84 秒`）。
- 针对大局域收缩块（32 条嵌入轨道、1,024 轨道对列），仅把两步局域 GEMM 切为 **FP32** 可稳定提速 **1.50×–2.06×** 且 CCSD 偏差 **`<= 0.0027 meV/atom`**；单切片 FP16 Tensor Core 在 `P=1024` 虽可达 **4.09×**（`19.57 TFLOP/s`），但小点数下误差达 `1.19–3.09 meV/atom`。

![Si、LiH 与 BN 的局域积分与 DMET 能量收敛曲线](benchmarks/dmet_convergence.png)

![不同数值精度下局域 GEMM 耗时与 CCSD 能量偏差](benchmarks/dmet_precision.png)

## 数值精度校验与开壳层基准

以下双精度闭壳层校验涵盖 [RHF/def2-SVP 分子](benchmarks/precision.csv) 与 $`2^3`$ 网格上的 [周期 GDF 体系](benchmarks/periodic.csv)（单位：每分子或每原胞 Hartree）：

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

在**开壳层分子与反应能基准**（[`benchmarks/open_molecules.csv`](benchmarks/open_molecules.csv)、[`benchmarks/open_reactions.csv`](benchmarks/open_reactions.csv)，`def2-SVP`、PBE 轨道对比 `UCCSD(T)`）中：

- **单电子自相互作用精确清零**：`H` 与 `H₂⁺` 的 `dRPA + SOSEX` 精确抵消为 `0`（总能偏差由 `−13.03 / −22.05` 降至 `+0.02 / +0.54 mHa`，残余微小差异源于 PBE 与 HF 单电子轨道差别）。
- **反应能表现**：在 H₂O 垂直电离能（`12.067 eV`）、O₂ → 2 O（`4.718 eV`）与 OH → O + H（`4.182 eV`）上，PBE 轨道的 `EXX + dRPA` 达到 **MAE = 0.135 eV**（对比 PBE `0.805 eV` 与 UMP2 `0.228 eV`），加入标准 SOSEX 后 MAE 升至 **0.349 eV**（因 SOSEX 将 O₂ 解离能拉低 `−0.595 eV`，可由上方 WFT-in-dRPA+SOSEX 修正）。
- **稀有气体晶体**（[`benchmarks/rare_gas.csv`](benchmarks/rare_gas.csv)，GTH-DZVP）：dRPA 给出显著范德华吸引（`+18.6` 至 `+57.2 meV/atom`），但受紧凑双 ζ 基组与有限尺寸（Ar 在 `2³→3³` 偏移 `93.4 meV/atom`）限制，Ne 结合能为 `6.58 meV/atom`（参考 `26`），Ar 仍未束缚（`−29.13` vs. `88`）。

## V100 实测

GPU 基准在 [Open-SAI 集群](https://www.open-sai.com/?lang=en-US) 的单张 Tesla V100-SXM2 16 GiB 上运行，软件环境为 PySCF 2.15.1、NumPy 2.x、SciPy 1.13–1.18 与 CuPy 13.6.0。除另行说明外，周期算例均使用 PBE 轨道、GTH-PBE 赝势与 $`21^3`$ 实空间网格。计时均为预热后的单次同步墙钟时间（`Factors.build` 对照取 3 次中位数）。

#### Tesla V100 CUDA 实测基准（`convolution` + `sosex`，拟合后阶段）

传入 CuPy 版 `Factors`（`xp=cupy`）即可将全转移 FFT 矩、投影 Riccati 求解与批处理 SOSEX 收缩全程留在 GPU 上执行。以下为单张 16 GiB Tesla V100（默认 `s_tol=1e-10`、完整壳层、硅原胞 PBE/GTH-PBE、21³ 网格、固定无权 ISDF 拟合；详见[量子嵌入统一报告](REPORT.md)、[开壳层与光学极限报告](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/6b68308569400257352b3a467a93dadbc585cb1e/REPORT.md)、[批处理与多材料报告](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/f018c4efc7d72d02cdb87bffee1598bfca308bfe/REPORT.md)及[早期 CPU 与 Tensor Core 实证](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)）的实测结果：

| 基组 | $`k`$ 网格 | $`P`$ | 节点数 | CPU (s) | V100 FP64 (s) | 批处理较 `421b333` | V100 `FFT32` (s) | `FFT32` 较 `421b333` | FP64 能量差 (Ha/cell) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GTH-DZVP | 3³ | 104 | 2 | 35.397 | 1.452 | 1.08× | 1.275 | 1.04× | 1.39e−17 |
| GTH-DZVP | 4³ | 104 | 2 | 167.099 | 7.601 | 0.96× | 5.736 | **1.15×** | 5.55e−17 |
| GTH-DZVP | 4³ | 208 | 2 | — | 54.678 | 1.08× | 39.744 | **1.24×** | 1.11e−16 |
| GTH-DZVP | 5³ | 48 | 2 | 65.233 | 3.925 | **1.37×** | 3.104 | **1.25×** | 1.39e−17 |
| GTH-DZVP | 5³ | 104 | 2 | — | **28.400** | **1.74×** | **20.605** | **1.48×** | 0 |

- **周期自旋极化 `KUKS` V100 实测**：在模型三重态 O₂ 分子晶体（`7α + 5β`、`2×2×1` 网格、`P=72`、`weighted_fit=True`）上，6 个 Laplace 节点相对稠密拟合误差低至 **`5.27e-10 / 2.50e-8 Ha/cell`**（dRPA / SOSEX），总耗时仅 **0.34 秒**（`211 MiB` 显存池）；周期 `H₃`（`2α + 1β`）稠密 CPU、Galerkin CPU 与 Galerkin V100 三方对拍差 `< 2e-15 Ha/cell`。
- **为何实测后刻意不把 FP16 Tensor Core 纳入 SOSEX 主路**：同款 V100 上实锤触发 `HMMA.884.F32.F32` 后，尽管 `4096×4096` 稠密复数方阵可达 **9.41×**（`56.1 TFLOP/s`），但全部五组硅 SOSEX 实测端到端均变慢（单切片 `0.80×–0.93×`、双切片 `0.67×–0.82×`），因为内层 3D FFT 占 **49.6%–72.0%** 耗时、SOSEX 矩阵乘输出仅 $`N=N_{\mathrm{occ}}=4`$ 列（约 `2 FLOP/byte`），且高秩低精度 `moments` 在 $`1/\sqrt{\lambda}`$ 正交化后出现负投影能隙（[完整证据](https://github.com/Stardust0831/kisdf-rccd-sosex/blob/421b333/REPORT.md)）。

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

**一阶有限尺寸余差仍然可见。** 在 5.44 Å 处，用 $`3^3`$ 与 $`4^3`$ 外推预测实测 $`5^3`$ 总能仍有 −16.39 meV/atom 偏差（EXX −17.37、其余参考能 −11.27、dRPA +12.27、SOSEX −0.016 meV/atom）。用一半点数的逆能隙加权拟合复跑五体积状态方程（156 点对比 312 点，[`benchmarks/si_eos_weighted.csv`](benchmarks/si_eos_weighted.csv)）后，该余差几乎不变（−16.35 meV/atom），同时各网格曲线形状吻合至 0.742 meV/atom 以内；追加常值光学极限 `--q0` 修正后 312 点余差变为 −21.87 meV/atom，说明粗网格下需对缺失微元做径向/子网格积分而非单点光学极限。基组、实空间网格、温度与零点振动效应同样有待进一步评估。

## 运行周期算例

请安装与本机 CUDA 运行时匹配的 CuPy 版本（例如 CUDA 12 可运行 `python -m pip install -e '.[cuda12]'`）。可在合适硬件上独立运行以下命令，第一条仅需 CPU，用于生成可复用的 PBE 轨道缓存：

```bash
mkdir -p orbitals
python -m kisdf_rccd.reference LiH szv 2 orbitals
python -m kisdf_rccd.bench Si dzvp 3 orbitals 4,8 32 compressed dense
python -m kisdf_rccd.scan Si 4 orbitals 4,8,12,16 0 sweep
python -m kisdf_rccd.scan Si 4 orbitals 8 0 pareto
python -m kisdf_rccd.eos 5.44 5 6 0 0.01 25 --weighted-fit
```

网格参数为单轴点数，比例参数乘以 AO 数决定目标插值点数。扫点与 EOS 命令中的权重标志 `0` 表示普通轨道对权重、`1` 表示逆能隙加权；追加 `--weighted-fit`、`--frozen <n>` 或 `--q0` 可启用逆能隙加权最小二乘拟合、冻结芯轨道或光学极限诊断。EOS 依次接受晶格常数、网格大小、选点比例、权重标志、SVD 阈值与实空间网格尺寸。GDF 参考脚本调用了 [PySCF KMP2](https://pyscf.org/_modules/pyscf/pbc/mp/kmp2.html) 内部接口，因此依赖范围限定在对应 PySCF 版本区间。

## 适用边界与开放问题

- 当前周期实现假定有能隙的共线行列式参考（闭壳层或各向自旋占据数恒定的自旋非限制开壳层）、时间反演对称以及有序的 Γ 中心 PySCF 网格，金属与非共线体系尚待拓展。
- 在 $`2^3\text{–}5^3`$ 粗网格上，常值 $`q\to 0`$ 光学极限并不能系统改善有限尺寸外推；在缺失的 $`q=0`$ 微元内做子网格/径向积分仍是后续值得推进的改进方向。
- 静态 cRPA 固定 Fock 活性空间会劣化分子单重态–三重态能隙，定量分子计算仍建议采用频率依赖自能或减法 WFT-in-dRPA。
- 更紧凑的有理探测空间或新的闭式分解能否直接刻画不等能隙引入的振幅方向？[测试集](tests/test_rccd.py)已包含一个小型有理 Krylov 示例。

本项目采用 [Apache-2.0](LICENSE) 开源协议。
