# Mini Model Predictive Control（迷你模型预测控制）

**从零开始、零依赖的 C 语言实现**，涵盖模型预测控制（MPC）的完整理论体系——包括线性、非线性、显式、经济、随机、鲁棒、分布式及实时迭代 MPC。每个模块将教科书中的控制理论公式转化为可运行的 C 代码，桥接高级控制理论与实际工程实现。

## 子模块

| 子模块 | 主题 | 参考课程 |
|--------|------|----------|
| [mini-linear-mpc](mini-linear-mpc/) | 线性 MPC、状态空间动态、约束公式化、QP 求解、滚动时域、终端代价 | ETH 151-0660, Stanford AA203 |
| [mini-nonlinear-mpc](mini-nonlinear-mpc/) | 非线性 MPC、多重打靶法、直接配点法、OCP 建模、代价函数（二次/经济/绝对值） | ETH 151-0660, MIT 6.832 |
| [mini-explicit-mpc](mini-explicit-mpc/) | 多参数二次规划、分段仿射（PWA）控制律、多面体区域划分、区域搜索 | ETH 151-0660, Stanford AA203 |
| [mini-economic-mpc](mini-economic-mpc/) | 经济 MPC、耗散性理论、高速公路性质、渐近平均性能、瞬态最优性 | ETH 151-0660, Oxford B4 |
| [mini-stochastic-mpc](mini-stochastic-mpc/) | 机会约束、场景树、随机代价评估、风险度量（CVaR）、不确定动态 | ETH 151-0660, Stanford AA203 |
| [mini-tube-based-robust-mpc](mini-tube-based-robust-mpc/) | 管状鲁棒 MPC、最小鲁棒正不变集（mRPI）、辅助反馈、约束紧缩 | ETH 151-0660, Oxford B4 |
| [mini-distributed-mpc](mini-distributed-mpc/) | 分布式 MPC、多智能体优化、基于 ADMM 的协调、一致性约束、耦合动态 | ETH 227-0224, MIT 6.832 |
| [mini-real-time-iteration](mini-real-time-iteration/) | 实时迭代（RTI）、缩合算法、多重打靶离散化、灵敏度计算、控制空间 QP | ETH 151-0660, ETH 227-0216 |

## 设计理念

- **零外部依赖** — 纯 C（C99/C11），仅使用 `libc` 和 `libm`
- **模块自包含** — 每个目录自带 `Makefile`、`include/`、`src/`、`examples/`、`demos/`、`tests/`
- **理论到代码的映射** — 每个模块包含 `docs/` 目录，内含课程对齐说明与文献引用
- **实用演示程序** — 直流电机、四旋翼、化学反应器及各类 MPC 基准问题的演示

## 构建方式

每个模块相互独立。进入模块目录后运行：

```bash
cd mini-linear-mpc
make all    # 构建全部
make test   # 运行测试
```

需要 **GCC** 和 **GNU Make**。

## 项目结构

```
mini-model-predictive-control/
├── mini-linear-mpc/               # 线性 MPC：约束、QP、滚动时域
├── mini-nonlinear-mpc/            # 非线性 MPC：打靶法、配点法、OCP 建模
├── mini-explicit-mpc/             # 显式 MPC：多参数 QP、PWA 控制律、区域搜索
├── mini-economic-mpc/             # 经济 MPC：耗散性、高速公路性质、平均性能
├── mini-stochastic-mpc/           # 随机 MPC：机会约束、场景树、风险度量
├── mini-tube-based-robust-mpc/    # 管状鲁棒 MPC：mRPI 集、约束紧缩
├── mini-distributed-mpc/          # 分布式 MPC：多智能体、ADMM 一致性、耦合
└── mini-real-time-iteration/      # 实时迭代（RTI）：缩合、灵敏度、快速 QP
```

## 许可证

MIT
