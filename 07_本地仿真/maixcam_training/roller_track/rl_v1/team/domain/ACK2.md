# ACK2 — domain 第二轮返工接单

> 状态：**接单，开始改代码**。只写 `team/domain/`。无 shell，全部用内建文件工具；
> 不读凭据/无关内容，不联网，不改系统，不跑训练，不碰其他组或集成目录。
> 主控执行测试；本文件与最终 REVIEW2.md 均不声称已实测。

## 本轮要求 → 落点

1. **1024 环境重置优化**：消除 `env_ids.tolist()`、消除每次 reset 的重复分配
   （几何索引/list/dict 重建、ledger 静态键重复赋值、env_ids 反复转换）。
   → 在 env 上一次性缓存几何索引张量与静态账本键；重置路径只做张量采样与原地写。
2. **轮轴与路面独立采样**：路面 μ 与轮轴阻力各自独立档位（新增 `bearing_level`，
   默认独立于 `level`）与独立随机抽样；验证时显式拒绝“轮轴值照抄路面值”的耦合。
3. **干湿交替混合批次**：`mix` 支持同批次内多个路面 band（如干/湿），按 env 分组
   交替（每个 env 每次 reset 轮换 group），并记录每组样本，供 1024 环境混合训练。
4. **单测**：部分 reset（只改被 reset 的世界）、防串扰（组间/路面-轮轴/未 reset 世界）、
   混合批次轮换、无 host `.tolist()` 的回归检查。
5. **交付** `REVIEW2.md`：实际修改、主控复现步骤、剩余风险。

## 约束遵守

- 只动 `domain.py`、`test_domain.py`、`README.md`、`STATUS.md`、`ACK2.md`、`REVIEW2.md`。
- 不改变执行器额定上限；不虚报实测；分小块写（单次写 ≤120 行）。

## 立即执行顺序

1. `domain.py`：DomainPlan 增加 `bands` / `bearing_level` / `alternate`；
2. 重置事件改为张量索引 + 分组交替 + 一次性账本缓存；
3. `verify_domain` 增加混合组与轮轴独立性检查；
4. `test_domain.py` 更新既有用例并新增部分 reset/防串扰/性能回归；
5. `README.md` + `STATUS.md` + `REVIEW2.md`。
