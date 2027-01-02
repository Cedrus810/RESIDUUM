# RESIDUUM 独立代码审查

范围为当前工作区 C ABI、运行时、精度决策、实数及复数和批量路径、部分 CUDA 内核、拦截层、df64 与精度验收。按调用链抽查，未逐行覆盖所有模板、实验、第三方代码。未改仓库。CPU Release 开启 GMP/MPFR oracle，CTest 17/17，另跑 tests/common/test_df64_bounds.py 2/2。没有运行 CUDA、GPU 基准或故障注入。以下位置相对 /path/to/residuum。解包后在本机执行 bash repro.sh，原始记录见 evidence.txt。

## 优先处理

1. **预编码失败重试会改变精度语义**。include/residuum/contract.h 21–25 指定默认精度下 prepared 使用 NativeCompat。src/blas/gemm/dgemm.cu 765–772 清空 pa、pb 后递归调用 run_sync，667–686 由当前指针决定是否允许采样，原始调用的 prepared 身份丢失。默认契约、无 tuning、空间充足时可触发。建议把允许采样作为原始调用属性，重试只替换数据来源。
   
   sample.cpp 中 A 为 129×2，前 128 行 [1,1]，末行 [1,2^-70]，B 为 [0,1] 的列向量，预编码 B。sample_vector 在本例只看前 128 行，按 product_stats.cu 284–329 解析得到 pairs=128、unresolved=0、noise_a=1、noise_b=2，手工填入 CPU 统计结构。项目 planner 对 B 自身选 s=2、q=7，三窗口下 prepared 仍拒绝。直接用三窗口 NativeCompat 选 s=19、qa=72，整数参考返回 2^-70。重新采样选 s=15、qa=57，整数参考返回 0。CPU 验证了分支条件、计划和数值，未执行 GPU prepared API。普通 NativeLevel 允许样本外误差。建议 GPU 回归同时测试普通、准备 B 后重试、显式 NativeCompat 和关闭原生回退。
2. **证明状态混淆**。src/runtime/runtime.cu 421–443 按非原生路径或固定计划的 ok 位设置 proved，src/runtime/api.cu 489–491 原样暴露。guard/guard.cu 12–19 对采样也用同一个 ok。默认采样通过即可返回 contract_proved=1。即便上述末行误差达到整个绝对积和，也不能从该位识别估计。应分别报告估计、证明、原生和未提交，并记录实际采取的契约。关闭原生回退本身不会要求全矩阵证明。
3. **异常后可能重复更新 C**。src/runtime/runtime.cu 172–183、230–244 在提交乘法之后才向 uses 向量添加事件。首次在新流使用 prepared 时 push_back 可抛 bad_alloc。src/runtime/trace.h 22–54 的事件与标记向量也会在分块计算过程中增长。src/runtime/api.cu 79 将异常统一翻成 ALLOC_FAILED，与 include/residuum/blas.h 的 C 未变保证冲突。src/interpose/cublas/interpose.cpp 416–423 遇到此状态可以调用原生重做，若部分块已提交且 beta 非零会重复应用。拦截器的风险来自 trace 分配，拦截器本身没有使用 prepared。建议预分配，进入提交区后异常统一返回 EXECUTION_FAILED，确保异常清理仍记录完成事件。需注入分配失败验证。
4. **跨句柄共享 prepared 的并发风险**。src/runtime/prepared.h 29 和 runtime.cu 172–183 直接遍历并修改同一个 uses 向量，两个独立句柄同时使用同一对象时可能发生数据竞争。公开头只限制同一 handle 不可并发。需同步事件表或明确禁止这种共享，并在两流同设备上验证。释放与使用并发不在本判断内。

## 验收与数值边界

5. **误差指标漏报**。benchmarks/gemm/sample_error.cpp 35–83。bench.cpp 实测 DBL_MAX × 1 返回 0，向上 nextafter 得 Inf，ULP 和 contract_ratio 均为 0，elem 仍为 1。0 × 1 返回 1 时 ULP 与 elem 都为 0，contract_ratio 正确报 Inf。RMS 同样跳过零分母。应显式检查结构零、最大有限数、非有限参考值，并保持四个指标一致。tests/gpu/test_contract.cu 167–170 也直接跳过所有非有限输出，应先验证参考值确实会溢出。未发现依据表明已有常规分布的跑分受到上述极值影响。
6. **df64 测试吞掉 NaN**。tests/common/test_df64.cpp 使用 fmax 聚合。临时副本中仅将随机 exp 返回值替换为 NaN，十万次全部无效仍打印零误差和 PASS。先逐项检查有限性再汇总。
7. **df64 表示不唯一导致比较错误**。include/residuum/df64.cuh 119–144、210–218。check.cpp 实测 x=1+3×2^-25，直接构造与分项相加转回 double 完全相等，但前者小于后者。to_float 只取 hi，前者返回 1。建议统一规格化或按值比较，补跨表示比较和 NaN 无序测试。
8. **df64 边界**。同文件 139，INT_MAX 先舍入成 2^31，再转 int，UBSan 报浮点转整数越界和有符号减法溢出。建议扩大残差计算类型。exp(88.5) 返回 Inf，参考 2.72309e38 仍在正常 FP32 范围。exp(-89) 返回零，sqrt(-1) 返回零。应区分有效区间、截断约定和域错误。极小 double 输入也会退化为单 float，此点不推翻已限定范围的离线误差证明。

## 接口与长时间运行

9. **失败后仍能取旧计划**。src/runtime/api.cu 181–217、452–460、519–530。先成功 DGEMM，再传空 alpha，早退只更新错误消息，called/path/last 仍属于上次成功，get_plan_info 不报 PATH_NONE，get_plan 还能返回旧计划。应在每次 BLAS 入口统一清理上次状态，区分未提交与已提交调用。另有 pairwise 或 scaled_k 计划可导出但 certify.cpp 18、45 拒绝固定执行，建议导出即报不支持。
10. **工作区数字低估**。src/blas/gemm/dgemm.cu 80–104、679、805–814、1059–1076 与 src/blas/batched/dgemm_batched.cu 209–216。head 独立分配且不计入 workspace_limit，固定计划还需一至两份 C 暂存，诊断只报布局。普通 NN 的 8192³ 案例仅 A 行分段统计即 8192×128×24 = 24 MiB。应区分计划正文、瞬时峰值和池保留量。src/blas/gemm/dgemm.cu 575 的 shortest 也漏计初始及拆分后的短尾段。
11. **长期缓存增长**。src/dispatcher/planner/planner.h 152、src/blas/gemm/dgemm.cu 411–418、475、src/runtime/runtime.cu 600–606、649–668。两份 prepared 的证明统计以递增 generation 为键，释放 prepared 不会删除旧键。持续创建两侧对象且命中下界计算的长寿命句柄会保留失效条目。建议限制缓存容量并验证释放后稳态占用。
12. **基准续跑可能跳项**。benchmarks/gemm/bench_protocol.cu 239–265。前缀键没有实数或复数标识，失败行和截断行也算完成。同一路径同参数切换 z 时重名方法会跳过。建议加入类型与配置标识，校验完整性并区分失败与成功。尚未核实历史 CSV 有混用。

先锁定 prepared 反例和诊断语义，再做故障注入与并发验证。现有证据没有证明显式 NativeCompat 的整数乘法或 CRT 重建算法出错。
