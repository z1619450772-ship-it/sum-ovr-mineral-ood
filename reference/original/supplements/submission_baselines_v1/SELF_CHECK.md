# P2-A自检与脚本交付记录

日期：2026-10-14（北京时间）。对象：两个真实ID微调种子的经典/OE开发对照，最终测试关闭。

## 实际通过的检查

- Bash语法与五个Python文件AST语法检查通过。
- 20项单元测试通过：分数方向、global kNN暴力距离/分块/尺度一致、零范数拒绝、Maha直接二次型/平移一致、拟合角色隔离、ViM pseudo-origin/alpha/虚拟logit、实际源目录、旧样本/Teacher匹配、按分数单位的回放容差、OE目标/旧训练器逐位更新一致、恢复optimizer及错误Teacher身份拒绝、预算与两种子统计、完成不自动晋级。
- 完整开发预检通过：两Teacher实际参数与ID-only身份、两种子P1来源/源码/产物、Train-ID90,770/辅助21,489/Calibration-ID5,698，以及六个seed/fold单元的审计与评价paths/names匹配。
- 旧seed2027经典后处理与两种子OvR的完整指标回放通过；旧seed2027末层/等权OE全部MSP/Energy、固定/原生分类的分数与指标回放通过；旧25轮/8,875步和逐epoch配对ID/辅助流一致。
- 修订后真实GPU技术smoke成功：760个开发技术样本，每seed统计拟合bank576；新seed3407六头各1轮/18步，旧头25轮。核心流程约55.7秒（不含前置单测/来源构造）。
- 成功目录：mineral_ftof/results/submission_baselines_dev_v1/smoke_4f9973d5af9a889a。
- 564个产物、11个本轮/入口/spec/核心源文件及51条祖先源码记录核验通过。96行方法表和90行差值齐全；技术smoke不生成正式两种子性能主表。
- 技术bank的全bank kNN前8查询CPU/GPU误差：最大2.38e-7，小于3e-6。Maha/ViM拟合与评分在两个真实seed上均未退化，维数512保持不变。
- 交付时LATEST_RUN.json不存在；没有启动6个25轮新OE头或全Train-ID统计性能评价，不能据smoke宣称基线排名。

## 首次smoke失败与修订依据

首次smoke在seed2027经典回放处按设计停止。只读诊断定位：MaxLogit/Energy在旧完整batch与新技术子集batch的FP32矩阵乘法之间最大差异约3.8147e-6（相对约2.18e-7）；MSP差异最大约6.56e-7。初版将概率分数3e-6绝对容差不加区分地用于原始logit单位，造成过严的数值报警。

现在概率保留3e-6绝对容差；原始MaxLogit/Energy使用3e-6绝对+1e-6相对容差，新增针对性回归测试。源参数哈希、样本/标签/预测仍严格核验；旧分数为主值，完整旧指标1e-12精确回放，旧阈值不修改。没有用容差变更产生新的有利指标。

旧失败目录和FAILED记录保留，不删除/覆盖；修订code/spec形成新协议哈希后重新完整smoke，成功目录如上。又以最终交付版本运行完整开发check，经典和OE的全部旧回放通过。

## 科学边界没有因自检而消失

1. 这是冻结特征、预算匹配OE，不是端到端OE完整复现；lambda0.5预先固定，未扫描赢家。
2. 无辅助统计方法仅拟合Train-ID；它们与主候选的信息使用不同，必须分组公开。统计查询含留出OOD不等于用OOD拟合或选择参数。
3. k50、末层收缩Maha是本任务适配；ViM512/伪原点等已对照作者benchmark。实现正确不意味着这些配置在本数据最优。
4. smoke新1轮头与旧25轮头不比较性能，训练/方差/ID成本结论待完整矩阵。25轮本身也不保证所有目标收敛。
5. 两微调种子共享预训练与图像，三fold共享ID；条件bootstrap不替代训练随机性或标本独立性，2个seed SD不当高置信度总体区间。
6. historical_operating_gate_passed/final_method_confirmed/domain_baseline_complete仍false；不会自动读正式Threshold-ID/Test-ID/Test-OOD/v24、进入最终训练或调整gate。
7. 图片许可、地学标签本体、近重复/标本来源和人工解释仍需论文补充；脚本自检不证明它们已经解决。

## 后续顺序

用户运行run_p2_baselines.sh start → 完整COMPLETE及96/60行对比、90行差值、48/45行两种子汇总核验 → 同时分析全部基线和ID代价 → 更新计划 → P2-B矿物领域ResNet/OCSVM当前开发协议适配 → P4冻结最终评价。结果好坏均保留，不以获胜作为完成条件。
