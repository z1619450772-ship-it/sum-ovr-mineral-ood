# 2026-11-17 候选权重复核入口交付自检

## 已实际完成

1. 13项CPU单测全部通过：固定8头/4回放矩阵、候选公式与解析梯度、允许fold/数据角色、ID/Aux类别隔离、旧中心完整身份、嵌套尾类指标回放、配对差值、发现/复核分组、AdamW逐epoch恢复参数逐位一致、锁定产物及可变progress、路径限制、仅回放无候选时的导出。
2. 干净进程真实输入预检通过：固定两个已完成父结果及全部列出的源码/产物、原Teacher来源；不正式评分，不训练。
3. 真实GPU技术smoke完成：`results/weight_confirmation_dev_v1/smoke_cbf94920201f0af9`，seed2027、fold4/5，4个新头各2轮及2个旧中心在技术子集上的评价，共6行、57项锁定产物。它不是候选性能比较，旧中心50轮与新头2轮不可作为公平效果表。
4. 完整真实开发缓存回放完成：`results/weight_confirmation_dev_v1/replay_48c3766524ee128c`，两个Teacher×fold4/5的4个默认头，零新增优化步骤、4行、35项锁定产物。样本路径/角色与旧评分包、每折data_audit一致；48项阈值/核心/尾类指标差值全部为0（容差1e-9）。
5. verify入口及smoke/replay各自核验通过。协议文件SHA分别为smoke `3a693d827a5676964b68e7d96266f876fe7ba54ef1e2ba23d29c6d5fdace2bb5`、replay `cb564e9a048b8759984cb70265cd218a17eade6a0296ed40fb9d4c107ebc4435`；文件SHA不等于规范化JSON目录摘要。
6. 以临时合成表测试full导出分支：12行复核、8行配对差值、30行含原三fold发现数据的全表、6行分scope汇总。临时表已随测试目录释放，没有生成虚构性能结果。完整训练模式的汇总结构另有此检查，而非只测技术replay分支。
7. 持有worker锁时测试第二次start，正确返回1并提示已有任务；未启动子训练。shell语法通过，完整结果根没有LATEST_RUN.json。

## 实现自检时修正的接口细节

- 尾类正确接受指标实际位于`id_groups_macro.tail.correct_and_accepted`，不误读不存在的顶层字段；回放检查同时覆盖总体/尾类正确接受和接受ID错误率。
- 新方法权重名与旧closure的`equal_uniform`不同，因此使用专属汇总，不沿用旧renderer按旧名字筛选的共同方法子集，避免空表或漏方法。
- 不修改任何已锁定历史训练源码/SPEC/结果，新增源码在新协议中独立哈希；操作说明/自检记录不属于锁定训练源码。

## 尚未执行与结论边界

- 未启动完整8个新50轮头，完整运行由用户终端`bash mineral_ftof/scripts/run_weight_confirmation.sh start`触发。
- 未得出两个候选在fold4/5上有效或最终权重已选定的结论；原三fold发现与新增两fold复核保持分开，默认额外fold已读过，不称新盲测。
- 未更新阶段A、未重新提取大缓存、未读正式Threshold/Test/v24、未自动晋级。
- 未完成近重复/标本/本体/图片许可、人工地学案例及最终正式模型解释；也不证明所有方法严格收敛。

## 操作

`start`后台；`follow`实时日志（Ctrl+C只停止查看）；`status`读各模式状态；`verify`优先完整结果，其次replay/smoke。旧76头已完成，不再另行start它或旧权重入口。本批固定50轮、两个历史Teacher，完整运行建议预留20—35分钟，实际按日志；ETA只统计训练部分。
