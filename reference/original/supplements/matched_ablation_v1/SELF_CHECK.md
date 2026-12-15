# 2026-11-18 匹配消融入口交付自检

## 已实际完成

1. 最终16项CPU单测全部通过：28新头/42复用条件/80分数矩阵，全部损失公式与解析梯度，ID-only辅助梯度为零，数据角色和标签隔离，父检查点权重/表示身份，旧格式路径，显式SHA无sidecar读取和篡改拒绝，ID-only采样流转移，现代/旧预测包列核对，成组组件效应，AdamW逐epoch恢复参数逐位一致，full/replay合成导出及完成锁/路径安全。
2. 真实输入预检通过；固定三个已完成父结果及历史来源，只核验开发角色，没有正式评分。
3. 最终真实GPU技术smoke：`results/matched_ablation_dev_v1/smoke_3bf0fb029df3ebd6`，seed2027/fold1和fold4，6个新头各2轮，16行评分，105项锁定产物核验。协议文件SHA `0009340553cdeec4c9a5ffd348625dfa926e35bcf28cdf82691954fe227baecc`。旧头50轮和新头2轮不构成公平性能对照，不能以smoke结果选方法。
4. 最终完整GPU历史回放：`results/matched_ablation_dev_v1/replay_d31a883bdaec07ee`，两个Teacher×五fold的42个既有评价条件，共48行分数，245项产物核验。556项可核对的阈值/指标差值全部为0（容差1e-9）；其中4个额外fold ID-only转移只核对共同ID侧路径/类名/指标，额外OOD为新评分，不伪称旧OOD指标回放。协议文件SHA `9271b994d3f27985ecd668d648dd2631ca5a41abda5dbd2499db9e22d3c9404b`。文件SHA不同于目录规范化JSON摘要。
5. 独立只读验证原三fold ID-only参数：每个Teacher种子下三份state逐位相同，全部`auxiliary_exposure=False`；支持额外fold沿用同一Train-ID-only模型，不计新独立训练。
6. verify入口及最新smoke/replay各自核验通过；worker锁持有时第二次start返回1，未启动训练。shell语法通过。交付时完整根没有LATEST_RUN.json，**完整28头尚未运行**。

## 发现与修正

- 旧预算分数包位于`epoch_50/dev_scores.npz`，只含scores/paths/names，不含现代logits/labels/prediction列。注册表按实际格式路由；旧包核对路径/类名，现代包含标签/预测时追加核对，不虚构列。
- 首次完整回放`replay_59376aaed6f676df`在读取旧预算包时因缺少独立SHA sidecar中断，FAILED保留。没有给旧目录补写sidecar或放宽历史指标容差；新增只读加载器对照本批预检锁定的显式SHA，以`allow_pickle=False`读取，并在结束时再次检查来源。该SHA是本批预检时建立的指纹，不应包装成旧预算已经拥有完整独立历史产物锁。
- 修正后从干净进程重跑全部单测、GPU技术smoke及42条件回放。早期`smoke_6121f11c4f9d6f9d`是修正前技术产物，源码已由最终版替代；不使用其验证结果或性能。
- 没有修改任何已锁定祖先源码、SPEC、模型或旧结果。

## 完整运行与判读

用户终端唯一新入口：`bash mineral_ftof/scripts/run_matched_ablation.sh start`。固定28个新50轮头，不重复已完成的8头权重复核、76头或阶段A。其余旧条件严格复用，ID-only额外fold共享训练模型并如实标注。完整表应80行；原三fold和额外两fold分开汇总，五fold均值仅描述。

预计单张3090约45—70分钟，实际以日志为准；train-ETA不含之后评价、诊断、核验。中断按保存epoch及AdamW状态恢复，已完成且源身份不变的整批会核验跳过。续跑不要编辑源码/SPEC或改变参数。

未执行正式Threshold/Test/v24，未更新DINO/LoRA/Teacher，未自动选权重/模型或早停。没有新消融有效、全部模型收敛或所有类别改善的结论。最终模型逐层贡献、人工地学案例、真实标本/近重复、本体和图片许可仍另行处理；本批logit统计不是地学因果证明。
