# 候选权重：8个头的扩展开发复核

从项目根目录在终端启动：

```bash
cd <workspace>
bash mineral_ftof/scripts/run_weight_confirmation.sh start
```

这是**新入口**，不再运行已完成的76头批次。两个候选0.2/1.0与0.4/0.5，各在历史Teacher seeds2027/3407和fold4/5上训练50轮，共8头；原默认0.2/0.5的4个头只回放。整个模型/损失形式不变，不更新阶段A，不使用正式测试。

```bash
bash mineral_ftof/scripts/run_weight_confirmation.sh follow
bash mineral_ftof/scripts/run_weight_confirmation.sh status
bash mineral_ftof/scripts/run_weight_confirmation.sh verify
```

start后台运行可断开终端，follow中Ctrl+C只退出查看。日志显示HEAD/epoch和当前训练ETA，ETA不含缓存核验/评价。按上一批每头约1—2分钟加核验开销，建议预留20—35分钟，实际以日志为准。相同命令按保存epoch恢复，不改源码/SPEC或参数来续跑；已完成整批会验证跳过。不要与旧批次或阶段A同时运行。

诊断入口：`test`为CPU合成单测，`check --device cpu`只核验真实输入，`smoke`为真实开发缓存技术小样本、单Teacher/两个fold、4个新头各2轮及2个旧中心子集评价；不能比较其性能。`replay`只回放两个Teacher/两个fold的4个完整旧中心，不新训练。full/replay要求CUDA。

结果：`results/weight_confirmation_dev_v1/LATEST_RUN.json`指向完整目录；技术模式指针另列。先看REPORT.md、summary.csv、paired_deltas.csv和per_class_risk.csv；原三fold发现与本次两fold复核在summary_by_scope.csv分开。不会自动选择最优配置或进入最终评价。完整逻辑与选择历史见[SPEC.md](SPEC.md)。

交付自检见[SELF_CHECK.md](SELF_CHECK.md)：13项单测、真实输入预检、GPU技术smoke和四个完整旧中心回放通过；48项回放差值均为0。完整8头尚未运行。若后续采用新权重，论文最终消融/末层及OE对照需核对其参数是否匹配；旧默认权重的消融不能直接改标为新最终参数。人工数据和地学解释审核仍另行开展。
