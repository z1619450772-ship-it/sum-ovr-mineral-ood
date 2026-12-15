# 交付自检：2026-11-13

## 已执行

- `bash -n mineral_ftof/scripts/run_weight_sensitivity.sh`通过；setsid/nohup/flock在本机可用。
- `bash mineral_ftof/scripts/run_weight_sensitivity.sh test`：14项CPU单元/集成测试通过。
- 测试包括原OvR中心损失值和梯度逐值一致、原OE中心数值一致、全部权重公式、均匀项共同平移不变、sum/mean尺度等价、训练/评价角色和类别隔离、固定采样、历史指标严格回放保护、安全路径和产物篡改检测。
- 实际AdamW中断恢复测试：在第2轮保存后模拟中断，恢复模型/优化器继续到第4轮；与不中断轨迹的最终权重完全相同。错误恢复身份会被拒绝。
- 最新真实缓存技术smoke：`results/weight_sensitivity_dev_v1/smoke_21df6b87ac728611/`。单Teacher2027、fold1、技术子集，10种配置各2轮，13条评分记录；105个新产物哈希通过。指标不作为方法效果证据。
- 最新严格历史回放：`results/weight_sensitivity_dev_v1/replay_a8d86018e793749b/`。两Teacher×三fold×三个旧头，18个checkpoint回放、24条评分记录；192项阈值/主要指标比较最大绝对差为0；没有新训练。117个新产物哈希通过。
- 最新`verify`通过；旧父级输入在各Teacher结束时重新核验。新产物锁排除可变progress，先完成progress再写COMPLETE。

## 尚未执行

- 完整42个50轮新增头未启动；交付时没有LATEST_RUN.json，GPU已空闲。由用户在终端执行`bash mineral_ftof/scripts/run_weight_sensitivity.sh start`。
- 没有读取或评分当前方案的正式Threshold-ID/Test-ID/Test-OOD/v24，没有重新提取图像特征或更新DINO/LoRA/Teacher。
- 本轮没有重新进行图像近重复、矿物标签本体、标本身份和许可审核；这些不是数值单测能替代的事项。

## 耗时与资源

当前仅检测到一张可见3090；脚本顺序用一张GPU。开发缓存复用，不复制12层大缓存，开始前要求至少1GB空闲。

历史同规模50轮头训练耗时：seed2027/fold1主OvR约103.9秒，等权OE约52.2秒。30个新增OvR＋12个新增OE据此约62分钟纯训练；考虑额外诊断、加载和核验，完整运行可粗估1–2小时，不是保证。日志ETA按实际训练速度更新，不含所有后处理时间。

代码或SPEC修改后运行身份会改变，旧smoke/replay不再代表修改后的代码。本文不是自动生成的效果结论，完整结果须另行检查summary、逐fold差值及ID代价。
