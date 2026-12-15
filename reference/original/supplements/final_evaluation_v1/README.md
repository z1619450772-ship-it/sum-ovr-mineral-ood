# 正式 v23 评价入口

本步用完整训练已生成的两个历史 DINO Teacher、12 个全 Aux10 新头和 2 个 ID-only 头，不再训练网络。先只用训练数据拟合统计基线并锁定全部 Threshold-ID 阈值，再统一评价 Test-ID 和 Test-OOD。矿物领域 ResNet/OCSVM 适配另表；不读 v24。无需人工审核或外部下载。

```bash
cd <workspace>
bash mineral_ftof/scripts/run_final_evaluation.sh check
bash mineral_ftof/scripts/run_final_evaluation.sh start --allow-final-test-ood
```

`check` 不做图像前向，也不读取正式图片字节；`start` 才是启动。使用单卡，建议 GPU 空闲、至少保留 3 GB 磁盘空间。用 `run --allow-final-test-ood` 可前台运行；不要和 `start` 同时运行。

```bash
bash mineral_ftof/scripts/run_final_evaluation.sh follow
bash mineral_ftof/scripts/run_final_evaluation.sh status
bash mineral_ftof/scripts/run_final_evaluation.sh verify
```

输出：`results/final_evaluation_v1/<协议哈希>/REPORT.md`、`per_seed_metrics.csv`、`summary.csv`、`per_class_metrics.csv`、`paired_effects.csv`、条件 FAR 区间、逐样本分数包和质量排除路径。原始正式人数为 Threshold-ID 5,609 / Test-ID 11,492 / Test-OOD 32,579；严格质量子集对应 5,560 / 11,360 / 32,424，仍保留所有标签。三个情形同时报告，不以更好数字替代原始主表。

断线重启使用同一条 `start`，同一环境和协议可复用已校验的特征分片与分数。正式访问锁一旦生成，不删除或改写它，也不改协议后尝试继续；遇到 SHA/失败报警，先看日志与 `FAILED.json`。完成后再次运行只核验。日志：`logs/final_evaluation_v1.log`。

`test` 是单测，`smoke` 使用开发池小子集做流程测试，`verify-smoke` 验证技术产物；三者不触碰正式测试图片或正式访问锁，技术数值不能用于论文。详细方法、质量范围及阈值时间顺序见 [SPEC.md](SPEC.md)。
