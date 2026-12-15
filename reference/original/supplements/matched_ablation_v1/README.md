# 拟定权重0.2/1.0：五折匹配消融

本批不再扫描参数，只把新主候选对应的损失/表示/OE对照补齐。新增28个50轮小头，既有主方法和对照只回放；不重训阶段A，不接触正式测试。

```bash
cd <workspace>
bash mineral_ftof/scripts/run_matched_ablation.sh start
```

```bash
bash mineral_ftof/scripts/run_matched_ablation.sh follow
bash mineral_ftof/scripts/run_matched_ablation.sh status
bash mineral_ftof/scripts/run_matched_ablation.sh verify
```

start后台可断开终端；follow的Ctrl+C只退出看日志。预计单张3090约45—70分钟，实际以日志为准；train-ETA不含之后评价与核验。相同源码/参数重新start按epoch恢复，已完成且核验通过的协议会跳过。勿同时运行旧批次或阶段A。

`test`是CPU合成测试；`check --device cpu`只核验真实父结果/输入；`smoke`是开发缓存小样本、seed2027、fold1/4、6个新头各2轮技术验证；`replay`仅42个历史回放/转移评价条件，不训练。smoke不是公平性能比较；replay不是完整消融。

完整指针`results/matched_ablation_dev_v1/LATEST_RUN.json`，完整表应80行。先看REPORT.md、summary_by_scope.csv、ablation_effects.csv和per_class_risk.csv，再结合operating_curves.csv、logit_mechanisms.csv；不得只报平均赢家。方案和ID-only复用纪律见[SPEC.md](SPEC.md)。

交付自检：[SELF_CHECK.md](SELF_CHECK.md)。最终16项单测、真实预检、GPU技术smoke及42条件完整回放通过；556项可核对阈值/指标差值全部为0。旧缓存格式兼容修正和初始失败记录如实保留。完整28头尚未运行，交由用户start。
