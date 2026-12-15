# 下一步：全10类辅助的固定配置头训练

不是重训DINO；使用历史8轮Teacher与既有特征，补全10类Aux正式配置的主方法及匹配控制。12个新头各50轮，2个ID-only头验证后复用。本脚本不提取正式图像特征、不拟合正式阈值、不计算正式测试分数；不按结果挑seed或头。

先决条件：全量自动数据核验已算完，训练/开发117,957张全部严格可读且匹配历史字节；没有确切跨角色/跨标签重复；240行开发保守排除敏感性已计算。不要求人工审核。

完整扫描的1张正式OOD截断图不进入训练，因此不阻断本次头训练，但全协议严格解码仍未全部通过，后续正式评价须原协议与严格有效/候选排除结果分开。该限制明确记录，不改写数据审计失败标记。

```bash
cd <workspace>
bash mineral_ftof/scripts/run_final_heads.sh check
bash mineral_ftof/scripts/run_final_heads.sh start

# 实时日志与状态
bash mineral_ftof/scripts/run_final_heads.sh follow
bash mineral_ftof/scripts/run_final_heads.sh status
bash mineral_ftof/scripts/run_final_heads.sh verify
```

前台运行用`run`，不要和start同时执行。技术试跑用`smoke`，2轮/小子集，仅验证计算链，不当成正式结果。断线后同一协议再次start会从latest.pt恢复，完成后校验跳过。日志`logs/final_heads_train_20261119.log`。

下一阶段才是正式特征提取、Threshold-ID校准和同范围一次性评分，须单独入口；不能把本次训练完成当成最终主表已生成。相关边界见SPEC.md。
