# 当前50轮主方法的解释导出

入口：`bash mineral_ftof/scripts/run_current_explanation.sh run`。
校验：`bash mineral_ftof/scripts/run_current_explanation.sh verify`。
测试：`bash mineral_ftof/scripts/run_current_explanation.sh test`。

只用CPU复用已有层缓存、当前头和锁定开发分数；不训练，不新前向，不触碰正式测试图片或分数。不需要后台GPU训练。

结果写入`results/current_explanation_dev_v1/<协议SHA前16位>`，入口在`LATEST_RUN.json`。
原结果和辅助模块源码不修改；人工工作副本位于`paper/reviews/current_method_20261118`，已存在的内容不覆盖。

先读SPEC.md中的覆盖与推断边界。2027的稀疏层池与3407的全量层池不能混淆。层贡献是固定获胜专家logit的精确计算分解，不是矿物物性/像素因果归因。人工本体/许可/地学审阅与全量近重复审核仍需独立完成。
