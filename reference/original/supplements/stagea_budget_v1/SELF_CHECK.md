# 阶段A预算脚本交付自检（2026-11-16）

## 已完成的真实检查

- shell语法检查通过。
- 11项CPU单测通过：完整/技术矩阵、8/16日程端点、逐epoch样本顺序、workers0/2增强流、图像SHA拒绝、阶段A角色白名单、紧凑缓存、缺失分片batch边界、预算配对、JSON冻结身份及优化器/调度器/dropout的保存epoch精确恢复。
- 独立进程真实预检通过：Train-ID90,770、Train-Aux21,489、Calibration-ID5,698的库存、旧Teacher和本地DINO权重可用；正式角色不加载或评分。
- 最终GPU技术运行完成：`results/stagea_budget_dev_v1/smoke_119b3d3847194823`。单seed2027；两个预算标签实际2/3轮；两个新LoRA/Teacher、8个两轮检测头、10条评分、116项不可变产物哈希核验通过。
- 技术运行协议文件SHA为`77947970d9e78504097a38d5f552932756f20f0001f401e6cad6e3e81a4eb20f`。目录名使用规范化JSON摘要，因此与文件字节SHA不同。
- `pairing_audit.json`确认两条件初始化相同、共享前两轮数据顺序/增强种子相同；首个warmup轮训练损失及验证结果完全相同。第二轮学习率日程按各自预算分开，这是预定预算差异。
- 额外CPU临时合成集（含513行跨两个缓存分片）验证：全缓存复用不做forward；仅缺末尾一片时只做一次forward；恢复后全部特征逐位相同。
- 再次执行相同技术命令得到`ALREADY COMPLETE AND VERIFIED`，没有重复训练。运行锁持有期间第二次start正确拒绝，没有启动第二个完整任务。

## 自检中修复/明确的问题

1. 独立进程的原工程scripts路径初始化，避免单测通过而冷启动找不到validate_id。
2. 协议先转换为JSON原生列表和字符串键，避免tuple/int-key在保存后造成错误的续跑身份不等。
3. 数据加载使用spawn，避免已初始化CUDA/心跳线程后fork；每轮重建worker并固定种子，恢复不依赖旧persistent-worker隐藏RNG状态。
4. 特征提取按角色复用worker池，不为每512图分片反复spawn；跳过已有完整分片，只提取缺失项。
5. 技术运行首轮各有1个AMP溢出跳步、8次成功更新；由于保持历史attempted-step学习率日程，首次跳步会触发PyTorch scheduler顺序警告。源码实际先调用scaler.step，再scheduler.step；警告源于AMP跳过本次optimizer更新，而不是把调用顺序写反。成功/跳步均记录，不伪装为每批均有更新。

## 交付范围

完整8/16轮尚未代用户启动；本结果根没有LATEST_RUN.json。技术2/3轮结果不能回答8轮是否足够、16轮是否更好，也不能写入正式性能主表。

完整入口：`bash mineral_ftof/scripts/run_stagea_budget.sh start`。四个新Teacher共48个Stage-A epoch，随后48个固定50轮小头。原DINO权重冻结，更新LoRA和Teacher；不自动启动76头或正式测试。历史8轮为参考，新8/16使用相同的新逐epoch采样机制；不能冒称与旧增强流逐位复现。

当前可见一张3090，磁盘约22GB可用。只存四套末层/等权紧凑缓存约3—4GB，启动要求至少6GB空闲，不复制完整12层。此批含真实图像微调与重提取，不能沿用此前仅缓存头的3—4小时估计；以实际完整epoch日志为准，Teacher ETA不包括剩余模型/提取/头训练。

没有完成数据本体、近重复、标本独立性、图片许可或新外部数据审核；没有更改既有模型、结果、阈值或历史gate。
