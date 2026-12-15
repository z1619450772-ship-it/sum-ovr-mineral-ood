# P2-A：两种子同协议经典与softmax-OE对照

制定日期：2026-10-14（北京时间）。继承ACTION_PLAN第7节；P1第二种子完整8bf23553d7e92000已完成。本协议在本轮真实基线评价前固定，不追溯称历史探索全部预注册。

## 假设与实验目的

P1两种子开发证据支持等权多层和绝对/均匀辅助损失的条件收益，但ID/尾类代价和历史保护失败保留。P2-A检验固定equal_uniform能否在同数据、同阈值制度下优于预先列出的经典方法，并用匹配曝光OE隔离“是否仅因为主方法看过辅助矿物”的疑问。不寻找新模块，不根据本轮结果改候选、分数、类别或工作点。

## 角色与来源

- ID-only Teacher/LoRA微调种子2027、3407；相同DINOv2预训练底座和开发图像，头样本流3407。
- 仅读取既有Train-ID90,770、Train-Aux21,489、Calibration-ID5,698的锁定特征和元数据。
- 三fold留出Barite/Molybdenite、Dolomite/Vesuvianite、Apatite/Zircon。每fold实际训练辅助为11,543/18,346/19,056，留出OOD为9,946/3,143/2,433。
- dev_threshold2,784，仅ID阈值拟合；dev_id2,914；三fold共享ID，不能当独立总体样本。
- P1主候选和末层控制来自submission_loss_dev_v2/b7e47ef163a6b94e及submission_loss_seed3407_dev_v1/8bf23553d7e92000；seed2027 OE/经典后处理来自equal_closure_dev_v1/a7c6def472e6bf7e。
- 两种子路径、标签、划分、初始化、旧对照分数/指标、配对训练流和25轮预算在预检核验。数值回放保持概率分数绝对容差3e-6；MaxLogit/Energy为原始logit单位，使用3e-6绝对+1e-6相对容差，兼容不同批形状的FP32舍入。样本/预测严格匹配，旧分数始终为主值、完整旧指标仍以1e-12回放，不修改阈值。第一种子和旧源文件不修改。

## 固定比较矩阵

每seed/fold有16行，六seed/fold单元共96行：

1. ID-only原末层：MSP、MaxLogit、Energy(T=1)、global kNN-50、Mahalanobis-LW、ViM-D512，共6行。
2. 同辅助曝光：last_uniform、equal_uniform，共2行，冻结末层Teacher分类。
3. 末层和等权softmax-OE各采用MSP/Energy、固定Teacher/原生分类两口径，共8行。主要OE分数预定MSP，Energy为补充；不按结果择优隐藏其他分数或分类器。

主比较表包含6经典+末层OvR+完整候选+2个固定Teacher OE-MSP，10方法×6单元=60行；完整附表96行。差值为equal_uniform−reference，15对照×6单元=90行。

ID-only组未用辅助拟合，与辅助曝光组分组解读；OE为冻结特征适配，不称端到端原论文完整复现。矿物领域ResNet/OCSVM为P2-B，当前不得把历史不同范围结果拼入此表。

## 统计检测器

- kNN：只用全部90,770张Train-ID记忆库；逐向量FP64 L2归一化后转FP32，固定k50，分块查询256，精确全bank距离，不限制预测类，不抽弱bank。分数为第50邻居负平方L2距离。原作者ImageNet配置采用不同k；本取值属于既定任务适配。
- Mahalanobis：原末层逐类均值，共享类内LedoitWolf协方差，assume_centered=True，FP64拟合/评分；记录收缩量、条件数、最小特征值。分数为负最小平方Mahalanobis距离。不做输入扰动或多层检测器集成，明确称末层收缩适配版。
- ViM：实际对应seed末层Teacher的W、b；u=-pinv(W)b；关于u的二阶矩主空间维数固定512，剩余空间残差；alpha仅由Train-ID最大logit均值/残差均值拟合。分数为logsumexp原Teacher logits−alpha×残差，FP64。禁止错误搭配等权特征与末层Teacher参数；退化时失败记录，不静默换维数或分数方向。
- 所有统计参数只拟合Train-ID；Calibration-ID和留出OOD只评分。统计查询池仅包含Calibration-ID及六个留出类的并集，不用其他辅助类选参。
- 统计每seed拟合一次，跨fold复用符合其无辅助拟合定义；只保存紧凑模型/分数，不写新完整特征bank。

## 新增训练与复用

seed2027的末层/等权OE三fold六头已经完成，复用真实checkpoint和锁定分数，数值重算仅核验。seed3407新增三fold×末层/等权OE共6个小头，各25轮、batch_ID/Aux256、8,875步、AdamW lr0.001、weight_decay0.01、FP32。

目标固定加权ID CE + 0.5均匀softmax CE；使用平方根逆频率ID权重、辅助物种均衡抽样，与OvR控制相同Teacher初始化、ID/辅助样本流、更新次数和留出排除。末轮固定，不用留出OOD选epoch。两个classifier口径始终公开。当前不做lambda搜索或增加epoch追指标；欠收敛问题作为后续有限配对预算诊断，不只给主候选加训练。

## 评价与输出

每方法独立用dev_threshold经验95%ID覆盖定阈值，规则含阈值并列处理；高分统一表示ID。指标含macro FAR/AUROC/K+1 F1、两方向ID95/OOD95、OSCR、总体/尾类接受率、正确且接受及接受ID错误率。阈值不是总体或逐类保证。

完整输出96行summary、90行配对差值、60行主比较；每fold/方法两种子均值和sample SD共48行，差值先在种子内配对再汇总，共45行。三fold共享ID，不跨fold池化为独立样本。2,000次文件名组条件bootstrap仅对6经典、末层OvR和2主要OE的FAR差值，共54项，reference−candidate为正代表候选更好；固定模型/阈值、无多重比较调整。文件名组不是认证标本身份。

保留全部正负结果和ID代价。当前不执行“超过多数”自动晋级判定，不调整旧gate；final_method_confirmed/historical_operating_gate_passed均false。评价完后先审阅P2-A，再补P2-B领域对照与冻结最终评价。

## 技术smoke与执行边界

smoke按元数据固定选择每ID类最多16张Train-ID、每辅助类4张及校准两个ID角色各每类2张，预计576+40+144=760张。增加Train-ID技术bank是为支撑同一ViM D512，禁止为smoke静默改变维数。若实际bank不足513张则拒绝执行。

smoke只新训seed3407六头各1轮、batch32，旧seed2027 OE与两种子OvR仍25轮；禁止用此表比较效果，不导出正式两种子主表。run/start执行固定完整矩阵；断点保存optimizer/epoch，统计分数有身份与哈希缓存，可恢复。完成同协议重启核验跳过。

本轮不读图像、不重训骨干、不下载权重、不读正式Threshold-ID/Test-ID/Test-OOD/v24，不删除历史文件。新代码、spec、入口、来源与核心评价代码SHA固定入protocol。

## 文献核对

- [Deep kNN，ICML 2022](https://proceedings.mlr.press/v162/sun22d.html)及[作者评分代码](https://github.com/deeplearning-wisc/knn-ood/blob/master/run_imagenet.py)：归一化全bank第k邻居负平方距离；k50为本任务适配。
- [ViM，CVPR 2022](https://arxiv.org/abs/2203.10807)及[作者benchmark代码](https://github.com/haoqiwang/vim/blob/master/benchmark.py)：已核对pseudo-origin、未再中心化二阶矩、D512及alpha/虚拟logit规则。
- [Mahalanobis，NeurIPS 2018](https://arxiv.org/abs/1807.03888)：类条件距离原理；LedoitWolf和仅末层为披露的实现适配。
- [Outlier Exposure，ICLR 2019](https://arxiv.org/abs/1812.04606)：辅助均匀目标；冻结特征/类别权重/本地数据均属于任务适配。Energy与其T=1 ID分数方向见[原作者代码](https://github.com/weitliu/energy_ood/blob/master/CIFAR/test.py)。
