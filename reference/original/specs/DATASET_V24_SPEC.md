# DATASET_V24_SPEC — v24 均衡物种前瞻验证集规范

版本：v1.1（构建前冻结；v1.1 修订见 §6）
日期：2026-08-18
地位：**前瞻性确认验证（prospective confirmation）**，不取代 v23 Test_OOD 的主最终表地位。

## 1. 目的与定位

v23 最终一次性评估（`results_final_eabv_holdout`，seed 2026，Fold1）存在两个已确认的统计弱点：

1. **单 seed、单次读取**：最终表只由一对 ID/OE checkpoint 产生；
2. **Test_OOD 类别不均衡**：Calcite 占 56.6%，5 个类别 ≤108 张，单类 FAR 噪声约 ±10pp。

v24 用一个**模型从未见过、类别近似均衡、物种数更多**的新 OOD 集，对**完全冻结的方法**做一次一次性前瞻验证。它回答的问题是："冻结的 v23 方法换一个未知类别组成后，结论是否仍然成立"——正是本项目排名反转现象（dev→final 组成敏感性）的第三次独立检验。

**纪律约束（与 v23 Test_OOD 同级）：**

- 方法完全冻结：checkpoint、Energy 锚点、94% 否决预算、k=50、HACM 参考分布全部锁定，评估前不做任何改动；
- 选择规则只使用元数据（类名、样本数、矿物学分类常识），**绝不使用模型在任何候选物种上的输出**；
- 顺序固定：spec（本文件）→ manifest 构建 + SHA 锁定 → 唯一一次推理 → 写消耗锁；
- 无论结果是否有利，全量报告；v24 不得用于修改方法、阈值或论文主表的选取；
- 若 v24 与 v23 结论矛盾，两者并列报告，并作为类别组成敏感性的新证据。

## 2. 候选池与排除审计

候选池：`<workspace>/dataset_v23/73minerals_screening/`（73 个类目录，95,565 张 jpg）。

### 2.1 一级排除：名称身份（协议一致性硬排除）

- **与 36 个 ID 类同名**：候选池中无命中。
- **与 10 个 Train_OOD 同名**（OE 训练见过，必须排除）：
  Apatite、Barite(Baryte)、Dolomite、Molybdenite、Muscovite、Rutile、Spinel、Titanite、Vesuvianite、Zircon。
- **与 15 个 Test_OOD 同名**（v23 最终已消耗，必须排除）：
  Aegirine、Biotite、Calcite、Celestine、Goethite、Gypsum、Scheelite、Turquoise、Zeolite（池中命中 9 个；Adularia、Amber、Boracite、Niccolite、Selenium、Whewellite 不在池中）。

### 2.2 二级排除：伞状类群/变种包含（先验矿物学审计，与模型输出无关）

以下候选名是**类群伞名或变种名**，其图像在矿物学上可能字面包含 ID/Train_OOD/Test_OOD 物种的样本，会污染"物种不相交"声明：

| 排除候选 | 原因 |
|---|---|
| Tourmaline | 伞状类群名；ID 含 Elbaite、Schorl（均为电气石） |
| Garnet | 伞状类群名；ID 含 Almandine、Demantoid（均为石榴石） |
| Corundum | 物种名=ID Ruby/Sapphire 的矿物种（刚玉） |
| Plagioclase | 伞状类群名；ID Albite 属斜长石 |
| Orthoclase | Test_OOD Adularia 是正长石的变种 |
| Limonite | 针铁矿为主的集合体名；Test_OOD 含 Goethite |

### 2.3 三级排除：样本量不足

每类 FAR 估计需要最低样本量。规则：**池中样本数 ≥ 200**。
排除：Orthopyroxene(171)、Uraninite(155)、Psilomelane(147)、Bismuthinite(147)、Sillimanite(140)、Sodalite(139)、Pyrophyllite(133)、Chromite(126)、Wollastonite(119)、Nepheline(119)、Specularite(104)、Leucite(92)、Anorthoclase(77)、Glauconite(16)、Stishovite(1)、Hornblende(0)。

### 2.4 入选物种（31 个）与近似均衡配额

规则：通过 2.1–2.3 的全部物种入选，**每类配额 300 张**（不足 300 取全部），类内选择用确定性哈希排序（见 §3），总样本约 9.0k。

| 物种 | 池中数 | 取 | 物种 | 池中数 | 取 |
|---|---|---|---|---|---|
| Silver | 2427 | 300 | Staurolite | 432 | 300 |
| Arsenopyrite | 1126 | 300 | Andalusite | 425 | 300 |
| Serpentine | 801 | 300 | Lepidolite | 406 | 300 |
| Argentite | 761 | 300 | Covellite | 369 | 300 |
| Wolframite | 753 | 300 | Pyrrhotite | 366 | 300 |
| Actinolite | 697 | 300 | Anhydrite | 365 | 300 |
| Chalcocite | 687 | 300 | Tremolite | 337 | 300 |
| Scapolite | 620 | 300 | Ilmenite | 332 | 300 |
| Realgar | 618 | 300 | ~~Phlogopite~~ | 320 | **整类剔除（§6）** |
| Monazite | 595 | 300 | Olivine | 320 | 300 |
| Kyanite | 595 | 300 | Graphite | 295 | 295 |
| Rhodonite | 572 | 300 | Tetrahedrite | 283 | 283 |
| Diamond | 476 | 300 | Augite | 282 | 282 |
| Chlorite | 438 | 300 | Perovskite | 268 | 268 |
| Bornite | 436 | 300 | Cordierite | 246 | 246 |
| Talc | 239 | 239 | Palygorskite | 238 | 238 |

（配额 300 为构建前任意指定的常数，目的仅是近似均衡；31 类 × ~290 张 ≈ 9.0k 张。）

### 2.5 保留但标记的近缘物种（分析用，构建前声明）

以下入选物种与 ID/Train_OOD 存在类群级近缘（与 v23 中 Adularia/Albite 先例一致，不构成排除理由，但分析时可做含/不含敏感性报告）：

- **Augite**（单斜辉石，近 ID Diopside）
- **Lepidolite**（云母族，近 Train_OOD Muscovite）
- **Chlorite、Talc、Palygorskite**（层状硅酸盐，弱近 Train_OOD Muscovite）
- **Anhydrite**（硫酸盐，弱近 Train_OOD Barite）
- ~~Phlogopite~~：初版列入本表，v1.1 碰撞审计发现其池内 23.75% 图像与 Test_OOD/Biotite 字节级相同（源池级重叠），已整类剔除（§6）。

## 3. 构建规则（确定性、可复现）

1. **类内选择**：对每个入选物种，将其全部 jpg 文件按
   `sha256("ftof-v24-ood-v1\0V24_OOD/<Species>/<filename>")` 排序，取前 `min(300, 总数)` 张。
   与 `deterministic_limit` 相同的哈希截断思想，与图像内容、模型输出无关。
2. **数据根**：`<workspace>/dataset_v24/`，含
   - `ID -> <workspace>/dataset_v23/ID`（符号链接，保证 ID 各行逐字节可解析）；
   - `V24_OOD/<Species>/` 内为指向 screening 源文件的逐文件符号链接。
3. **Manifest**：`manifests_v24/fold1.csv` =
   `manifests_final/fold1.csv` 中**所有非 ood_test 行逐字节保留**（train_id/calibration_id/threshold_id/test_id/train_aux，保证阈值、HACM/kNN 参考、测试 ID 与冻结最终运行完全一致）+
   新 ood_test 行（`relative_path=V24_OOD/...`，`label_idx=-1`，`source_group`=文件名主干）。
4. **跨分区字节级去重审计**：对全部 v23 ID(113,569) + Train_OOD(21,489) + Test_OOD(32,579) 文件计算 SHA-256；入选 v24 候选文件中任何与 v23 字节级相同者**剔除并记录**（见 §6），沿哈希顺序顺延补齐配额；剔除后某物种样本 <200 则整类剔除并记录。v23 内部同分区同标签的既有重复（v23 构建时已按内容同组处理）不受影响；跨分区/跨标签碰撞仍然 fail-closed。所有剔除明细写入锁文件。
5. **锁文件**：`manifests_v24/manifest_lock.json` 记录：本 spec 的 SHA-256、基底 fold1.csv 的 SHA-256、非 ood_test 行的规范化 SHA-256、v24 manifest 的 SHA-256、32 物种及各类样本数、排除审计结果、去重审计结果。
6. **消耗锁**：评估成功后写 `results_v24_prospective/.v24_consumed`；存在该锁时评估脚本拒绝运行（exit 3）。

## 4. 评估完整性校验（脚本内强制）

`scripts/run_v24_prospective_eval.py` 在推理前后强制：

- 沿用 `run_energy_anchored_veto.py` 的全部 checkpoint 血统校验（ID/OE 配对、resume 父哈希、oe_epochs、backbone、LoRA 配置、DINOv2 权重哈希）；
- **阈值回放校验**：从 v24 manifest 的 Threshold-ID 行重新推导的 Energy 阈值、HACM 边界、否决阈值必须与冻结最终运行
  （`results_final_eabv_holdout/.../metrics.json`：energy_raw_threshold=7.4680848879078665、auxiliary_veto_threshold=0.010089489384102474、fitted_threshold_id_acceptance=0.9399179889463363）
  在 1e-9 内一致——证明"同一方法，仅 OOD 数据不同"；
- v24 manifest 中禁止出现任何 `Test_OOD/` 路径；
- kNN memory 命名空间与上限（1000/类）不变，保证 memory 集与最终运行逐样本一致。

## 5. 报告框架（结果出来前预先承诺）

- **v23 Test_OOD 仍是论文主最终表**；v24 表为独立确认表，按 aux-data 使用分组列出全部 8 个方法；
- 报告 macro FAR / macro AUROC / FPR95 / K+1 F1，附逐类 FAR 与 Wilson 置信区间；同步给出含/不含 §2.5 近缘物种的敏感性数值；
- 正结果（排名与 v23 一致，尤其 OE-HACM 仍为检测最优）→ 冻结方法对新未知组成的泛化获得独立确认；
- 负结果（排名再次反转或检测指标显著回退）→ 不得隐藏，作为"类别组成敏感性"第三次实例写入分析节；
- EABV 的子集保证（Accept(EABV) ⊆ Accept(Energy)）与 Threshold-ID 接受率（≈0.9399）属于结构性性质，预期在 v24 上逐样本重现，作为框架正确性检查而非新发现。

## 6. v1.1 修订记录（2026-08-18，任何 v24 推理之前）

v1.0 规定"任何跨分区碰撞即构建失败（fail-closed）"。首次构建时审计在推理前的构建阶段发现：screening 池 `Phlogopite` 的至少一张图像与已消耗的 `Test_OOD/Biotite` **字节级完全相同**——说明 screening 池与 v23 Test_OOD 在云母类上存在源数据重叠。这正是去重审计的设计目的。

据此将策略从"碰撞即失败"修订为"碰撞即剔除并记录"（§3.4）：碰撞文件沿哈希顺序顺延替补，剔除明细全部写入锁文件；某物种剔除后 <200 张则整类剔除。该修订只使用内容哈希元数据，不涉及任何模型输出，且发生在任何 v24 推理之前，不破坏前瞻性质。

**执行结果**：完整审计发现 76 张碰撞，**全部**为 `Phlogopite`↔`Test_OOD/Biotite`（占 Phlogopite 池 320 张的 23.75%）——已达源池级重叠标准，按上条规定将 **Phlogopite 整类剔除**（最终 31 物种），并在论文中披露。其余 31 个入选物种与 v23 三个分区零碰撞。
