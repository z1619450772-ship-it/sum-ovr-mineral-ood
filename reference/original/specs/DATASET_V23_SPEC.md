# dataset_v23 文献式矿物 OOD 数据重建规范

## 目标

在不推翻现有 Fold1-Fold3 近分布 OOD 开发结果的前提下，新增一套更接近
梁凯文毕业论文和 `minerals-14-00627.pdf` 的最终评估数据：

- `ID` 与 `Train_OOD`、`Test_OOD` 三者的**物种标签必须完全不相交**。
- `Train_OOD` 只用于 OE 辅助训练，绝不进入最终 `Test_OOD`。
- `Test_OOD` 是论文级“未知矿物物种”评估集，只在最终一次性推理时读取。

现有 `dataset_v22` 继续保留为历史数据，不删除、不覆盖。

## 磁盘结论

- 工作盘 `<storage>` 当前可用约 `19G`。
- `dataset_v22` 当前占用约 `9.5G`。
- 你贴出的 73 类数据为 `96,567` 张，预计上传后约 `3-6G`，工作盘可以放下。
- 不要把大数据传到 `/tmp` 或系统根目录 `/`，那里只剩约 `3.1G`。

## 目标目录

```text
<workspace>/dataset_v23/
  ID/                         -> 指向 ../dataset_v22/ID
  Train_OOD/                  -> 由 73minerals_screening 中选出的 10 类符号链接组成
  Test_OOD/                   -> 指向 ../dataset_v22/Test_OOD
  73minerals_screening/       -> 你上传的完整 73 类原始数据
```

## 上传 73 类数据

先把本地 Windows 目录完整上传到服务器：

```text
<local-user>\Desktop\30_classes\src\data\73minerals_screening
```

服务器目标路径：

```bash
<workspace>/dataset_v23/73minerals_screening/
```

推荐用 `scp`、`rsync` 或 AutoDL 文件上传功能。以下命令只是示例，请把
`YOUR_SERVER` 换成你的服务器地址：

```bash
rsync -av --progress \
  "<local-user>/Desktop/30_classes/src/data/73minerals_screening/" \
  YOUR_SERVER:<workspace>/dataset_v23/73minerals_screening/
```

## 选定的 Train_OOD 10 类

以下类均来自 73minerals_screening，且与 `Test_OOD`、36 个 ID 类不重叠：

| 目标标签 | 73minerals 源目录 | 样本数 |
|---|---|---:|
| Apatite | Apatite | 687 |
| Barite | Barite(Baryte) | 9322 |
| Dolomite | Dolomite | 1308 |
| Molybdenite | Molybdenite | 625 |
| Muscovite | Muscovite | 787 |
| Rutile | Rutile | 2022 |
| Spinel | Spinel | 791 |
| Titanite | Titanite | 2367 |
| Vesuvianite | Vesuvianite | 1835 |
| Zircon | Zircon | 1746 |

## 保留的 Test_OOD 15 类

继续使用 `dataset_v22/Test_OOD` 的 15 类作为最终未知物种测试：

```text
Adularia, Aegirine, Amber, Biotite, Boracite, Calcite, Celestine,
Goethite, Gypsum, Niccolite, Scheelite, Selenium, Turquoise, Whewellite, Zeolite
```

构建器会强制检查这 15 类与 `Train_OOD` 的物种交集为空。

## 构建步骤

1. 上传 73minerals_screening。
2. 创建目录与符号链接：

```bash
cd <workspace>
bash mineral_ftof/scripts/setup_dataset_v23.sh
```

3. 构建并锁定 manifest：

```bash
cd <workspace>/mineral_ftof
bash scripts/run_env.sh scripts/build_manifest_v23.py \
  --data-root <workspace>/dataset_v23 \
  --output-dir <workspace>/mineral_ftof/manifests_v23
```

成功后会在 `manifests_v23/` 生成 `fold1.csv`、`fold2.csv`、`fold3.csv` 和
`manifest_lock.json`。

## 构建器会强制审计

- ID / Train_OOD / Test_OOD 两两之间 `exact SHA-256` 交集必须为 0。
- Train_OOD 与 Test_OOD 的类别名交集必须为空。
- ID 与 Train_OOD、ID 与 Test_OOD 的类别名交集必须为空。
- 每折仍按 `source_group` 做 80/5/5/10 角色切分。
- 每折仍从 36 个 ID 类中留出 Fold1-Fold3 的近分布开发 OOD。
- `Test_OOD` 不会进入任何 fold manifest。

任何一项失败，构建器都会报错，不会生成可用于训练的结果。

## 纪律

这是**一次性预注册数据版本**。不要为了指标好看反复更换 Train_OOD 类或
Test_OOD 类；如果要换，必须新建 `dataset_v24`、新 spec 和新 manifest。

