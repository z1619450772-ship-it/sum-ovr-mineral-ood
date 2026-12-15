# 无人工前置的自动数据核验

只计算全v23图像字节/严格解码/RGB像素及pHash候选，不训练、不模型前向、不计算正式测试性能，不改变原数据。
会读取正式角色图像做数据指纹，明确记录访问，不能再声称正式图片未读。人工地学/标本/来源许可未由程序代签，作为限制保留。

从项目根`<workspace>`运行：

```bash
bash mineral_ftof/scripts/run_automatic_data_audit.sh test
bash mineral_ftof/scripts/run_automatic_data_audit.sh smoke
bash mineral_ftof/scripts/run_automatic_data_audit.sh start
bash mineral_ftof/scripts/run_automatic_data_audit.sh status
bash mineral_ftof/scripts/run_automatic_data_audit.sh follow
bash mineral_ftof/scripts/run_automatic_data_audit.sh verify
```

CPU8进程、500张一片可恢复。每片打印百分比/速度/ETA。start后台运行，重复start由文件锁拦截；run为前台，不能同时启动两个。smoke与完整结果分开，前者不是全量结论。
结果根`results/automatic_data_audit_v1`。固定pHash半径4，多索引精确枚举该哈希半径候选；它不是所有视觉变换或同标本关系的完备判定。字节重复、RGB像素重复、感知候选分开披露。
存在错误或确切跨角色/跨标签重复时，不自动修改数据或进入正式训练；先计算影响。人工审核选择不做，不等于数据语义与授权被验证。
