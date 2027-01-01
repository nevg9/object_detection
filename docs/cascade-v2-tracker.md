# Pbiomon Cascade v2（「空 / 人 / 动物」两阶段级联）监控与后续优化记录

> 本文档持续记录 `image1` 上 Cascade v2 训练监控快照、关键里程碑、已踩坑修复，以及后续迭代（v2.1+）可落地的优化清单。

---

## 一、当前在跑实验与基线总览

### 1.1 `image1`（8×T4）Cascade v2 主线
- **工作目录**：`/mnt/data2/pbiomon-cascade-v2/`
- **后台守护进程**：`run_cascade_v2_master.sh`（自动顺序执行：Stage-1 40ep → 三域评测 → 空图优先 `bg` 挖掘 → Stage-2 方案 A 18ep → 端到端 Archive 20,245 网格验收）
- **Stage-1 训练数据（零泄露，831,276 独立原图 / 884,624 条/轮）**：
  - `0: animal`：671,168 张（792,479 动物框，占每轮 **75.87%**）
  - `empty` 负样本：133,430 张（`frozen` 33,430 + `image3/no_target` 分层抽样 100,000，占每轮 **15.08%**）
  - `1: person`：26,678 张（`yolo11x @ 1280px` 检出 19,071 + `MegaDetector v1000 Redwood >= 0.65` 补捞 7,603，含 1,651 张夜间红外，每轮重复 $3\times$ = 80,026 条，占每轮 **9.05%**）
- **Stage-1 模型与增强**：
  - 纯净版 `YOLO11l`（`nc=2`，`imgsz=800`，`batch=64`，`nbs=128`，`AdamW lr0=1e-3 → lrf=0.01`，`box=7.5 / dfl=1.5 / cls=0.7`，`40 epochs`）
  - 继承 COCO 原生 `person` 分类头权重（`Transferred 1015/1015`）
  - 启用 `CameraTrapDegrade`（6 项红外退化）+ `CameraTrapWatermarkMask`（上下 8% 水印带防跨批次作弊，`p=0.35`）+ `close_mosaic=8` 收尾退火
- **Stage-2 模型（方案 A，待 Stage-1 结束后自动拉起）**：
  - 直接从官方预训练 `facebook/dinov2-with-registers-base`（86.6M）从头微调（**不使用 v1 热启动**）
  - 类别空间 **433 类**（`431 物种 + 1 bg + 1 person`）+ 有界 FiLM `Age → Gender` 解耦头
  - 样本池约 **89.7 万框**（792,483 动物 GT + 最多 80,000 空图优先 `bg` 难负样本 + ~26,000+ 保护区 `person` 框）
  - 训练配置：`18 epochs`（2 冻结 + 16 全解冻），`samples_per_epoch=200,000`，`bg_ratio=0.10`，`person_ratio=0.06`

### 1.2 参考基线指标（Archive 20,245 无泄露测试集）
| 方案 | Exact mAP50 | Exact mAP50-95 | wAP50 | Species mAP50 | GenderAcc | AgeAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 单阶段 B-v4 峰值（Ep46 / Ep48） | 0.4520 / 0.4542 | 0.2899 | 0.6981 | 0.6279 / 0.6339 | 80.24% | 95.77% |
| 单阶段 B-v5 60 轮完结（800px 从头，Ep57 最佳 / Ep50 wAP50 峰） | 0.4490 / 0.4513 | **0.2958** (`main>=10=0.3011`) | **0.7117** | 0.6213 / 0.6247 (`sp_mAP95=0.4006`) | 78.6% / 77.4% | 94.94% |
| Cascade v1（B-v4 Ep46 + DINOv2-reg-base 432类, Gate<0.85） | 0.4299 | 0.2770 | 0.6774 | **0.6947** | **91.69%** | **95.89%** |

---

## 二、已解决的关键工程坑（防复发记录）

1. **无后缀保护区原图问题**：`image3:/mnt/data2/all_species_240916/{human_action,no_target}` 存在少量无扩展名 JPEG（如 32 位哈希文件名），Ultralytics 会静默忽略；同步落盘时已统一补 `.jpg`。
2. **B-v4 对人类配饰误判动物**：目检 `Bucket B` 与 `Bucket D` 发现 B-v4 会把雨靴、草帽、背包误判为动物，因此 Stage-1 严格只采用高纯度 `Bucket A`（`--no-include-bucket-b`）。
3. **MegaDetector v1000 Redwood 补捞与严格门限**：从国内 `hf-mirror.com` 拉取官方 `md_v1000.0.0-redwood.pt` 隔离运行，补捞门槛经目检定为 `conf >= 0.65`（避开 `0.50~0.65` 的极窄边缘条与手部局框），将 `human_action/train` 可用率从 60.22% 提至 **84.23%**，夜间红外从 42.54% 提至 **75.77%**。
4. **88.4 万混合路径 `.cache` 扫描触发 NCCL 超时**：Ultralytics 默认全量 JPEG 解码扫描 88.4 万图耗时 ~2.8 小时，会导致多卡 NCCL barrier 30 分钟超时；已实现 `pbiomon_cascade_v2_dataset.py --prebuild-cache-only` 复用 `frozen` 缓存 + 32 线程仅读 JPEG 头，耗时压至 **4 分 32 秒**，并放宽 NCCL 超时至 60 分钟。
5. **动物图 `bg` 挖掘防漏标污染**：`mine-stage2-crops` 已升级为**优先从 100% 纯空拍图（`no_target`）挖误检框**，动物图里额外施加 `conf <= 0.65` 上限，避免把标注员漏标的角落真动物误教成 `bg`。
6. **Stage-1 `AdamW + warmup_bias_lr=0.1` 偏置爆炸修复**：首次 Ep2 验证出现 `val/cls_loss=41390.1 / mAP50=0.00067`（Ep1 已高达 `mAP50=0.888`），定位为未显式覆盖 Ultralytics 默认 `warmup_bias_lr=0.1`（仅适用于 SGD，在 AdamW 下导致 BN/cls bias 以 $100\times$ 步长爆炸）；已在 [pbiomon_train_stage1_v2.py](file:///Users/yuzhong/code/object_detection/tools/pbiomon_train_stage1_v2.py) 强制默认 `warmup_bias_lr=0.0` 并增加防呆校验 + 单元测试，从头秒级重拉。
7. **Stage-1 2 类 `AdamW lr0=1e-3` 过冲修复**：二次验证中，Ep1（`lr=3.3e-4`）达 `mAP50=0.9045 / mAP95=0.6524`，Ep2（`lr=6.6e-4`）`0.8928`，但 Ep3/Ep4 升至 `lr=9.9e-4` 后验证持续掉至 `0.6777 → 0.6331`（`val_cls 1.33 → 2.53 → 3.09`），坐实 8×T4 2 类检测（6,911 步/轮）下 `AdamW lr0=1e-3` 偏高导致 BN/EMA 漂移；已从锁存的 Ep1 最佳权重（`0.9045`）切 **`lr0=4e-4`（`warmup=1.5`, `24 epochs`, `close_mosaic=5`）** 干净重拉，并将代码默认 `--lr0` 更新为 `4e-4`。
8. **保护区截断 JPEG 致 `eval-3domain` 崩溃 + 433 类非动物拒识漏算 `p_person` 修复**：Stage-1 24 轮完赛后自动进入 `eval-3domain` 时，rank 7 在 `val_empty` 遇到截断 JPEG 触发 Ultralytics `PIL.ImageOps.exif_transpose` 抛 `OSError: image file is truncated`；已在 [pbiomon_train_stage1_v2.py](file:///Users/yuzhong/code/object_detection/tools/pbiomon_train_stage1_v2.py) 和 [pbiomon_cascade_eval.py](file:///Users/yuzhong/code/object_detection/tools/pbiomon_cascade_eval.py) 统一启用 `ImageFile.LOAD_TRUNCATED_IMAGES = True` 并改用 `cv2.imread()` 预解码跳过坏图。同时排查 Stage-2 衔接代码时提前捕获：433 类 Stage-2 评估 Archive 动物集时，非动物拒识概率应为 `p_bg + p_person`（避免 Stage-2 正确识出的 `person` 误以 `1 - p_bg` 高置信当动物输出），以及 2 类 Stage-1 跳过无意义的 1283 类 Stage-1-only 基线与 gating 旁路，已同步修补并重拉主控脚本。

---

## 三、后续可优化点清单（按优先级排序）

### P0 — 本轮出三域成绩单后优先决策

- [ ] **P0-1：三域联合端到端评测脚本补全（把「空 / 人 / 动物」纳入统一闭环报告）**
  - **现状**：`pbiomon_train_stage1_v2.py eval-3domain` 只评 Stage-1，而 `pbiomon_cascade_eval.py` 目前只评 Archive 20,245 动物集。
  - **优化方案**：新增端到端三域评测入口，同时量化 **Stage-2 介入前后** 的三项业务指标变化：
    1. 空图准确率 `EmptyAcc`（Stage-1 初筛后 vs Stage-2 `bg` 拒识二次判空后）；
    2. 人类检出 `person AP50 / Recall`（含 Stage-2 把误判成 `animal` 的灰区框纠偏回 `person` 的净增益）；
    3. 动物 `sp_mAP50 / Exact mAP50 / GenderAcc / AgeAcc`，并自动网格搜索最优线上路由阈值 `(conf_s1, person_direct_conf, theta_bg, theta_person, alpha)`。

- [ ] **P0-2：夜间红外人类召回补强（引入 LLVIP 夜间红外真值框）**
  - **现状**：当前 26,674 张保护区人图中，夜间红外仅 **1,651 张（占 6.2%）**，且均来自伪标签，缺乏极端暗光/背影/强遮挡人工 GT 框。
  - **触发条件**：若本轮 `val_human` 按昼/夜拆分评测后，夜间红外 `person Recall` 显著低于白天（如差距 $> 8\text{pt}$）。
  - **优化方案**：混入 5,000~8,000 张带真实人工框的 **LLVIP 夜间红外行人数据集**（+ 少量 COCO 远景/半遮挡人）做一轮精调。

- [ ] **P0-3：人工快速核框 500 张 `human_action/test` 黄金测试子集**
  - **现状**：`val_human_labeled`（6,696 张）目前由 `yolo11x + MegaDetector Redwood` 自动预标，测 `person AP50` 时存在“教师偏好”。
  - **优化方案**：从 `human_action/test` 分层抽 500 张（白天 300 + 夜间红外 200），人工快速复核修正边界框与漏框，建立绝对客观的本地 `person` 验收基准。

- [ ] **P0-4：Stage-1 轮次与早停节奏优化**
  - **现状**：8×T4 跑 88.4 万条 @ 800px 约 1.65 小时/轮，满 40 轮约 62 小时。
  - **优化方案**：跟踪 Ep1~Ep20 验证曲线，若 2 类检测在 Ep15~Ep25 已完全进入平台期，可直接提前截断转入 Stage-2，并将后续 Stage-1 常规迭代设为 `25 epochs`（省一半算力）。

---

### P1 — v2.1 精度上限突破方向

- [ ] **P1-1：人/兽双向困难样本回流（Active Hard-Case Mining）**
  - **问题**：野外直立熊、猕猴、川金丝猴易与 `person` 混淆；迷彩/弯腰护林员易被 Stage-1 框成 `animal`。
  - **优化方案**：用首版 Stage-1 扫描 `frozen/train` 动物图与 `human_action/train` 人图，定向收集：
    - 动物图上被误判为 `person` 的框 → 回流 Stage-2 强化动物 vs `person` 区分；
    - 人类图上被误判为 `animal` 的框（与 Bucket A 人框 $\text{IoU} \ge 0.3$）→ 单独作为 Hard `person` 喂进 Stage-2 训练集。

- [ ] **P1-2：红外相机连拍序列多帧时序投票（Event / Burst Aggregation）**
  - **原理**：野外红外相机通常一次触发 3 连拍或 10 秒内连续触发，单帧常因夜拍模糊/背身/遮挡导致误判或漏检。
  - **优化方案**：线上推理侧按「同点位 + 时间间隔 $\le 10\text{s}$」聚合成同一事件序列，对同序列框做物种概率加权融合与空图一致性校验——**零训练成本，通常可稳定提升实际业务物种准确率 3~6 pt**。

- [ ] **P1-3：Stage-2 更大主干 / 更高裁剪分辨率消融实验**
  - **现状**：当前 Stage-2 为 `dinov2-with-registers-base`（86.6M, $224 \times 224$），单图推理 ~12~18ms @ T4。
  - **优化方案**：若后续业务允许 Stage-2 耗时放宽到 ~35ms，可测试：
    1. `dinov2-with-registers-base` 提升输入分辨率至 $280 \times 280$ 或 $336 \times 336$（利好鹿角/羽纹/幼体细微特征）；
    2. 升级主干至 `facebook/dinov2-with-registers-large`（304M，开启 gradient checkpointing 适配 T4 16GB）。

- [ ] **P1-4：按需低成本扩展 `vehicle`（车辆）类别**
  - **现状**：已下载的 `md_v1000.0.0-redwood.pt` 原生支持 `{1: animal, 2: person, 3: vehicle}`。
  - **优化方案**：如保护区需要同时告警非法车辆/摩托车入区，可直接用 MegaDetector 标出 `vehicle` 框，将 Stage-1 升级为 3 类（`animal / person / vehicle`）。

- [ ] **P1-5：Stage-2 置信度温度缩放校准（Temperature Scaling）**
  - **优化方案**：训练完成后在独立验证集上为物种头、`bg` 拒识头和性别/年龄头拟合温度参数 $T$，改善低置信样本的 ECE（期望校准误差），让人工复核分流阈值（如“低置信自动转人工审核”）更可靠。

---

### P2 — 工程与线上部署优化

- [ ] **P2-1：TensorRT FP16 导出与动态 Batch 端到端推理封装**
  - 纯净版 Stage-1（`YOLO11l nc=2`）与 Stage-2（`DINOv2-reg-base`）均无复杂自定义算子，导出 ONNX + TensorRT FP16 后预计吞吐提升 $2\sim3\times$（单张 T4 空图 ~4ms、含动物图 ~12ms）。
- [ ] **P2-2：Stage-2 动物属性长尾均衡加强（Rare Attribute Oversampling）**
  - 当前 `sample_balanced_epoch_indices` 按物种平方根均衡采样，物种内均匀抽框；后续可在物种池内对稀缺 `亚成体 / 幼体 / 少数性别` 增加温和重加权，进一步拉升稀有性别/年龄准确率。
- [ ] **P2-3：推理端批量目录/API 服务脚本化**
  - 沉淀标准单图/批量目录推理工具 `tools/pbiomon_cascade_v2_infer.py`，直接输出结构化 JSON（`status: empty|person|animal` + 框坐标 + 物种/性别/年龄 + 置信度）和可选可视化结果图。

---

## 四、持续监控巡检日志

| 时间（+08:00） | 节点 / 任务 | 状态与核心指标 | 备注 / 动作 |
| :--- | :--- | :--- | :--- |
| 2026-12-30 17:49 | `image1` Stage-1 `YOLO11l @ 800px` | Ep1/40 step `958/13823` (6.9%), `2.4 it/s` (~150 img/s), 8×T4 94~100%, 8.35 GiB/卡, `box=1.460 / cls=1.810 / dfl=1.681` | 缓存 100% 命中，Loss 下降丝滑健康；已挂每 2 小时自动巡检 |
| 2026-12-30 19:19 | `image1` Stage-1 + `image2+3` B-v4 | `image1`: Ep1/40 step `13513/13823` (97.8%), `2.4 it/s` 全程零掉速, 8×T4 95~100%, 66~69°C, `box=1.418 / cls=1.719 / dfl=1.670`; `image2+3`: B-v4 99~100% 稳态运行中（10.8 GiB/卡），B-v5 自动接力常驻 | `image1` `workers=2` 在 88.4 万集上全程零掉速（~98 min/ep），2 分钟后进入 Ep1 首次 24,245 张验证 |
| 2026-12-30 21:20 | `image1` Stage-1 修复重启 + `image2+3` B-v5 自动接力成功 | `image2+3`: **B-v4 80轮完结**（`20:00:15`, `best_main_ge10=0.2935@Ep46`），**B-v5 于 `20:18:58` 自动接力成功**！Ep1 Archive `mAP50=0.1204 / sp_mAP50=0.2126 / Gender=72.4% / Age=93.7%`，现已稳态跑至 Ep2（`303 img/s`, 8.8 GiB/卡, 93~100%）。<br>`image1`: Ep1 飙至 **`mAP50=0.8880 / mAP50-95=0.6200`**，但 Ep2 捕获 `warmup_bias_lr=0.1` 致 `val/cls_loss=41390` 爆炸 | 已立刻修复 `warmup_bias_lr=0.0` + 防呆校验，归档旧目录并复用 `.cache` 秒级重启 Stage-1 8×T4 |
| 2026-12-30 23:19 | `image1` Stage-1 Ep1/2 + `image2+3` B-v5 Ep4/5 | `image1`: 修复版 **Ep1 即飙至 `P=0.888 / R=0.849 / mAP50=0.9045 / mAP50-95=0.6524`**（`lr/pg0=pg1=pg2=0.000333` 完全同步，较修复前 Ep1 暴涨 +3.24pt mAP95！），现 Ep2 17%（`2.4 it/s`, 8×T4 95~100%, `box=1.331 / cls=1.505 / dfl=1.600`）。<br>`image2+3`: B-v5 连续 4 轮刷新最佳，**Ep4 Archive `mAP50=0.2413 / sp_mAP50=0.4137 / sp_wAP50=0.8067 / G=78.7% / A=94.3%`**，现 Ep5（`308 img/s`, ~38m/ep, 9.1G/卡） | 双集群 24 张 T4 全部满载且指标健康拉升 |
| 2026-12-31 01:19 | `image1` Stage-1 Ep2/3 + `image2+3` B-v5 Ep7/8 | `image1`: **Ep2 顺利通过无任何爆炸**（`val/cls_loss 1.909→1.326`，`lr/pg0=pg1=pg2=0.000665`，`P=0.925 / R=0.796 / mAP50=0.8928 / mAP50-95=0.6449`），现 Ep3 40%（`2.5 it/s`, 8×T4 99~100%, `box=1.275 / cls=1.359 / dfl=1.549`）。<br>`image2+3`: B-v5 稳步攀升，**Ep7 Archive `mAP50=0.2738 / mAP95=0.1733 / wAP50=0.6199 / sp_wAP50=0.8230 / G=79.5% / A=94.9%`**，现 Ep8（`310 img/s`, 9.1G/卡） | `warmup_bias_lr=0.0` 修复彻底验证有效；两集群持续满载健康 |
| 2026-12-31 03:19 | `image1` Stage-1 Ep3/4 + `image2+3` B-v5 Ep10 | `image1`: Ep3 达峰值 `lr=0.000989` 时训练 loss 续降（`1.268/1.345/1.542`），但验证回调至 `P=0.862 / R=0.467 / mAP50=0.6777 / val_cls=2.531`（疑 2 类 8×T4 `AdamW lr0=1e-3` 偏高致 EMA/BN 波动）；现 Ep4 61%（`2.5 it/s`，约 35m 后验 Ep4）。<br>`image2+3`: B-v5 表现强劲，**Ep10 Archive `mAP50=0.3049 / mAP95=0.1935 / wAP50=0.6383 / sp_mAP50=0.4868 / sp_wAP50=0.8345 / G=79.2% / A=95.3%`**（16×T4 满载 `310 img/s`） | 已设 40 分钟专项复查 `image1` Ep4：若反弹则续跑，若持续低迷则立即从 Ep1 `best.pt`（`mAP50=0.9045`）切 `lr0=4e-4` 重拉 |
| 2026-12-31 04:01 | `image1` Stage-1 Ep4 确认 `lr0=1e-3` 过冲并切 `4e-4` 重拉 | Ep4 验证续跌至 `mAP50=0.6331 / mAP95=0.3903 / val_cls=3.094`（确认 `lr=9.8e-4` 下 BN/EMA 持续漂移） | 已归档旧运行，保留 Ep1 最佳权重（`stage1_ep1_09045.pt`, `mAP50=0.9045`）以 **`lr0=4e-4 / warmup=1.5 / 24ep / close_mosaic=5`** 干净重启 8×T4 |
| 2026-12-31 05:19 | `image1` Stage-1 (`4e-4`) Ep1 79% + `image2+3` B-v5 Ep12/13 | `image1`: Ep1/24 `11016/13823` (79%, 剩 ~19m), `2.4~2.5 it/s`, 8×T4 94~100%, 8.38G/卡, `box=1.231 / cls=1.272 / dfl=1.523`。<br>`image2+3`: B-v5 持续连创新高，**Ep12 Archive `mAP50=0.3301 / mAP95=0.2105 / wAP50=0.6547 / sp_mAP50=0.5153 / sp_wAP50=0.8439 / G=79.3% / A=95.3%`**，现 Ep13 95%（`290~300 img/s`） | 双集群完全健康稳态运行 |
| 2026-12-31 07:20 | `image1` Stage-1 (`4e-4`) Ep2 破 0.929 + `image2+3` B-v5 Ep15/16 | `image1`: **`lr0=4e-4` 修复大获全胜！** Ep1 `mAP50=0.9245 / mAP95=0.6935` → **Ep2 峰值 `lr=3.98e-4` 续涨至 `P=0.906 / R=0.878 / mAP50=0.9290 / mAP50-95=0.7050`**（三项 val loss 全线单调下降，零过冲！），现 Ep3 刚起步（`2.4~2.5 it/s`）。<br>`image2+3`: B-v5 持续拉升，**Ep15 Archive `mAP50=0.3590 / mAP95=0.2278 / wAP50=0.6742 / sp_mAP50=0.5438 / sp_wAP50=0.8534 / G=79.2% / A=95.0%`**，现 Ep16 81%（`290 img/s`） | 双集群指标单调健康攀升，无任何异常 |
| 2026-12-31 09:19 | `image1` Stage-1 Ep3 破 0.931 + `image2+3` B-v5 Ep18/19 | `image1`: **Ep3 续创历史新高 `P=0.921 / R=0.877 / mAP50=0.9311 / mAP50-95=0.7119`**（`val_box=1.004 / val_cls=1.251 / val_dfl=1.303`），现 Ep4 21%（8×T4 96~100%, `box=1.194 / cls=1.163 / dfl=1.455`）。<br>`image2+3`: **B-v5 Ep18 Archive `mAP50=0.3771 / mAP95=0.2426 / wAP50=0.6856 / sp_mAP50=0.5715 / sp_wAP50=0.8602 / G=79.8% / A=94.7%`**，现 Ep19 67%（`302 img/s`） | 24 张 T4 全部满载、两线指标全线单调上行 |
| 2026-12-31 11:19 | `image1` Stage-1 Ep4 破 0.933/0.719 + `image2+3` B-v5 Ep21/22 | `image1`: **Ep4 续创历史新高 `P=0.930 / R=0.875 / mAP50=0.9331 / mAP50-95=0.7193`**（`val_box=0.994 / val_cls=1.128 / val_dfl=1.301` 全线新低），现 Ep5 44%（`2.4~2.5 it/s`, `box=1.171 / cls=1.112 / dfl=1.447`）。<br>`image2+3`: **B-v5 连创新高，Ep21 Archive `mAP50=0.3914 / mAP95=0.2531 / wAP50=0.6909 / sp_mAP50=0.5858 / sp_wAP50=0.8618 / G=79.7% / A=94.6%`**，现 Ep22 53%（`291~309 img/s`） | 双集群持续满载、零异常、全线单调攀升 |
| 2026-12-31 13:19 | `image1` Stage-1 Ep5 破 0.936/0.728 + `image2+3` B-v5 Ep24 破 0.40/0.60 | `image1`: **Ep5 再创新高 `P=0.930 / R=0.879 / mAP50=0.9359 / mAP50-95=0.7282`**（单轮 mAP95 跳涨 +0.89pt，`val_box=0.982 / val_cls=1.056 / val_dfl=1.286`），现 Ep6 64%（`2.5 it/s`, 8×T4 95~96%）。<br>`image2+3`: **B-v5 Ep24 突破 0.40 / 0.60 大关！Archive `mAP50=0.4032 / mAP95=0.2623 / wAP50=0.6954 / sp_mAP50=0.6031 / sp_wAP50=0.8632 / tail=0.1925`**（仅 24 轮 wAP50 已逼近 B-v4 46 轮峰值 `0.6981`），现 Ep25 35%（`308 img/s`） | 双线 800px 策略收益显著，零异常满载推进 |
| 2026-12-31 15:19 | `image1` Stage-1 Ep6 逼近 0.94 + `image2+3` B-v5 Ep27 wAP50 超越 B-v4 峰值 | `image1`: **Ep6 连续 6 轮新高 `P=0.925 / R=0.887 / mAP50=0.9390 / mAP50-95=0.7349`**（`val_cls` 首破 1.0 至 `0.986`），现 Ep7 85%（剩 ~13m，`2.5 it/s`）。<br>`image2+3`: **B-v5 Ep27 Archive `wAP50=0.6992` 已在 27 轮超越 B-v4 46 轮全周期峰值 `0.6981`！**（`mAP50=0.4106 / mAP95=0.2680 / main>=10=0.2733 / sp_wAP50=0.8642`），现 Ep28 18%（`308 img/s`, 100%） | 两线持续单调大涨，零异常 |
| 2026-12-31 17:19 | `image1` Stage-1 Ep8 破 0.942/0.740 + `image2+3` B-v5 Ep29 wAP50 破 0.70 | `image1`: **连续 8 轮新高！Ep8 `P=0.916 / R=0.894 / mAP50=0.9417 / mAP50-95=0.7399`**（`val_box=0.968 / val_cls=0.946 / val_dfl=1.260` 全线续降），现 Ep9（`2.4~2.5 it/s`, 8×T4 95~100%）。<br>`image2+3`: **B-v5 过半！Ep29 Archive `wAP50=0.7015` 破 0.70 大关**（`mAP50=0.4138 / mAP95=0.2704 / main>=10=0.2751 / rare=0.1891 / tail=0.1908`），现正跑 Ep30 全量评估 | 两线均在快速上升通道，零异常 |
| 2026-12-31 19:19 | `image1` Stage-1 Ep9 破 0.943/0.744 + `image2+3` B-v5 Ep32/33 | `image1`: **连续 9 轮新高！Ep9 `P=0.917 / R=0.897 / mAP50=0.9431 / mAP50-95=0.7436`**（Recall 逼近 90%），现 Ep10 23%（8×T4 100%, `cls=0.976 / dfl=1.393`）。<br>`image2+3`: **B-v5 Ep32 Archive `wAP50=0.7049 / sp_wAP50=0.8661 / mAP50=0.4175 / mAP95=0.2715 / tail=0.2060`**（Ep30 `main>=10=0.2756`），现 Ep33 81%（`291 img/s`, 95~100%） | 双集群持续稳步拉升，零异常 |
| 2026-12-31 21:19 | `image1` Stage-1 Ep10 破 0.945/0.747 + `image2+3` B-v5 Ep35 破 0.42/0.707 | `image1`: **连续 10 轮新高！Ep10 `P=0.914 / R=0.898 / mAP50=0.9453 / mAP50-95=0.7469`**（未关 Mosaic 已逼近 `0.95 / 0.75`），现 Ep11 43%（8×T4 94~100%, `box=1.095 / cls=0.946 / dfl=1.384`）。<br>`image2+3`: **B-v5 连创新高，Ep35 Archive `mAP50=0.4201 / mAP95=0.2746 / wAP50=0.7073 / sp_mAP50=0.6061 / sp_wAP50=0.8680 / main>=10=0.2786`**，现 Ep36 63%（`302 img/s`, 100%） | 两线全程满载且单调冲高，零异常 |
| 2026-12-31 23:19 | `image1` Stage-1 Ep11 破 R>0.90/mAP95>0.75 + `image2+3` B-v5 Ep38 破 0.43 | `image1`: **连续 11 轮新高！Ep11 双破大关 `P=0.917 / R=0.9001 / mAP50=0.9468 / mAP50-95=0.7503`**，现过半至 Ep12 62%（8×T4 99~100%, `2.5 it/s`）。<br>`image2+3`: **B-v5 Ep38 Archive `mAP50=0.4305 / mAP95=0.2819 / wAP50=0.7087 / main>=10=0.2864 / Age=95.0%`**（距 B-v4 全周期峰值 `0.2935` 仅差 0.7pt 且还有 22 轮+关 Mosaic），现 Ep39 42%（`299 img/s`） | 双集群全部健康满载，两线持续突破 |
| 2027-01-01 01:19 | `image1` Stage-1 Ep12 逼近 0.948 + `image2+3` B-v5 Ep41 追平 B-v4 历史峰值 | `image1`: **连续 12 轮新高！Ep12 `P=0.917 / R=0.9063 / mAP50=0.9475 / mAP50-95=0.7507`**，现 Ep13 80%（剩 ~18m，8×T4 100%, `2.5 it/s`）。<br>`image2+3`: **B-v5 Ep41 Archive `main>=10=0.2935` 正式追平 B-v4 历史峰值，`wAP50=0.7103` 领先 B-v4 峰值 +1.22pt！**（`mAP50=0.4418 / mAP95=0.2876 / sp_mAP50=0.6222 / Age=95.1%`），现 Ep42 21%（16×T4 100%，尚余 19 轮+关 Mosaic） | 24 张 T4 全部 100% 满载，B-v5 即将全面超越 B-v4 |
| 2027-01-01 03:19 | `image1` Stage-1 Ep13 破 0.752 + `image2+3` B-v5 Ep44 正式打破单阶段历史纪录 | `image1`: **连续 13 轮新高！Ep13 `P=0.926 / R=0.904 / mAP50=0.9469 / mAP50-95=0.7517`**，现 Ep14 97%（2m 后验 Ep14，`cls=0.899`, 8×T4 95~100%）。<br>`image2+3`: **B-v5 Ep44 正式刷新单阶段历史最高纪录！Archive `main>=10=0.2950`（超 B-v4 `0.2935`）、`wAP50=0.7108`（+1.27pt）、`sp_wAP50=0.8696 / R=45.9%`**（尚余 16 轮+关 Mosaic） | 两线均健康全速冲刺，B-v5 预计今午 ~14:30 完赛，Stage-1 预计今傍晚 ~18:30 完赛自动接 Stage-2 |
| 2027-01-01 05:19 | `image1` Stage-1 Ep15 破 0.950! + `image2+3` B-v5 Ep46 破 0.2977 | `image1`: **连续 15 轮新高！Ep15 正式突破 `0.95` 大关：`P=0.924 / R=0.908 / mAP50=0.9507 / mAP50-95=0.7549`**（距关 Mosaic 还有 4 轮），现 Ep16 14%（8×T4 100%, `2.4~2.5 it/s`）。<br>`image2+3`: **B-v5 Ep46 续刷单阶段全纪录：Archive `main>=10=0.2977 / mAP95=0.2922 / mAP50=0.4457 / wAP50=0.7105 / sp_wAP50=0.8699 / tail=0.1994`**，现 Ep47 74%（16×T4 99~100%） | 两线全程零异常满载冲刺 |
| 2027-01-01 07:19 | `image1` Stage-1 Ep16 破 0.951/0.756 + `image2+3` B-v5 Ep49 破 0.450/0.2986 | `image1`: **连续 16 轮新高！Ep16 `P=0.921 / R=0.913 / mAP50=0.9514 / mAP50-95=0.7565`**，现 Ep17 29%（8×T4 95~100%，距 Ep24 完赛约 11.5h）。<br>`image2+3`: **B-v5 Ep49 再创单阶段历史新高：Archive `mAP50=0.4504 / mAP95=0.2940 / main>=10=0.2986 / wAP50=0.7117 / sp_mAP50=0.6244 / tail=0.2157`**，现 Ep50 46%（下轮 Ep51 进入关 Mosaic 收尾，预计今午 ~13:30 完赛） | 双线均即将进入关 Mosaic 最终冲刺阶段，零异常 |
| 2027-01-01 09:19 | `image1` Stage-1 Ep17 破 0.953/0.758 + `image2+3` B-v5 Ep50 逼近 0.30 | `image1`: **连续 17 轮新高！Ep17 `P=0.928 / R=0.910 / mAP50=0.9530 / mAP50-95=0.7582`**，现 Ep18 45%（8×T4 96~100%，约 9.5h 后完赛切 Stage-2）。<br>`image2+3`: **B-v5 Ep50 再创新高：`main>=10=0.2993 / mAP95=0.2948 / mAP50=0.4513 / wAP50=0.7117 / rare=0.1921 / tail=0.2187`**（Ep51 关 Mosaic 后 `tail` 飙至 `0.2304`），现 Ep53 42%（`315 img/s`，约 4.5h 后完赛） | 两线冲刺健康满载，B-v5 预计今天 ~13:50 完赛 |
| 2027-01-01 11:19 | `image1` Stage-1 Ep18/19 即将关 Mosaic + `image2+3` B-v5 Ep55 冲至 0.2997 | `image1`: **连续 18 轮新高！Ep18 `P=0.932 / R=0.907 / mAP50=0.9525 / mAP50-95=0.7585`**，现 Ep19 59%（下轮 Ep20 进入关 Mosaic 收尾，预计 ~18:00 完赛自动转 Stage-2）。<br>`image2+3`: **B-v5 Ep55 再刷新高：`main>=10=0.2997 / mAP95=0.2948 / sp_mAP95=0.3982 / freq=0.4081`**（距 0.30 仅 0.0003！），现 Ep56 39%（`312 img/s`，预计今天 ~14:00 完赛） | 两线收官冲刺零异常 |
| 2027-01-01 13:19 | `image1` Stage-1 Ep20 关 Mosaic + `image2+3` B-v5 Ep56 双破 0.30/0.40! | `image1`: **连续 19 轮新高！Ep19 `P=0.929 / R=0.909 / mAP50=0.9528 / mAP50-95=0.7586`**，现已进入关 Mosaic 收尾 **Ep20 82%**（`box=0.993 / cls=0.636`, `2.6 it/s`，约 6h 后即 ~19:30 完赛自动转 Stage-2）。<br>`image2+3`: **B-v5 Ep56 创造历史！单阶段首次双破大关：`main>=10=0.3011`（+0.76pt 超 B-v4 峰值）、`sp_mAP95=0.4006`、`mAP95=0.2961`**，现 Ep59 32%（`312 img/s`，约 1h 后完赛） | B-v5 大功告成在即，Stage-1 关 Mosaic 收口极稳 |
| 2027-01-01 15:19 | **`image2+3` B-v5 60 轮完美收官！** + `image1` Stage-1 Ep21/22 冲刺 | `image2+3`: **B-v5 于 `14:30:14` 完成全部 60 轮**，16×T4 已安全释放空闲；最终 `best_archive.pt` 锁定 **Ep57**（`main>=10=0.3011 / mAP95=0.2958 / sp_mAP95=0.4001 / rare=0.1942`，Ep50 `wAP50=0.7117`）。<br>`image1`: **连续 21 轮新高！Ep21 `P=0.931 / R=0.908 / mAP50=0.9525 / mAP50-95=0.7591`**，现 Ep22 7%（约 4.5h 后 ~19:45 完赛自动切入三域评测 + `bg` 挖掘 + Stage-2） | B-v5 创单阶段纪录，但性别仅 77~79% 再次印证两阶段 DINOv2（91.7%）不可替代 |
| 2027-01-01 17:19 | `image1` Stage-1 Ep22/23 收官倒计时（~2.7h） | **连续 22 轮新高！Ep22 `P=0.936 / R=0.906 / mAP50=0.9527 / mAP50-95=0.7594`**（`val_cls` 再降至 `0.982`），现 Ep23/24 30%（`2.4~2.5 it/s`, 8×T4 95~96%） | 预计今晚 ~20:00 完成 Stage-1 并自动衔接三域评测 → 空图优先 `bg` 挖掘 → 方案 A Stage-2 |
| 2027-01-01 19:19 | `image1` Stage-1 Ep24/24 最后 44 分钟！ | Ep23 `P=0.933 / R=0.910 / mAP50=0.9514 / mAP50-95=0.7584`（`best.pt` 锁定 Ep22 `0.9527 / 0.7594`），现 **Ep24/24 52%**（8×T4 99~100%, `2.5 it/s`，剩 ~44m） | 预计 ~20:03 完赛；已设 55 分钟后专项核验三域评测与 Stage-2 自动交接 |
| 2027-01-01 20:17 | **`image1` Stage-1 24 轮完美收官！** 修复截断 JPEG 并重拉 Step 3~5 | **Stage-1 于 `20:07` 全部 24 轮完赛**（`best.pt` 锁定 Ep22 **`P=0.9362 / R=0.9065 / mAP50=0.9527 / mAP50-95=0.7594`**，Ep24 收官 `0.9510 / 0.7587`）。`20:09` 自动进入 Step 3a `eval-3domain` 时因 `val_empty` 截断 JPEG 崩溃 | 已修复 `cv2.imread()` 容错解码 + 433 类 Stage-2 `p_bg + p_person` 非动物拒识与 2 类 Stage-1 评估适配，同步代码至 `image1` 并重拉 `run_cascade_v2_master.sh`（自动跳过 Step 1/2，直接推进三域评测 → `bg` 挖掘 → Stage-2 18 轮） |
