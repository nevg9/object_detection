# 两阶段模型的 Exact mAP50 实验

2027-01-02，image1。原 Archive 作为开发回归集，目标为完整类别 mAP50 至少 60%。保留第一次冻结划分、第 22 轮第一阶段检测器、42,116 个动物候选框和单次 224 像素裁剪，不做翻转融合。第二阶段的对照权重都使用第 18 轮 EMA。测试数据没有进入分类头训练，Archive 已多次用于比较和选方案。泛化效果仍需独立时段或点位验证。

## 已经验证的变化

以[三域评测](../tools/pbiomon_cascade_v2_joint_eval.py)中全部动物候选的排名为准。1,283 个合法完整标签里，395 个出现在本次 20,245 张图、22,342 个标注框中，对这些类别的 AP50 取等权平均。保留“无法区分”。每个候选最多输出 12 个完整类别，最低分数 0.001。下表为百分制。

| 方案 | Exact mAP50 | Exact mAP50–95 | wAP50 | 物种 mAP50 |
| --- | ---: | ---: | ---: | ---: |
| v2 | 45.12 | 28.75 | 69.02 | 67.82 |
| A，物种内无放回循环 | 43.48 | 27.58 | 69.06 | 66.85 |
| v2 加 25% 年龄分类头 | 45.84 | 29.26 | 68.73 | 67.82 |
| v2 加 15% 完整类别分类头 | 46.35 | 29.64 | 69.54 | 67.82 |
| v2 加 25% 完整类别分类头 | 46.86 | 29.96 | 69.51 | 67.82 |
| 上一行修正取样频次 | 46.69 | 29.83 | 69.63 | 67.82 |
| 频次修正后加入 20% 的物种分数 | 46.87 | 29.96 | 69.56 | 67.79 |
| 再依据训练样本数降低小类的额外权重 | 46.88 | 29.98 | 69.55 | 68.37 |
| 同物种排序损失，保留相同推理结构 | **47.10** | **30.14** | **69.63** | **68.37** |

小类降权版得到 0.4688117168。频次修正前直接按 25% 融合，雌性和成体召回分别下降 1.39 和 1.16 个百分点。修正和降低小类权重后分别下降 0.39 和 0.57 个百分点，相对 v2 通过[回退检查](cascade-v21-source-split.md)。小类降权本身贡献不到 0.10 个百分点，不能据此断言稳定的总体改善。尚未发布模型。

原图筛查使用检测置信度 0.20、背景阈值 0.70、转人阈值 0.50 并保护第一阶段人框。各状态召回的分母包括漏检和物种判错。年龄召回要求物种、年龄均正确，性别召回要求物种、性别均正确。照片和视频要求首选完整标签正确。

| 召回率 | v2 | 频次修正、物种融合及小类降权 |
| --- | ---: | ---: |
| 归档照片 | 68.83 | 68.64 |
| 归档视频 | 61.00 | 62.44 |
| 成体 | 84.91 | 84.34 |
| 亚成体 | 38.25 | 43.40 |
| 幼体 | 35.05 | 37.11 |
| 雌性 | 70.30 | 69.91 |
| 雄性 | 74.07 | 73.58 |

检测框、背景与人物路由没有变化。动物框召回保持 92.13%，空拍和人图无动物报警率分别为 96.21%、99.28%，人图人物召回为 94.54%。

## 第一阶段的准确率

原报告使用训练脚本的单类 AP 算法，框 AP50 为 95.42%。为便于与完整类别对照，[联合评测器](../tools/pbiomon_cascade_eval.py)在 `animal_boxes.detector_joint_metrics` 中增加同口径的框指标。将所有动物视为一类，沿用联合评测的一对一匹配、置信度排序和 Ultralytics 8.4.220 的 AP 汇总。保留原有字段与算法，两个数值的差异来自计算方法，检测器和候选框相同。

在原 Archive 上，框 AP50 为 93.97%，AP75 为 73.30%，AP50–95 为 67.04%。固定置信度 0.20、IoU 0.50，22,857 个预测中有 20,829 个匹配 22,342 个标注框，精确率 91.13%，召回率 93.23%。更严格的定位仍有改进空间。框、物种、完整类别三个任务分别按类别汇总，不能相乘推算联合分数。

## 为什么主攻第二阶段的排序

在 v2 的逐类结果中，按类别等权，95.51% 的标注框至少被一个候选框覆盖，81.20% 同时有候选输出了正确完整标签，一对一匹配后还有 80.99%。这三项是覆盖率或召回率。AP50 还受排在正确答案前的误报影响。

按每类标注框数取同样多的最高分预测，先按原匹配器确认正确框，再对误报找重叠最大的标注作归因。IoU 不到 0.50 时归为定位问题。在亚成体和幼体类别中，分别有 53.12% 和 49.19% 的高分位置被物种、性别都对但年龄错的候选占用。该诊断使用标注解释误差，不参与推理。

A 覆盖了 770,764 个不同的训练框索引。对于训练时只能见到历史库的 95 个完整类别，A 的平均 AP50 下降 4.66 个百分点。只有 1–2 个归档训练拍摄组的 93 个类别下降 3.39 个百分点。有至少 3 个归档训练拍摄组的 207 类上升 0.52 个百分点。保留 v2 作为主干对照。两次历史训练的随机初始化不完全相同，不能把全部差距归于采样。

## 线上约束和候选范围

只接受每个检测框一次图像编码、由固定模型权重完成的独立预测。离线训练可以缓存训练特征，服务端不加载训练样本或特征库，也不做相似度检索、翻转或跨图片投票。历史检索回放记录保留在提交 `7ce0bdc`，最高 49.22% 的结果已排除，未上线。当前候选为 47.10%，距离 60% 还差 12.90 个百分点。

## 只在训练时对比同物种的不同完整标签

原训练框中有 122,738 个框可以找到同物种的其他完整标签。每轮随机抽一个不同的已标注类别，再从该类随机抽一个训练框。用正例和对照框在目标类别上的分数差计算排序损失，间隔取 1，权重取 0.5。只有一种标签的物种继续使用交叉熵。抽样只按训练标签进行。所有样本以原训练划分为准，保留显式的“无法区分”。模型大小、前向计算和打分规则均与小类降权版相同。

同一组 126,965 个训练裁剪还测试了 512 维隐藏层的多任务网络，加入年龄、性别辅助损失及同物种条件交叉熵。其物种分数沿用校准线性头，完整标签重排得到 46.8784%，与校准线性头基本持平。选择训练时加入排序损失的线性头。相对校准版，完整 mAP50 提升 0.22 个百分点，视频召回下降 0.17 个百分点，亚成体召回上升 0.78 个百分点。相对 v2 和校准版均通过回退检查。差距仍需换随机种子和独立点位复核。

导出的评分模块在原 42,116 个候选框上复算得到 0.4709767319。首选完整类别、最多 12 个候选类别的集合与离线打分全部相同，完整分数最大绝对差小于 0.000001。4 个真实裁剪组成一批时，主干前向一次，背景、人物概率保持不变。在 image1 上训练同时使用单线程 CPU，预热 20 次后对单框新增评分计时 150 次，中位 0.76 毫秒，95 分位 1.76 毫秒。耗时不含图像解码、检测、裁剪与主干编码。

复现排序损失时使用新输出目录。模型的线上导出与对照头共用下文的命令，只需相应更换输入和输出路径。

```bash
R=/mnt/data2/pbiomon-cascade-v2
F=/mnt/data2/pbiomon-training-v1/deterministic-v2-sp2000/frozen
P=/home/yuzhong/miniconda3/envs/torch2/bin/python
W=$R/runs/stage2_exact60_20270102
RUN=$(mktemp -d "$R/runs/linear-ranking-XXXXXX")
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
"$P" tools/pbiomon_stage2_probe.py --work "$RUN" --frozen "$F" fit \
  --features "$W/probe" --checkpoint "$R/runs/stage2_dinov2_433_v2/last_stage2.pt" \
  --task exact --epochs 20 --ranking-weight 0.5
"$P" tools/pbiomon_stage2_probe_eval.py --work "$RUN" --frozen "$F" \
  --reference "$W/v2" --archive-proposals "$R/proposals/archive_20245_s1v2_conf001.jsonl.gz" \
  --weights .25 --head-prior-power .5 --head-species-weight .2 --head-support 32
```

## 可以复跑的分类头

[特征分类程序](../tools/pbiomon_stage2_probe.py)检查原训练列表和清单，排除跨集合的拍摄组。每个完整类别最多抽 512 框，优先抽不同拍摄组，不重复抽框。只用有明确年龄和性别状态的动物框，保留显式无法区分，跳过 4 条属性空值。126,965 个训练框覆盖 1,282 类，提取时没有整张解码失败。日志有部分 JPEG 数据警告，不能确定每个像素都完好。

分类头训练 20 轮。完整类别头学习所有类别之间的差异。年龄对照使用同一份特征，物种内先去除特征均值，训练共享年龄权重和物种特有的修正项。推理保留原性别分数，只在同一物种内改变年龄相对分数。

完整类别头的训练同时用了每类上限和加权交叉熵。推理时用原训练框数和实际抽样量乘以训练损失权重的比值修正类别先验。修正系数为 0.5。物种证据用该物种所有合法类别的分数汇总，物种内再融合完整类别分数。样本稀少时，额外证据的权重乘以 $\sqrt{n/(n+32)}$。物种分支的 $n$ 取该物种全部抽样数，完整类别分支按各自类别的抽样数计算。所有频次只来自训练集。新头不需要第二次图像编码。

在 image1 运行以下命令可用同一套已保存的特征复评。提交 `7ed89b3`。先核对权重、候选框、训练列表和类别表摘要，再按原版重放，要求零权重时完整报告与参考结果一致。输出目录使用新目录。若从图片重新推理，[联合评测](../tools/pbiomon_cascade_v2_joint_eval.py)支持相同的三个修正参数，另传 `--exact-head` 和 `--head-weight 0.25`。

```bash
R=/mnt/data2/pbiomon-cascade-v2
T=/mnt/data2/pbiomon-training-v1
F=$T/deterministic-v2-sp2000/frozen
W=$R/runs/stage2_exact60_20270102
P=/home/yuzhong/miniconda3/envs/torch2/bin/python
cd "$R/pilot/calibrate60_20270102/source"
export PYTHONPATH=$PWD/tools:$T/runtime/pylibs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$(mktemp -d "$R/runs/replay-XXXXXX")
ln -s "$W/probe/head.pt" "$OUT/head.pt"
"$P" tools/pbiomon_stage2_probe_eval.py --frozen "$F" --work "$OUT" \
  --reference "$W/v2" --archive-proposals "$R/proposals/archive_20245_s1v2_conf001.jsonl.gz" \
  --weights .25 --head-prior-power .5 --head-species-weight .2 --head-support 32
```

当前结果保存在 image1 的 `/mnt/data2/pbiomon-cascade-v2/runs/stage2_calibrate60_20270102`。训练特征、权重以及 v2 与 A 复评保存在同级 `stage2_exact60_20270102`。串行训练的 `comparison.json` 只记录各轮同预算的结果和首次冻结特征实验。独立的校准实验以各自的 `assessment.json` 为准。更换主干权重后需重新提取训练特征并重新训练分类头。

## 两阶段部署

第一阶段保留检测器和原有的人物保护逻辑。第二阶段只加载一个文件，输入裁剪、五维元数据和每个框的检测置信度，一次调用返回物种、性别、年龄、背景、人物和完整类别分数。完整类别头复用同一次图像编码。服务端无需类别频次文件、训练数据、检索系统或另外的推理服务。类别表用于把结果编号转换成名称，必须核对其摘要及顺序。

下面在代码根目录导出一份第二阶段模型。示例使用原校准分类头，把 `--head` 换成候选训练目录的 `head.pt` 即可导出对应版本。脚本先核对分类头和第二阶段权重，再用不同批量大小对照原模型的所有输出。

```bash
R=/mnt/data2/pbiomon-cascade-v2
T=/mnt/data2/pbiomon-training-v1
export HF_HUB_OFFLINE=1
/home/yuzhong/miniconda3/envs/torch2/bin/python tools/pbiomon_stage2_online.py \
  --head "$R/runs/stage2_exact60_20270102/probe/head.pt" \
  --checkpoint "$R/runs/stage2_dinov2_433_v2/last_stage2.pt" \
  --frozen "$T/deterministic-v2-sp2000/frozen" --bundle-stage2 \
  --cache-dir "$T/cascade-v1/hf_cache" --out "$R/runs/stage2-v2-bundled.pt"
```

```python
import torch

stage2 = torch.jit.load(stage2_path, map_location=device).eval()
assert stage2.registry_sha256 == registry_sha256
with torch.inference_mode():
    output = stage2(crops, metadata, detection)
```

输入为非空批次，采用[与评测相同的裁剪和归一化](../tools/pbiomon_cascade_eval.py)。`crops` 的形状是 `[N, 3, 224, 224]`，`metadata` 为 `[N, 5]`，`detection` 为 `[N]`。导出的模型携带 `image_size`、`context_margin`、`stage2_sha256` 和 `registry_sha256`。筛查阈值继续使用原来的检测、背景和人物概率。不要再次乘入检测置信度。

### 单独核对评分层

[在线评分模块](../tools/pbiomon_stage2_online.py)将 25% 完整类别头、频次偏移、小类降权、20% 物种融合和合法标签映射打包。导出时读训练统计，导出后只需部署已有模型、类别表和评分文件。使用相同裁剪、元数据与原来的背景和人物路由。输出 `p_species` 已做物种先验修正，`exact_scores` 已包含检测置信度与属性指数 0.65，后面不要重复乘权。完整类别分数用于排序，不能当作校准概率。

在新版代码根目录导出。目标文件必须尚不存在。

```bash
R=/mnt/data2/pbiomon-cascade-v2
/home/yuzhong/miniconda3/envs/torch2/bin/python tools/pbiomon_stage2_online.py \
  --head "$R/runs/stage2_exact60_20270102/probe/head.pt" \
  --checkpoint "$R/runs/stage2_dinov2_433_v2/last_stage2.pt" \
  --frozen /mnt/data2/pbiomon-training-v1/deterministic-v2-sp2000/frozen \
  --out "$R/runs/stage2_exact60_20270102/probe/online-v2.pt"
```

服务初始化时传入当前主干权重和类别表实际摘要，校验通过后复用同一个评分模块。调用方需提供同设备的裁剪张量、五维元数据与每个框的检测分数。分类器构建逻辑见[模型定义](../tools/pbiomon_stage2_model.py)。

```python
from pbiomon_stage2_online import load_online_head, predict_online

head = load_online_head(head_path, checkpoint_sha256, registry_sha256, device)
model.eval()
output = predict_online(model, head, crops, metadata, detection)
```
