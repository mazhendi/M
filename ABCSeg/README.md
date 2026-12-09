> **当前默认：相邻尺度融合 A×3 / Mamba-B×3 / C×1。**
> 五路特征为 F1、A(F1F2)、A(F2F3)、A(F3F4)、F4；三组配对并行，随后逐级解码。
> ABC 内部机制不变；训练设置不变；需从 PVT 预训练重新训练。详见 [ADJACENT.md](ADJACENT.md)。
> 下面原架构说明对应 `topology=legacy`；旧配置/权重未写 topology 时继续使用旧结构。

> **最新 B 已更新为三路1×1/3×3/5×5局部交互＋官方 Mamba＋门控 FFN。**
> 默认配置现在为 `b_type=mamba`，需要本机 CUDA 扩展；先阅读 [MAMBA_B.md](MAMBA_B.md)。
> A、C保持原样，C没有新增频域。旧通道注意力版本保留在 `configs/channel_baseline.json`。
> 云端只完成CPU组件与旧版链路检查，官方Mamba CUDA前后向须运行 `python check_mamba_gpu.py`。

# ABCSeg：完整的纯图像息肉分割实验项目

本项目对应本次确定的 **PVTv2-B2 + A×3 + B×2 + C×1** 候选架构。
它不是已经删除的 Polyp-PVT 改版，也不导入 HSNet 目录中的 Python 文件。
完整主干与评测依赖已包含，数据与预训练权重需自行放入。
尚未完成真实数据训练，不能据此宣称优于基线或具有论文创新性。

## 1. 模型与监督

| 部分 | 位置和实现 |
| --- | --- |
| 主干 | 原始 PVTv2-B2 四阶段，全参数微调；严格加载原始 flat state_dict（或 state_dict 包装） |
| 通道投影 | F1/F2/F3/F4 各投影至64通道 |
| A×3 | F2/F3/F4：压缩至32通道，3/5/7深度卷积分支，逐位置三路 softmax 加权，投影＋残差 |
| B×2 | 默认：深浅对齐→拼接压缩→1/3/5三路局部交互→官方Mamba四向扫描→门控FFN；旧通道交叉注意力为可选基线 |
| C×1 | 区域特征上采样至1/4，与F1投影拼接；3×3/1×3/3×1/恒等BN分支相加后GELU |
| 输出 | C后主头（原生1/4），第二个B后辅助头（原生1/8）；均上采样至输入尺寸 |
| 损失 | 加权BCE＋加权IoU；总损失=主损失+0.4×辅助损失 |
| 推理 | 只用主头，不把两个头相加；仍执行轻量辅助头以维持统一forward接口 |
| 部署 | 仅将C的四个线性分支折叠为单3×3卷积；其他投影、激活、预测头保持原样 |

ABC 为实验组合，不是对新颖性或有效性的认证。各算子均有已有研究基础，来源见 NOTICE.md。

## 2. 环境与安装

建议在现有可用的 PyTorch/CUDA 环境中安装依赖，或创建独立环境：

```bash
cd ABCSeg
python -m venv .venv
source .venv/bin/activate
# 先根据本机 CUDA 环境安装匹配的 torch/torchvision，再安装其余依赖。
pip install -r requirements.txt
```

Python3.10及以上，PyTorch2.3及以上，timm1.0.22。CPU可做小尺寸检查，正式训练建议GPU。
依赖安装不会下载数据集或主干权重。原始PVTv2权重入口见
[官方 PVT 项目](https://github.com/whai362/PVT)；使用 pvt_v2_b2.pth，
不要将其他任务的完整分割checkpoint当作主干预训练文件。

## 3. 数据目录与处理

```text
dataset/
  TrainDataset/
    images/1.png
    masks/1.png
  TestDataset/
    CVC-300/images/...
    CVC-300/masks/...
    CVC-ClinicDB/images/...
    CVC-ClinicDB/masks/...
    Kvasir/images/...
    Kvasir/masks/...
    CVC-ColonDB/images/...
    CVC-ColonDB/masks/...
    ETIS-LaribPolypDB/images/...
    ETIS-LaribPolypDB/masks/...
pretrained_pth/pvt_v2_b2.pth
```

可通过参数指向现有目录，无需复制数据。图片和掩码按文件主干严格匹配，
支持jpg/png/tif等扩展名；缺失配对、同名多扩展、尺寸不符会报错。
掩码支持0/1或0/255，输入按单通道二值处理，图像按ImageNet均值方差归一化。
增强为成对水平/垂直翻转、0/90/180/270度旋转；同图同epoch增强可复现。
图像双线性缩放，掩码最近邻缩放。无随机裁剪，不会按目标大小丢弃图片。

**不划分验证集。训练脚本只读取完整训练集，不读取或评测测试集。**
预测脚本只读测试图像；真实mask仅在独立评测脚本中读取。
数据检查可显式运行，它只检查数据，不进行训练或选模：

```bash
python audit_data.py --train-root ./dataset/TrainDataset \
  --test-root ./dataset/TestDataset --output ./data_audit.json
```

报告数量、同一数据集内重复图像及训练/测试像素完全重复；不会移动、删除数据。
这是完全重复检查，不是近似重复、视频病例级独立性的证明。

## 4. 训练与完整续训

所有设置集中在 configs/default.json。默认：100个完整epoch，batch8，lr5e-5，
AdamW weight_decay1e-4，15/30轮开始时各减半，梯度范数裁剪0.5。
352输入，三尺度256/352/448，每个尺度各一次优化。辅助权重0.4，seed42。
增强开启，AMP默认关闭，workers4。与原作者实验设置不完全相同。

```bash
python train.py --config configs/default.json \
  --train-path ./dataset/TrainDataset \
  --pretrained ./pretrained_pth/pvt_v2_b2.pth \
  --output ./runs/abc_mamba_seed42
```

必须使用新的输出目录。train.py不接受test或val路径，不会保存best.pth。
每轮原子保存last.pth，默认每10轮另存epoch_010.pth等；第100轮保存final.pth。
同时保存run.json、history.jsonl、train_manifest.json。
final不是按测试分数挑出的“最好权重”，而是预先固定的最终轮。

```bash
# 从最近一个已完整结束的epoch继续；config保持一致。
python train.py --config configs/default.json \
  --resume ./runs/abc_mamba_seed42/last.pth
```

保存并恢复模型、优化器、AMP scaler、随机数和DataLoader生成器状态，
检查配置及训练数据指纹。支持epoch边界续训，不支持恢复到中断batch。
resume时如修改过路径覆盖参数，需要再次提供相同参数。
从早期epoch续跑时用新的output，避免和更晚的history混合。
CPU检查验证了续训与不中断训练的权重一致；CUDA核仍可能产生非确定性。
仅加载自己训练或可信来源的完整checkpoint，因为完整续训使用pickle RNG状态。

## 5. 训练结束后预测和六指标评测

```bash
python predict.py --checkpoint ./runs/abc_mamba_seed42/final.pth \
  --test-root ./dataset/TestDataset --output ./predictions/abc_seed42 \
  --batch-size 8 --workers 4

python evaluate.py --pred-root ./predictions/abc_seed42 \
  --test-root ./dataset/TestDataset --output ./results/abc_seed42 --workers 0
```

预测为原图尺寸的灰度uint8 PNG，默认逐图sigmoid后minmax，与历史流程接近；
--no-minmax可关闭该归一化，必须固定同一协议做比较。
输出文件夹需为空，避免旧预测混入。评测按文件主干严格核对，不会静默跳过图片。
评测生成 per_image.csv、summary.csv、protocol.json，报告五集、宏平均和按图片数加权平均。
CPU可用 --workers 4 并行评测；受限环境用0。

**指标定义固定为HSNet式六指标口径：**
- meanDic、meanIoU：对256个阈值[1,0]求均值，再对图片求均值；不是固定0.5阈值。
- wFm：原weighted F beta=1；Sm：原S-measure alpha=0.5。
- meanEm：256阈值均值，不是maxEm；MAE为概率图与二值GT的平均绝对误差。
- PNG按uint8/255读取，不再次minmax。GT阈值化为0/1。
- 空GT的wFm明确约定为0，避免原函数空均值产生NaN；标准五集通常无空GT。
- 阈值Dice/IoU/Em使用直方图加速，与原公式做数值对照，不宣称与MATLAB逐位一致。

## 6. C部署折叠及速度测试

```bash
python deploy.py --checkpoint ./runs/abc_mamba_seed42/final.pth \
  --output ./runs/abc_mamba_seed42/deploy.pth --device cuda
python predict.py --checkpoint ./runs/abc_mamba_seed42/deploy.pth \
  --test-root ./dataset/TestDataset --output ./predictions/abc_seed42_deploy
python benchmark.py --checkpoint ./runs/abc_mamba_seed42/deploy.pth \
  --device cuda --batch-size 1 --size 352 --output ./results/latency.json
```

只在eval固定BN统计量下折叠；部署权重与训练权重格式有明确deploy标记。
转换会验证主/辅logits的误差。部署权重不能用于续训。
benchmark预热并同步GPU，报告FP32模型耗时，不含读图、预处理、保存及六指标计算。
必须在相同硬件/尺寸/batch/精度下比较，不把指标计算时间算作模型推理时间。

## 7. 一条命令完整运行

```bash
bash run_pipeline.sh ./dataset/TrainDataset ./dataset/TestDataset \
  ./pretrained_pth/pvt_v2_b2.pth ./runs/abc_pipeline
```

顺序执行训练→折叠C→批量预测→六指标评测，训练期间无测试。
实际数据和主干权重未随代码发布，也没有附带虚构训练成绩。

## 8. 项目检查

```bash
python -m unittest discover -s tests -v
# CUDA Mamba专用检查：
python check_mamba_gpu.py
```

检查包括默认网络全参数梯度、352/448输出、C的非平凡BN折叠与边界像素、
256阈值原公式对照、0/1掩码、完整训练/断点续训/预测/评测/部署/benchmark链路。
端到端检查使用合成图片、小尺寸和随机主干checkpoint，只验证软件行为。
不等同真实数据训练效果或4090速度测试。仅在已检查后才将结果写入验证记录。

旧channel基线width64参数量：25,091,987（约25.09M）；新Mamba参数量由本机检查脚本报告。
