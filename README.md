# NeuroSonic 独立 PyTorch 复现

依据 Gao 等人的 [NeuroSonic，arXiv:2606.24087v1](https://arxiv.org/pdf/2606.24087v1) 第 2、3 节和图 1 编写。没有查阅 NeuroSonic 官方代码、配置或权重。数据规格另核对了论文引用的 [CineBrain](https://arxiv.org/pdf/2503.06940) 与 [EAV](https://www.nature.com/articles/s41597-024-03838-4)。

已实现从配对数据到波形的训练、EMA 推理、跨受试者评估和表 3 的 x-loss 消融。完整架构用随机输入完成前向、反向检查，缩小配置用合成数据跑通训练和评测。没有在两个真实数据集上完成训练，仓库不含可用于语音重建的预训练权重。未复现 GAN、扩散、MeanFlow 对比方法。

## 从哪里开始读代码

1. **训练目标**　先看 [flow.py](neurosonic/flow.py) 的 `flow_loss`。它将干净波形 `x_clean` 和噪声 `epsilon` 混成 `z_t`，再用预测波形 `x_pred` 计算损失。表 3 的两种目标只在最后几行分开。
2. **网络结构**　从 [model.py](neurosonic/model.py) 的 `NeuroSonic.forward` 往下读。EEG 和音频分别分块，拼接后一起做注意力，最后只解码音频部分。想看时间如何影响注意力和 MLP，读 `Block.forward`。
3. **生成波形**　回到 [flow.py](neurosonic/flow.py)，按 `sample → heun_step → predict_velocity` 阅读。最后一步的特殊处理在 `heun_step` 中。
4. **运行实验**　[train.py](neurosonic/train.py) 的 `train_epoch` 负责梯度累积、参数更新和 EMA。[checkpoints.py](neurosonic/checkpoints.py) 负责恢复训练状态或单独读取 EMA 权重。

## 1. 本地运行

从项目根目录执行。基础环境只需要 Python、PyTorch、NumPy、SciPy、scikit-learn 和 pytest。建议 Python 3.11–3.13。GPU 应先装匹配驱动的 PyTorch。可选指标依赖单独安装。

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python validate_full.py --backward
python validate_condition.py
```

下面从空目录生成 3 个虚拟受试者的正弦波，训练 3 个 epoch，再对留出的 sim2 做 100 步采样。每个数据目录和训练目录只初始化一次，重复实验请使用新目录。已有本地测试保存在 data/smoke 和 runs/smoke。以下命令用 demo 避免覆盖。

```powershell
python -m neurosonic.prepare configs/smoke.json data/demo
python -m neurosonic.train configs/smoke.json data/demo runs/demo --micro-batch 2 --checkpoint-blocks --stop-after 1
python -m neurosonic.train configs/smoke.json data/demo runs/demo --micro-batch 2 --checkpoint-blocks --resume
python -m neurosonic.infer runs/demo/last.pt data/demo/000016.npz runs/demo/one.wav --seed 42
python -m neurosonic.evaluate runs/demo/last.pt data/demo runs/demo/eval --batch-size 4 --wavs
```

单窗推理读取形状为 [C,T] 的 .npy，或仅读取 .npz 中的 eeg 字段。输入须已对齐、清理并保持训练时的通道顺序和采样率。输出为未限幅的单声道 float32 WAV。随机初始化或未训练好的模型可能输出很大的峰值。合成数据生成的音频仅用于检查格式。

## 2. 原文与实现如何对应

| 依据 | 实现 | 需要区分的细节 |
|---|---|---|
| 式 (3)–(6)，图 1 | [model.py](neurosonic/model.py) 将 EEG 与受污染波形分成无重叠时间块，分别线性投影，加入模态与位置向量后按 EEG、音频顺序拼接 | 采用原始波形，两个模态共用按时间索引的位置表。20 ms 一个 patch 是实现选择 |
| 式 (7)–(10) | 16 个预归一化块，宽度 1024，16 头，Q/K 按每头 64 维做 RMSNorm，双向全局注意力，门控 4× MLP | 采用 SwiGLU、每块独立的时间调制、逐通道残差门控、正弦时间编码和线性音频解码头。第 5–12 层开启 0.1 dropout，其余层关闭 |
| 式 (11) | [flow.py](neurosonic/flow.py) 由网络预测干净波形，再计算速度残差 L1 | 时间均匀采样于 [0, 0.999)，避免接近终点时无限放大残差。时间分布与截断值未披露 |
| §3.2 | [train.py](neurosonic/train.py) 用 AdamW、余弦学习率、EMA、400 epochs、batch 32 | 初始学习率 1e-4、权重衰减 0.01、EMA 0.9999、梯度裁剪 1、种子 42、无 warmup 均为复现设定 |
| §2.2、§3.2 | 固定网格 Heun，默认 100 步，每步两次网络求值 | 终点速度采用下述割线近似。只有初始噪声随机，给定相同权重、输入、噪声和执行环境后不重复注入噪声 |
| 表 3 | 训练加 `--objective x`，仅改成干净波形的无权重 L1 | 论文未明确 x-loss 的范数，默认 L1 以控制变量 |

**速度损失。** 对 x、噪声 ε、时间 t，构造 z = t x + (1−t) ε。令预测为 x̂，则目标速度为 (x−z)/(1−t) = x−ε，预测速度为 (x̂−z)/(1−t)。相减后式 (11) 等价于 mean(|x̂−x|/(1−t))。代码先消去 z，保留时间权重并用 float32 计算。测试逐项比较原式和梯度。

**终点。** 步长 h=1/N，前 N−1 步采用标准 Heun。最后一步在 t=1−h 算 k1，得到预测状态 z*=z+h·k1。由于原式在 t=1 无定义，以 k2=(net(z*,1,E)−z)/h 估算最后一区间的速度，再用 z+h·(k1+k2)/2 更新。这个延拓在干净目标恒定的测试中可以精确到达目标。可用 `--endpoint euler` 改成最后一步直接返回 z*，共 199 次求值。两种端点约定均未在原文指定。

## 3. 数据与拆分

| 数据集 | 窗口依据 | EEG 输入 | 16 kHz 单声道波形 | 联合 token 数 |
|---|---|---:|---:|---:|
| [CineBrain 配置](configs/cinebrain.json) | 原数据论文 §3.2、§5，每窗 4 秒 | 64 × 4,000 | 64,000 | 200 + 200 |
| [EAV 配置](configs/eav.json) | 原数据论文 Data Records、Technical Validation，20 秒 Speaking 试次切 4 窗 | 30 × 2,500 | 80,000 | 250 + 250 |

据两篇数据论文推算，6 × 5,400 + 42 × 400 = 49,200 对，共 59 小时 20 分钟，吻合 NeuroSonic §3.1 的汇总。这个数量不能唯一确定作者筛选、重采样、训练/测试名单或对齐偏移。本实现按数据集分别训练，音频重采样到 16 kHz，EEG 在每个窗口内按通道标准化。下方留出 ID 是示例。请在训练前固定真实受试者名单，禁止按片段随机拆分。同一刺激可在不同受试者中出现，跨受试者测试无法证明对新刺激的泛化。

### EAV

数据采用原论文图 6 的目录。读取 subjectN/EEG/subjectN_eeg.mat 中含 10000 与 30 两个维度的试次数组，支持 MATLAB v7.3（需 h5py）。变量名冲突可用 `--mat-key`。匹配 subjectN/Audio/002_Trial_02_Speaking_Neutral_Aud.wav 等文件，使用文件名首段的 1 基交互序号索引 EEG，忽略 Listening。每个试次必须足够切出四个完整 5 秒窗口。若发布版文件名、时长或编号与论文目录不同，先复核对应关系。

```powershell
python -m neurosonic.prepare configs/eav.json data/eav --source D:/datasets/EAV --test subject39 subject40 subject41 subject42
```

### CineBrain

使用每条连续记录的 64 通道 EEG .npy（[64,T]，1000 Hz，排除 ECG）和刺激 WAV。文件路径相对于清单 runs.csv。根据同步标记填写 eeg_start、audio_start，单位为秒。windows 表示要保留的完整 4 秒窗数，留空时要求两端剩余时长一致，丢弃不完整尾窗。清单可按每人每集一行组织。不要把 fMRI 的 BOLD 延迟直接用于 EEG。

```csv
subject,eeg,audio,eeg_start,audio_start,windows
s01,s01/run01.npy,audio/run01.wav,0,0,270
s06,s06/run01.npy,audio/run01.wav,0,0,270
```

```powershell
python -m neurosonic.prepare configs/cinebrain.json data/cine --source D:/datasets/CineBrain/runs.csv --test s06
```

### 信号清理与数据检查

默认输入已按数据协议清理。仅缺滤波时，在 prepare 命令附加 `--filter`，先做 50 Hz 陷波，再做 0.1–30 Hz 四阶 Butterworth 双向带通，之后切窗。不要对已清理的数据重复滤波。

[clean.py](neurosonic/clean.py) 提供可选的事件模板扣除和 ICA，供有事件标记、需要自行预处理的记录使用。以下例子展示接口，事件长度和成分序号必须由该记录的同步信息与成分检查确定。

```powershell
python -m neurosonic.clean fit run01.npy components.npz --rate 1000
python -m neurosonic.clean apply components.npz run01_clean.npy --exclude 2 7
```

- fit 可重复追加 `--events starts.npy LENGTH`，用已对齐且互不重叠的零基起始采样点数组和以采样点计的长度，依序扣除扫描或心搏模板。该通用算法不检测 MRI 触发器或 QRS，也未验证与数据集的专用校正等价。
- fit 在单个记录或受试者内滤波并拟合 FastICA。检查输出的 sources、mixing 及 EOG/ECG 等参考信号，确认眼动、肌电、心搏成分后再指定零基索引。不要跨记录复用示例索引。apply 仅减去选中的成分。
- EAV 可将 fit 的输入替换为原 MAT、采样率设为 500，将清理后的每人文件存为同一目录的 subjectN.npy，再给 prepare 传 `--cleaned 该目录`。
- 输出 pairs.csv 记录源片段、受试者、拆分和文件名。geometry.json 保存窗口规格。每个 .npz 包含 eeg 和 audio。加载时检查拆分冲突、重复路径、形状和非有限值。评估还会核对检查点内的训练受试者。真实传感器顺序、同步正确性和受试者别名仍需根据原始元数据核验。

## 4. 训练、消融和评估

```powershell
python -m neurosonic.train configs/eav.json data/eav runs/eav --device cuda --bf16 --micro-batch 2 --checkpoint-blocks
python -m neurosonic.train configs/eav.json data/eav runs/eav_x --device cuda --bf16 --micro-batch 2 --checkpoint-blocks --objective x
python -m neurosonic.train configs/cinebrain.json data/cine runs/cine --device cuda --bf16 --micro-batch 2 --checkpoint-blocks
python -m neurosonic.evaluate runs/eav/last.pt data/eav runs/eav/eval --device cuda --batch-size 1 --seed 42
```

micro-batch 控制显存，每 32 个样本累计一次更新，保留最后一个不足 32 的 batch。BF16 为可选项，依赖支持它的 CUDA 设备。本机仅验证了 CPU。每轮更新 last.pt，含模型、EMA、优化器、调度器和随机状态。断点恢复时复用训练命令并附加 `--resume`，保持数据清单、配置及微批次设置一致。训练阶段不读取测试音频。每个全尺寸检查点约 6 GB，原子替换时需为临时文件额外留出空间。

评估默认计算逐窗 LSD、SC 和平均每段推理耗时，输出 clips.csv 与 summary.json。LSD 采用 Hann 窗、FFT 1024、hop 256、幅度下限 1e-7，按频率计算 dB 差的均方根后对帧平均。SC 为幅度谱差的 Frobenius 范数除以参考谱范数。计时包含 ODE 和终点检查，排除文件加载、指标和写盘，含第一次推理。批量计时除以批大小。分数按片段平均，FAD 基于整个测试集的嵌入分布。

**可选 FAD 与 DNSMOS。** 下方安装组合锁定到 torchaudio 2.8 的 VGGish 接口。使用独立环境以免改变已有 CUDA 版本。VGGish 权重来自 PyTorch，DNSMOS 首次评估通过 TorchMetrics 下载 Microsoft ONNX 权重。

```powershell
python -m pip install -r requirements.txt -r requirements-metrics.txt
curl.exe -fL https://download.pytorch.org/torchaudio/models/vggish.pt -o vggish.pt
python -m neurosonic.evaluate runs/eav/last.pt data/eav runs/eav/all_metrics --vggish vggish.pt --dns --batch-size 1
```

使用 torchaudio 的 128 维 VGGish 输出、无额外 PCA，以及非个性化 P.835 DNSMOS 的 SIG、BAK、OVRL，另输出参考音频 DNSMOS。论文未披露这些后端、STFT 参数、计时条件或标准差的重复单位。单次运行不生成跨重复实验的标准差。

## 5. 已执行的验证

详见 [validation](validation/)。仅检验软件行为，不用于比较论文表格。

- [full.jsonl](validation/full.jsonl) 记录两套完整模型的批量 1 前向与反向。所有参数梯度均有限，EEG 投影梯度非零。参数量随本实现的门控、投影等选择变化。
- [condition.json](validation/condition.json) 固定 t=0 和相同的初始噪声，用两组相反的合成信号检查模型能否利用 EEG。该诊断刻意在训练样本上测量。
- [tests.txt](validation/tests.txt) 涵盖式 (11) 的数值与梯度、端点、Heun 更新、条件梯度、受试者泄漏、合成 MAT/WAV 配对、滤波和 ICA、指标、断点恢复及导出。
- [velocity](validation/synthetic_velocity.jsonl) 和 [x-loss](validation/synthetic_x.jsonl) 为独立执行的缩小配置训练日志。前者用微批 2、激活检查点及断点恢复，后者用默认微批。两者只证明入口可运行。
- [synthetic_eval.json](validation/synthetic_eval.json) 来自 8 个留出合成片段，batch 4，CPU，100 步 Heun。合成输入是正弦波，指标数值没有真实语音质量含义。

实验环境为 Windows、Python 3.13.5、torch 2.8.0+cpu、NumPy 2.3.3、SciPy 1.17.1。论文 PDF 的 SHA-256 为 `771cab77997a73389fae21b12bcb55419e3c6412a4896b8edd03f8203755258e`。真实数据接入、GPU 吞吐与完整训练指标尚未验证。
