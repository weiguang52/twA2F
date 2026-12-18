# T2F 中文改写训练与验收

> 当前口语、复合姿态、回退接口与训练记录见 [T2F 真实对话](T2F_DIALOGUE.md)。本页保留早期版本说明。

2026-12-16 在 Linux、NVIDIA GeForce RTX 4090 上实测。使用方法见 [入口与中文语法](FAST_PROMPTS.md)。原始请求均从文字开始。

## 结论和计时口径

| 路径 | 三轮次数 | P50（ms） | P95（ms） | 最慢（ms） |
| --- | ---: | ---: | ---: | ---: |
| 常驻进程内，语法直达 | 420 | 1.11 | 1.68 | 2.57 |
| 常驻进程内，含口语改写 | 927 | 122.83 | 199.15 | 321.43 |
| 其中的多动作口语 | 231 | 152.55 | 228.55 | 292.07 |
| gRPC 回环，语法直达 | 420 | 4.99 | 8.87 | 22.50 |
| gRPC 回环，含口语改写 | 927 | 128.99 | 207.08 | 298.93 |
| 其中的多动作口语 | 231 | 157.59 | 232.29 | 298.93 |

单请求串行，使用已预热模型。机器同时有其他工作负载。进程内计时从原始文本到 13 DOF、90 Hz 轨迹及内存 NPY 字节，改写路径的规划阶段 P95 为 197.47 ms。gRPC 从客户端发起请求到收到结束标记，包含所有 640 ms 分段的传输。改写的首包 P95 为 205.74 ms。分位数各自计算。客户端校验、拼接和写盘在计时外。未计入 ASR、网络跨机传输、意图分流、排队、部署启动和实体播放。首次构造改写器约 9.31 秒，包含库导入、基座校验和 LoRA 合并，加载后首条约 246 ms。一次性 CLI 整体运行不适用上述常驻延迟指标。

正式目标是直达 P95 ≤ 30 ms、常驻改写再生成 P95 ≤ 1000 ms、标准语法合法率 ≥ 99%、完整动作语义 ≥ 95%、指定反例无误执行。两种在线测试均满足。低延迟依赖服务预热、短中文指令和适用的硬件，未验证跨机或并发服务等级。

## 哪些句子测过

六个 TSV 合计 597 个不同请求。每组第二列是独立写出的标准指令，减号代表应拒绝。训练时过滤训练短句和评测整句、切分后的单动作及模型实际输入之间的完全重复，评测脚本用训练集哈希再核验。近义表达和常用词可以重合。这些语料由本次任务编写或整理，未采集用户聊天记录，未进行真人盲评。

| 文件 | 正例 | 反例 | 用途 |
| --- | ---: | ---: | --- |
| development.tsv | 30 | 20 | 开发与模型轮次比较 |
| acceptance.tsv | 83 | 55 | 早期冻结指令，后续修正了张嘴笑误判 |
| challenge.tsv | 26 | 53 | 时长、动作关系、口语和无效参数 |
| extra_checks.tsv | 20 | 45 | 补查牙齿、脸颊等未支持部位 |
| holdout.tsv | 50 | 50 | 第三版训练后第一次追加评测 |
| transfer.tsv | 100 | 65 | 追加第二轮新措辞，含 30 条多动作 |

- 第一次追加评测有 43/50 条语义正确、5 条被拒绝、2 条强度错误，50 条反例全拒绝。补充称谓、程度词和复数表达处理。
- 第二次追加评测 99/100 正例合法且语义正确，多动作 30/30，65 条反例全部拒绝。唯一拒绝为“请你眨一下两只眼呗”。随后区分眼睛数量与动作次数，保留该句原始评测结果。
- 完成修正后六组都作为回归集。三轮每轮 309 条改写正例全部匹配、288 条反例零触发，另有 140 条去重后的标准指令全走直接语法。gRPC 三轮 2211 次均符合预期。开放语言的实际正确率仍需用业务样本验证。
- 合法率分母是全部正例，拒绝计失败。语义比较对预测和参考标准句使用同一解析器，逐项比对动作、侧别、语气、强度、起势、保持、释放和开始时刻。独立单元测试另核对具体毫秒值、方向、起落、原标量采样、重叠、边界和基线。反例通过条件为无动作输出。
- 通过客户端核对每一段来源、序号和完整轨迹，包括与单文件导出逐数组相等。命令行与服务均实测“先把双眼闭紧两秒，再微笑三秒钟”，549 帧，10 个分段，20 个数组相同。
- 桌面 1366×900、手机 390×844 两种 Chromium 视口通过 8 个示例及自定义指令、播放、逐帧、拒绝显示和 13 个通道的检查。软件预览无法替代机器人标定或人工自然度评审。
- 另用原有逐帧执行器做回放复核。309 份单文件与 449 份 gRPC 输出共 136372 帧，时间戳与由 90 Hz 计算的 float32 数组相等。以相同时间戳计算的 13 个通道全部逐值相等。

详见 [机器可读报告](../training/rewrite/metrics.json)。原始逐句记录、NPY 和训练文件在远端 `$HOME/data/a2f-textface-work/rewrite_132`。其中 `fresh3`、`transfer31` 保留两次首测，`accept_final`、`rpc_final` 保留三轮回归，`logs` 为训练与验证日志。权重在同一目录下的 `base` 和 `artifacts/v3/epoch-2`，未纳入 Git。

## 训练过程

1. 训练数据由明确规则、同义词、左右侧、礼貌语、强度、语气和非执行场景组合。可选的 `propose.py` 使用本地 Qwen3-14B 离线提出候选，经筛选、归一和补写后得到 153 条 `reviewed.tsv` 种子。复现时直接读取已提交种子，无需运行大模型。最终训练集 18000 条，其中 3208 条拒绝样本。
2. 每条只监督一个动作的标准短语或“拒绝”，包括结束符。仅对答案位置计算交叉熵。Qwen3-0.6B 采用 BF16 LoRA，秩 8、alpha 16，作用于注意力 q/k/v/o 以及前馈 gate/up/down，训练 5046272 个参数。AdamW，最大学习率 0.0002，20×2 有效批量 40，种子 132，两轮共 900 步，训练循环约 391 秒。采用第二轮适配器。
3. 推理先切分明确的顺序和并行关系，提取时长、速度和数值强度。仅将未命中的动作一起送入模型，贪心生成每条最多 16 个 token，要求有结束符。模型输出须是单条语法内动作，核对原文动作线索、左右侧和修饰词，组装后整句再解析。任一子句失败会中止整个请求。轨迹执行器沿用原有 A2F 13 DOF 约定。
4. 测试环境 Python 3.10.20、PyTorch 2.7.1+cu118、Transformers 4.57.1、PEFT 0.17.1、Accelerate 1.10.1、NumPy 2.2.6、grpcio 1.78.0、protobuf 6.33.6。在独立文本环境安装匹配 CUDA 的 PyTorch 和项目 `requirements-text-face.txt`，gRPC 侧需要项目 `requirements.txt` 的协议依赖。直接语法无需加载 PyTorch。

## 复现

从仓库根目录运行，先按 [服务说明](FAST_PROMPTS.md) 设置 `W`、`M`、`A`、`B`。下面使用新的工作目录，避免改动已交付模型和记录。

```bash
set -e
T=a2f_tts_motion_bridge.training.rewrite
TR=a2f_tts_motion_bridge/training/rewrite
D=$(mktemp -d "$W/verify_132.XXXXXXXX")
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$M" -m "$T".make_pairs --seed 132 --size 18000 --extra "$TR/reviewed.tsv" --output "$D/train.tsv"
sha256sum "$D/train.tsv" "$A/adapter_model.safetensors"

# 需要重训时执行。可直接用已交付的 A 跳过这一步。
"$M" -u -m "$T".train --base "$B" --data "$D/train.tsv" --output "$D/model" \
  --memory-fraction .18 --batch 20 --accumulate 2 --epochs 2 --seed 132 --device cuda:0
# 评估自己训练的模型时设置 A="$D/model/epoch-2" 且使用该 A 重启服务。
```

训练集 SHA256 为 `a1da0a13e1dac08a26fd4fdfcb7c087046d8db8e04326662dfc5b8ebcf36e67a`。训练集重建已做字节一致性验证。不同运行环境下不保证 GPU 重训权重逐字节一致。

```bash
awk 'FNR>0 && !/^#/ && NF' "$TR/"{development,acceptance,challenge,extra_checks,holdout,transfer}.tsv > "$D/all597.tsv"
"$M" -m "$T".evaluate --base "$B" --adapter "$A" --train "$D/train.tsv" \
  --cases "$D/all597.tsv" --device cuda:0 --repeats 3 --save --output "$D/in_process"

# 先按服务说明启动回环 gRPC
"$M" -m "$T".rpc_benchmark --address 127.0.0.1:50065 --cases "$D/all597.tsv" \
  --repeats 3 --save --output "$D/loopback"

# 使用已有的 --save 结果，逐文件、逐帧检查。仅处理自己生成的可信 NPY。
"$M" -m "$T".replay "$D/in_process"
"$M" -m "$T".replay "$D/loopback"

# 完整套件使用带 ONNX Runtime 的原 A2F 环境
A2F_TEST_MODEL="$HOME/data/a2f/audio2face-3d-model/network.onnx" \
  "$HOME/data/conda_envs/a2f_env/bin/python" -m unittest discover -s a2f_tts_motion_bridge/tests -v

# 已启动网页审阅服务，远端使用 Node.js 20、playwright-core 1.56.1 和对应 Chromium
NODE_PATH="$W/rewrite_132/ui/node_modules" PLAYWRIGHT_BROWSERS_PATH="$W/rewrite_132/ui/browsers" \
  node "$TR/review_smoke.cjs" http://127.0.0.1:18772/
```

`--save` 只保存第一轮成功结果。去掉它可减少存储占用。完整结果从输出目录的 `report.json` 和 `records.json` 读取。后续测试请指定新的输出目录。
