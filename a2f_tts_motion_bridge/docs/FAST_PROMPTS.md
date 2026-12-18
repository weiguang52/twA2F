# 中文提示词生成 90 Hz 表情

输入一条中文动作指令，输出与 A2F 电机顺序相同的 13 列浮点轨迹。左右均按机器人自身方向。此入口从文本开始，适合上游已经判定为动作指令的请求。音频识别、聊天意图分流和真机发送仍由上游负责，同一时刻只给执行器选择一个控制源。

## 快速试用

在仓库根目录运行。T2F 的进程和依赖与 A2F 音频服务分开。

```bash
# 标准指令可在现有 A2F Python 环境直接运行，无需 GPU 或权重
python -m a2f_tts_motion_bridge.entrypoints.generate_prompt_face \
  --prompt '先完全闭眼，保持两秒，然后微笑三秒' --output /tmp/face_direct.npy
```

标准语法命中时来源为 `fast_grammar`。口语直达为 `zh_dialogue`，需要小模型时为 `zh_rewrite`。下表口语列建议使用配套改写器。更多组合、近似开关和分流示例见 [真实对话与验收](T2F_DIALOGUE.md)。

| 标准指令 | 口语示例 | 结果 |
| --- | --- | --- |
| 完全闭眼保持两秒然后微笑三秒 | 先把双眼闭紧两秒，再微笑三秒钟 | 完全闭眼保持 2 秒，回到中性后开始微笑 |
| 抬左眉同时闭上右眼 | 把左眉挑起来同时把右眼闭上 | 不同通道同时起势 |
| 轻微睁大眼 | 麻烦你把眼睛睁得圆一点 | 双眼，强度 0.25 |
| 眨一下右眼 | 右眼先给我眨那么一下 | 机器人右侧单眼眨眼 |
| 缓慢眨眼 | 来个慢眨眼 | 起势 200 ms，保持 80 ms，释放 400 ms |
| 闭眼，强度0.7 | 帮我把眼睛闭上，强度为百分之七十 | 双眼，强度 0.7 |

## 常驻服务

本次在远端 Linux 测试使用的路径如下。迁移时将三个变量指向带 PyTorch 的 Python、本地 Qwen3-0.6B 和配套 LoRA。当前权重和训练步骤见 [对话版训练与验收](T2F_DIALOGUE.md)。服务加载时会检查模型、分词器、配置的 SHA256，并在内存合并 LoRA 和预热，原权重文件保持不变。

```bash
cd "$HOME/data/a2f-prompt-region-20261104"
W="$HOME/data/a2f-textface-work"
M="$W/venv/bin/python"
B="$W/rewrite_132/base"
A="$W/dialogue_138/model/epoch-2"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 已在运行时可直接用下一段的客户端，或在另一端口启动。
"$M" -m a2f_tts_motion_bridge.entrypoints.prompt_face_server \
  --base "$B" --rewrite-adapter "$A" --device cuda:0 --listen 127.0.0.1:50068
```

另开终端，从仓库根目录发送一条请求。客户端使用现有 A2F 环境即可。输出目录和单文件输出路径应当是新路径，以免覆盖已有结果。

```bash
python -m a2f_tts_motion_bridge.entrypoints.prompt_region_client \
  --address 127.0.0.1:50068 --prompt '先把双眼闭紧两秒，再微笑三秒钟' \
  --output-dir /tmp/face_example
```

生成 `motion_90hz.npy` 和 `report.json`。例如上面的 2 秒保持从 0.2 秒开始，2.2 秒结束，释放 0.3 秒后微笑从 2.5 秒开始。微笑占用 3.5 秒，结尾保留 0.1 秒中性姿态。整段 6.1 秒，549 帧，640 ms 分段时共 10 段。

直接用命令行改写或启动交互审阅页也可复用上述变量。审阅页可复用刚才的 gRPC 服务，监听回环地址，使用已有 A2F 可视化器解码实际 NPY。网页不会驱动机器人。

```bash
"$M" -m a2f_tts_motion_bridge.entrypoints.generate_prompt_face \
  --base "$B" --rewrite-adapter "$A" --device cuda:0 \
  --prompt '先把双眼闭紧两秒，再微笑三秒钟' --output /tmp/face_oral.npy
"$M" -m a2f_tts_motion_bridge.preview.rewrite_review \
  --rpc-port 50068 --port 18778
```

浏览器访问 `http://127.0.0.1:18778/`。远程访问可用 SSH 的 `-L 127.0.0.1:18778:127.0.0.1:18778` 转发。服务和审阅页均只应在可信环境使用，避免公开端口。只反序列化自己控制的服务输出。

## 动作、强度与时间

- 语法以整句为单位。双侧动作有微笑、皱眉、抬眉、悲伤眉、闭眼、睁大眼、眯眼和眨眼。单侧示例有左侧微笑、皱左眉、抬左眉、闭上左眼、睁大左眼、眯起左眼、眨一下左眼，右侧对应替换。眨单眼需要指定左右。
- 标准写法可在动作前加温柔、伤感、愤怒、调皮等语气，以及轻微、普通、明显、最大等程度。程度分别为 0.25、0.6、0.85、1.0。普通闭眼继承原项目 0.6 强度，想要眼睑完全合拢请用“完全闭眼”或“最大闭眼”。眨眼默认 1.0。速度与强度分开。
- 尾部可写“强度0.7”“强度70%”“强度为百分之七十”。同一动作只接受一个强度。以“保持”“持续”“维持”“停留”或紧跟动作的时间指定保持时长，例如“两秒”“一秒半”“半秒”“三点五秒”“750 毫秒”“2.5s”。范围 0 到 10000 毫秒，精确到整数毫秒。时间和强度只作用于所在子句。
- 大部分动作默认起势 200 ms、保持 1000 ms、释放 300 ms。眨眼默认 80/40/140 ms。温柔、伤感未指定速度时起落为 500/700 ms，愤怒为 120/400 ms。缓慢动作起落为 500/700 ms，快速为 120/200 ms。快速眨眼使用普通眨眼时间。明确的保持时间优先。
- “先…再…”“然后”“接着”“随后”让后一组等到前一组中最慢的动作释放结束。“同时”“并且”“一边…一边…”共用起始时间。并行时所占通道必须互不重叠，包括语气引入的通道。例如“闭眼同时温柔微笑”会因温柔微笑也控制眼睑而拒绝。单次最多 8 个动作，各动作开始时间不超过 60 秒。
- 断句不明、否定、条件、复述、缺少侧别、重复次数、越界参数、硬件不支持的动作均应拒绝。示例有“不要眨眼”“帮我翻译闭眼”“眨两次眼睛”“张大嘴巴笑”。规则和小模型只能覆盖有限表达，不能替代上游意图判定。部分完整谓语支持省略连接词。需要明确时序时推荐使用“然后”或“同时”。

## API 与兼容性

1. CLI 直接匹配时跳过模型加载。单进程 Python 可常驻一个 `FaceRewriter`，调用 `resolve_prompt(text, rewriter=model)`，然后用 `RegionFaceTrack(result.plan).export(90)`。来源和标准句为 `result.source`、`result.standard`。
2. gRPC 发送单条无音频的 `AudioRequest`，`end_of_stream=true`。在 `meta` 中只选 `prompt` 或 `face_plan`，中文文本可用 `allow_approximation="true"` 显式允许有限近似。其他可选项有 `region`、`baseline_dofs`、`speech_gate`、`cancel_at_s`、`segment_ms` 和 `export_fps`。启用改写器的文本请求默认 90 Hz，保留显式 30 Hz。旧的计划和单独的区域请求仍按原默认值，调用方可明确发送 `export_fps="90"`。
3. 返回 ACTION 的 `action_npz` 内仍为项目 NPY 字典，13 DOF 顺序由 `meta.motor_names` 指定。历史字段 `frame_times_30fps`、`motor_values_30fps` 的实际速率看 `meta.export_fps`。改写模式按全局时钟分段，附带 `meta.planner_source`、`meta.standard_prompt` 和 `meta.face_plan`。输入或改写失败时整句报错，无前半段执行。区域与基线合成见 [区域接口](PROMPT_REGION.md)。
4. 不给权重时，服务默认接收结构化计划，加 `--fast-prompts` 可用直接语法。只给 `--base` 保留原 Qwen 计划生成模式，可以叠加 `--fast-prompts`。同时给 `--base` 与 `--rewrite-adapter` 自动先走直接语法，未命中时仅尝试受约束的中文改写。改写失败不会再调用大模型。更完整的计划字段见 [独立提示词协议](STANDALONE_PROMPT_FACE.md)。
