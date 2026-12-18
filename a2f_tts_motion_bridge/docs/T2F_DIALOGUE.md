# T2F 真实对话与指令分流

## 使用方法

上游提取明确的 `expression_request`。普通聊天直接交给 A2F，明确指令交给 T2F。T2F 从文本开始，不识别麦克风音频。按[启动步骤](FAST_PROMPTS.md)加载 Qwen3-0.6B 和配套 LoRA，或在 CPU 上用 `--fast-prompts` 启用两条直接解析路径。

1. `fast_grammar` 解析标准动作、强度、速度、保持时长和并行关系。
2. `zh_dialogue` 识别完整的口语动作，处理常见省略、单眼动作、表情词和有限的隐式衔接。
3. `zh_rewrite` 批量改写尚未解决的短句。校验输出动作、方向和原始修饰词，再用同一套语法生成计划。任一分句无效或通道冲突时，整句拒绝，不播放前半段。

左右按机器人自身定义。单眼眨眼默认强度 1。普通闭眼沿用 0.6，需要合紧时请说“闭紧”或“完全闭眼”。多个动作需要精确控制时建议显式使用“然后”和“同时”。没有明确侧别的单眼指令、聊天描述、否定、条件、引用、未支持的动作和冲突参数应当留给上游处理。规则和小模型都可能误判，需要保留上游意图判断。

## 九条反馈的 90 Hz 结果

| 反馈原句 | 执行结果 | 来源 | 帧数 |
| --- | --- | --- | ---: |
| 挤一下左眼 | 仅机器人左眼眨一下 | 口语直达 | 32 |
| 先把双眼闭紧两秒，再微笑三秒钟 | 最大闭眼保持 2 秒，释放后微笑保持 3 秒 | 改写 | 549 |
| 做个鬼脸 | 左眼收窄，右眼睁大，眉毛与嘴角不对称 | 口语直达 | 144 |
| 摆个生气的表情 | 内眉下压、眼睑收紧、嘴角下压 | 口语直达 | 146 |
| 把左眼闭上，右眼睁大，然后撇撇嘴 | 左右眼并行，释放后双侧撇嘴 | 口语直达 | 279 |
| 来个慢眨眼 | 缓慢眨眼 | 改写 | 70 |
| 眨眨眼笑一个 | 先眨眼再微笑 | 口语直达 | 167 |
| 把腮帮子鼓起来装作很委屈的样子 | 默认拒绝，显式许可后仅呈现明显委屈脸 | 有限近似 | 207 |
| 皱一下眉头 | 双侧皱眉 | 改写 | 144 |

第 8 条没有对应的独立鼓腮电机。仅在“鼓腮 + 明确委屈表情”这一受限组合中允许省略鼓腮。单独要求鼓腮、吐舌、转头等仍会拒绝。第 3 条鬼脸是现有自由度能表达的固定眉眼嘴角组合，未添加舌头动作。这里的精确指令按标准动作计划和轨迹判定，真人辨识效果需要另行盲评。

新增的姿态见 [expression_poses.py](../motion_core/expression_poses.py)。允许双侧或单侧撇嘴，整脸预设包括生气、委屈、伤心、开心、惊讶、惊喜、调皮、得意和鬼脸。它们使用现有 13 DOF，不改变电机顺序或下颌基线。`.npy` 沿用原项目字典格式，读取 `meta.motor_names` 和 `meta.export_fps`，历史字段名 `motor_values_30fps` 和 `frame_times_30fps` 在 90 Hz 时仍保留。只解码自己信任的服务输出。

## 接入与拒绝处理

发送单个无音频的 `AudioRequest`，设 `end_of_stream=true` 和字符串字段 `meta.prompt`、`meta.export_fps="90"`。`meta.allow_approximation` 只接受 `"true"` 或 `"false"`，默认关闭，不适用于结构化 `face_plan`。Python 的 `allow_approximation` 使用布尔值。开启时仍只允许上文列出的近似。

```bash
python -m a2f_tts_motion_bridge.entrypoints.prompt_region_client \
  --address 127.0.0.1:50068 --prompt '把腮帮子鼓起来装作很委屈的样子' \
  --allow-approximation --output-dir /tmp/face_approx
```

成功时读取 `meta.planner_source`、`meta.standard_prompt`、`meta.face_plan` 和 `meta.expression_match`。近似结果明确给出 `expression_match="approximate"`、`omitted_actions=["cheek_puff"]`，每段的 `action_description` 也会带上标记。默认拒绝返回 `pb.ERROR`，没有部分轨迹。

云端已有两个 `VoiceAgentStub` 时可使用 [stream_expression](../entrypoints/expression_router.py)。`tts_requests` 是机器人回复的 PCM16 请求流，最后一块带结束标记。传入可延迟迭代的音频源，避免无谓的 A2F 调用。不要把用户说指令时的音频送给嘴型服务。

```python
from a2f_tts_motion_bridge.entrypoints.expression_router import stream_expression
from a2f_tts_motion_bridge.protocol.voiceagent_generated import ActionImageMediaStream_pb2 as pb

for event in stream_expression(
    t2f, a2f, request_id="reply-1",
    expression_request=None if is_chat else (expression_request or ""),
    expression=reply_plan.expression,
    reply_audio=lambda: iter(tts_requests),
):
    response = event.response
    if event.reason == "t2f_rejected":
        break  # 指令未被接受，跳过此次动作
    if response.type == pb.ERROR:
        raise RuntimeError(response.error_msg)
    if response.type == pb.ACTION and response.action_npz:
        consume_motion(event.route, event.reason, response.action_npz)
```

- 上游负责区分聊天和表情指令。仅在确定是日常聊天时传 `expression_request=None`，此时直接使用 A2F 和回复计划的情绪，未知情绪按中性处理。
- 表情指令传入非空文本。若识别失败、文本缺失且不属于聊天，传空字符串或直接跳过本次调用。空白文本不会启动任何服务。
- 若 T2F 在首段前拒绝，客户端透传一次 `pb.ERROR`，`route="t2f"`、`reason="t2f_rejected"`，无动作数据。上游可记录原因并结束该次动作处理。直接使用 gRPC 的调用方收到拒绝时也应跳过动作。
- 指令路径不调用 A2F，也不读取 `reply_audio`。gRPC 超时、不可用、认证失败和取消由调用方处理，空流或中断的轨迹会报错。已有动作时不切换来源。默认 T2F 整次 RPC 期限 1 秒，可按链路调整 `t2f_timeout`。
- 这是供调用方接入的客户端函数。仅启动两个服务不会自动改动云端路由。审阅页只显示 T2F 结果，拒绝时清空轨迹，不驱动真机。

## 训练与复现

在仓库根目录运行。`W`、`B`、`M` 取值见 [部署示例](FAST_PROMPTS.md)。训练和输出目录都使用新路径。适配器、基础模型和生成的 NPY 存放在 Git 之外。现有远端适配器目录为 `$W/dialogue_138/model/epoch-2`。模型清单 `rewrite.json` 记录了基座指纹、训练数据摘要、设备和超参数。

```bash
C=a2f_tts_motion_bridge
T=$C.training.rewrite
U=$C.training.dialogue
P="$HOME/data/conda_envs/a2f_env/bin/python"
OUT=$(mktemp -d)
"$P" -m "$U".make_pairs --output "$OUT/train.tsv"
"$M" -m "$T".train --base "$B" --data "$OUT/train.tsv" --output "$OUT/model" \
  --epochs 2 --rank 8 --lr 0.0002 --seed 138 --device cuda:0 \
  --batch 24 --accumulate 2 --memory-fraction .24
```

新数据由旧版复习样本与新增的口语、表情词及拒绝样本组成。25,000 对中 4,781 对为拒绝。反馈句和第一组迁移集提前排除，其余组在训练后独立编写或合成。复合指令可能包含训练见过的短分句。相同输入可复现数据文件，训练权重可能受硬件和运行库影响。RTX 4090 上训练 1,042 步，用时约 475 秒，峰值显存 4,071 MiB。

按 [服务使用说明](FAST_PROMPTS.md) 启动新版 T2F，复现时将 `--rewrite-adapter` 指向新生成的 `$OUT/model/epoch-2`。检查实际服务端口，避免复用旧服务。以下测试要求可信的回环服务，默认端口 50068。要启用聊天和指令分流的真实 A2F 测试，需指定已有 ONNX 模型。

```bash
A2F_TEST_MODEL="$HOME/data/a2f/audio2face-3d-model/network.onnx" \
  "$P" -m unittest discover -s "$C/tests" -v
"$P" -m "$U".evaluate --output "$OUT/rpc" --save --repeats 3
"$P" -m "$T".replay "$OUT/rpc"
"$P" -m "$U".variation --train "$OUT/train.tsv" --seed 13892 \
  --count 100 --output "$OUT/variation"
"$M" -m "$U".compare --base "$B" --adapter "$OUT/model/epoch-2" \
  --train "$OUT/train.tsv" --output "$OUT/contrast.json"
```

`compare` 在同一份解析代码上逐次加载一种权重。旧版对照使用 `$W/rewrite_132/artifacts/v3/epoch-2` 和 `$W/rewrite_132/data/train3.tsv`。使用已配置 Playwright 的 Node 环境，可运行 `node a2f_tts_motion_bridge/training/rewrite/review_smoke.cjs http://127.0.0.1:18778/`。检查桌面和手机布局、播放、逐帧、错误清空和近似切换。

## 2026-12-18 验证结果（原始版本 `861ea81`）

共 214 项自动化测试通过，含独立 T2F 与实际 A2F ONNX 回环测试。旧版 `8084a5f` 在 9 句反馈上生成 3 条。本版默认生成 8 条，另 1 条需明示允许近似。语义对照的 41 条正例，旧权重通过 17 条，新权重通过 41 条，其中 14 条可直接解析。两者均正确拒绝 53 条反例。

固定回归每轮 2,462 次，包含不同模式、历史用例和标准指令。三次打乱顺序后共 7,386 次请求，覆盖拒绝和生成。第一轮保存 862 份 90 Hz NPY，150,582 帧的每个时间戳及 13 个通道均与标量执行器逐值一致。测试使用 RTX 4090、已预热服务和单客户端串行回环，测到最后一段接收完成。时延不含语音识别、网络跨机传输、回复 TTS 或实际播放。

| 路径 | 请求数 | P50 毫秒 | P95 毫秒 | P99 毫秒 | 最大毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast_grammar | 456 | 7.37 | 12.77 | 16.64 | 27.72 |
| zh_dialogue | 837 | 6.98 | 11.50 | 14.58 | 18.26 |
| zh_rewrite | 1293 | 151.26 | 230.75 | 291.35 | 393.87 |
| reject | 4800 | 2.24 | 70.86 | 116.92 | 270.45 |

固定回归是开发中反复使用过的用例。另拟四组口语在各自首次运行时合计正确 177/227，反例正确拒绝 200/200。这些首测用的是不同阶段的代码。追加上下文首测有 11/300 次误触发，修复后两种模式均为 0/300。另一个受控组合集剔除了与训练和固定集重复的整句，首次正例 592/600、反例 600/600。修复“……的样子好吗”被误拒后，同一批复测 正例和反例各 600/600。以上结果不能推断任意线上话术的总体准确率。分组计数、指纹与时延见 [metrics.json](../training/dialogue/metrics.json)。
