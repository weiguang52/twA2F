# Prompt to region-scoped facial motion

Run from the project root (Python module invocation):

```bash
python -m a2f_tts_motion_bridge.entrypoints.generate_prompt_face \
  --prompt '请轻轻闭上左眼，保持2秒。' --output /path/new_left_eye.npy
```

Default export is 90Hz. The file is the project's NPY dictionary, including
`meta.export_fps=90` and `frame_times_30fps`; historical `*_30fps` keys contain
the requested export clock, not necessarily 30Hz. There is one complete file,
not independently rounded streaming segments. The default duration includes
attack, hold, release and a 100ms neutral tail.

Use `--region left_eyes`, `right_brows`, `both_mouth`, `upper_face`, etc. to
restrict channel ownership further. An action with no overlap is rejected.
Sides always mean robot left/right, not viewer left/right.

Exact commands use the existing grammar documented in FAST_PROMPTS.md.
For unmatched descriptions, configure `--base /operator/local/qwen3 --device
cuda:1`; the model environment needs the existing text-face dependencies.
The model's structured plan is validated with the same schema as the grammar.
Output metadata records the planner route; it does not prove semantic accuracy.
Without a configured model, unsupported grammar raises an error rather than
guessing a motion. A validated plan JSON is also accepted with `--plan`.

## Composition with a moving face

`--baseline` accepts a numeric Nx13 NPY (not an object dictionary), with channel
order from `motion_core.settings.MOTOR_CFG`. It must already be sampled on the
requested output clock. `--speech-gate` accepts an aligned numeric N-vector in
[0,1]. `--duration` chooses the full output duration; otherwise plan duration is
used. The full output must include action release and a 100ms neutral tail;
shorter durations are rejected. With `--cancel-at`, a shorter output may include
the cancellation release and that tail. Baseline/gate must have exactly the resulting frame count.

Only channels owned by the action and allowed by the selected region change.
The expression's displacement from neutral is added to the moving baseline;
this is a residual expression, not an absolute hardware pose. Values clip to
[0,1]. Unowned channels retain the input baseline. Mouth residuals scale by
`1-speech_gate`; at gate 1 mouth/jaw are preserved, at gate 0 expression mouth
motion is allowed. The caller supplies or computes the gate; this CLI does not
infer speech or reinterpret a gate from sound.

```python
from a2f_tts_motion_bridge.motion_core.prompt_region import plan_prompt
track, route = plan_prompt('请轻轻闭上左眼，保持2秒。')
result = track.apply(absolute_times_s, baseline_n_by_13, speech_gate_n)
```

Absolute-time sampling is independent of chunk partitioning. Out-of-action
samples preserve baseline, and attack/release are smooth. `--cancel-at 1.0`
begins a 200ms return of the expression residual to baseline. Cancellation is
per generated track; it does not cancel separate tracks or a running service.

These are software-normalized trajectories with synthetic auxiliary channels.
The new module does not automatically replace the current gRPC service or add
an online action-source arbiter. Model semantic quality, visual naturalness,
calibration and physical motion limits remain separate acceptance work.

## Opt-in gRPC regional mode

The existing `prompt_face_server --fast-prompts` accepts additional meta keys:
`region`, `baseline_dofs`, `speech_gate`, `cancel_at_s`. Supplying any one
selects regional mode. `baseline_dofs` is JSON containing all 13 named numeric
DOFs, a fixed pose for this request. `speech_gate` is a scalar in [0,1].
Dynamic streaming baselines use the Python `apply()` interface above; the RPC
does not pretend a fixed pose is a stream of live mouth animation.

```python
request = pb.AudioRequest(request_id='left-eye', end_of_stream=True, meta={
    'prompt': '请轻轻闭上左眼，保持2秒。',
    'region': 'left_eyes', 'export_fps': '90', 'segment_ms': '640',
    'speech_gate': '1',
})
```

Regional segments partition one absolute fixed-rate timeline. Their timestamps
concatenate to the same complete clip regardless of segment size. Segment
frame counts can differ by one from independently rounded legacy segments;
the payload time arrays and `segmentation_clock=global_fixed_rate` are
authoritative. The pre-existing request path is unchanged when none of the
new keys is provided. No server is automatically started or replaced.

The regional/CLI paths reject known negation, conditional and quotation
contexts before invoking the planner. This conservative check is not complete
natural-language understanding: unsupported descriptions may still require a
validated plan or further semantic evaluation. It does not apply to the legacy
RPC path, whose existing behavior remains documented separately.
