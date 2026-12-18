"""Extra T2F poses in the existing robot-relative 13-DOF coordinate system.

Each number is an offset at unit strength from neutral (0.5). No jaw motion,
cheek inflation or tongue channel is synthesized.
"""

# Each pair is (inner, outer), (upper, lower), or (mouth x, mouth y).
# A tuple of two pairs selects (robot left, robot right).
POSES = {
    'pout': dict(mouth=(-0.06, -0.21)),
    'angry_face': dict(brow=(-0.28, -0.07), lid=(-0.11, 0.12), mouth=(-0.04, -0.16)),
    'hurt_face': dict(brow=(0.23, -0.18), lid=(-0.09, 0.09), mouth=(-0.09, -0.22)),
    'sad_face': dict(brow=(0.19, -0.14), lid=(-0.14, 0.06), mouth=(0.01, -0.15)),
    'happy_face': dict(brow=(0.05, 0.11), lid=(-0.10, 0.16), mouth=(0.21, 0.27)),
    'surprised_face': dict(brow=(0.24, 0.32), lid=(0.34, -0.12), mouth=(-0.06, 0.01)),
    'delighted_face': dict(brow=(0.21, 0.27), lid=(0.23, -0.08), mouth=(0.18, 0.22)),
    'playful_face': dict(
        brow=((0.13, 0.26), (0.02, 0.05)),
        lid=((-0.04, 0.04), (-0.23, 0.23)),
        mouth=((0.18, 0.26), (0.09, 0.08)),
    ),
    'smug_face': dict(
        brow=((0.10, 0.19), (-0.04, -0.03)), lid=(-0.10, 0.09), mouth=((0.15, 0.22), (0.01, 0.01))
    ),
    'funny_face': dict(
        brow=((-0.16, -0.10), (0.26, 0.34)),
        lid=((-0.38, 0.36), (0.30, -0.10)),
        mouth=((0.21, 0.30), (-0.09, -0.16)),
    ),
}
WORDS = {
    '撇嘴': 'pout',
    '生气脸': 'angry_face',
    '委屈脸': 'hurt_face',
    '伤心脸': 'sad_face',
    '开心脸': 'happy_face',
    '惊讶脸': 'surprised_face',
    '惊喜脸': 'delighted_face',
    '调皮脸': 'playful_face',
    '得意脸': 'smug_face',
    '鬼脸': 'funny_face',
}
_CHANNELS = {
    'brow': ('inner_brow_y', 'outer_brow_y'),
    'lid': ('upper_lid_y', 'lower_lid_y'),
    'mouth': ('mouth_x', 'mouth_y'),
}


def pose_targets(action):
    targets = {}
    for index, side in enumerate(('left', 'right')):
        if action['side'] not in (side, 'both'):
            continue
        for group, pairs in POSES[action['action']].items():
            values = pairs[index] if isinstance(pairs[0], tuple) else pairs
            for key, delta in zip(_CHANNELS[group], values):
                targets[side + '_' + key] = 0.5 + delta * action['strength']
    return targets
