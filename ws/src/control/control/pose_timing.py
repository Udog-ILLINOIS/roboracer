"""Diagnostic: is the pose late when it arrives, or does it stop arriving?

Two ages are checked on each pose message (ROS time, seconds):
- arrival age: receive time minus the message's own stamp. Large means the pose was already
  old when it reached this node (the stall is upstream: localizer, tracker or relay).
- arrival gap: receive time minus the previous pose's receive time. Large means no pose came
  for that long (the stall is in transport or the node itself).

Diagnostic only: it logs, it never changes a command.
"""


def pose_timing_report(recv, stamp, last_recv, limit=0.2):
    """A one-line report if the pose is late on arrival or arrived after a gap, else None.

    recv, stamp, last_recv: seconds. last_recv None means no earlier pose (no gap to check).
    """
    arrival_age = recv - stamp if stamp > 0.0 else None
    gap = recv - last_recv if last_recv is not None else None
    late = arrival_age is not None and arrival_age > limit
    gapped = gap is not None and gap > limit
    if not (late or gapped):
        return None
    parts = []
    if arrival_age is not None:
        parts.append(f'arrival age {arrival_age:.3f} s (stamp {stamp:.3f})')
    else:
        parts.append('arrival age unknown (unstamped)')
    if gap is not None:
        parts.append(f'gap since last pose {gap:.3f} s')
    kind = 'late on arrival' if late and not gapped else 'arrived after a gap' if gapped and not late else 'late and after a gap'
    return f'pose timing: {kind}: ' + '; '.join(parts)
