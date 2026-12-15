import os
import time

import numpy as np

IK_FILTER = os.environ.get("IK_FILTER", "0") == "1"
IK_GROUP = "camera_manipulator"
IK_LINK = "camera_color_frame"
IK_FRAME = "world"
IK_TIMEOUT = float(os.environ.get("IK_TIMEOUT", 1.0))  # s (0.2 s rejected reachable poses)
IK_PENALTY = 1e3  # loss assigned to unreachable candidates (losses are ~4)
MAX_DRAWS = int(os.environ.get("IK_MAX_DRAWS", 20))  # random planner: redraws before giving up
IK_BACKTRACK = int(os.environ.get("IK_BACKTRACK", 4))  # gradient planner: step halvings

_client = None
stats = {"calls": 0, "rejected": 0}


def init(node):
    """Create the /compute_ik client. No-op unless IK_FILTER=1."""
    global _client
    if not IK_FILTER:
        return False
    from moveit_msgs.srv import GetPositionIK
    _client = node.create_client(GetPositionIK, "/compute_ik")
    if not _client.wait_for_service(timeout_sec=30.0):
        raise RuntimeError("[IK] /compute_ik not available (is move_group running?)")
    print(f"[IK] feasibility filter ON (group={IK_GROUP}, link={IK_LINK}, timeout={IK_TIMEOUT}s)")
    return True


def is_reachable(viewpoint) -> bool:
    """viewpoint = [x, y, z, qw, qx, qy, qz] (planner convention, as numpy_to_pose)."""
    if _client is None:
        return True
    from builtin_interfaces.msg import Duration
    from moveit_msgs.msg import MoveItErrorCodes
    from moveit_msgs.srv import GetPositionIK
    from utils.py_utils import numpy_to_pose

    req = GetPositionIK.Request()
    r = req.ik_request
    r.group_name = IK_GROUP
    r.ik_link_name = IK_LINK
    r.avoid_collisions = True
    r.pose_stamped.header.frame_id = IK_FRAME
    r.pose_stamped.pose = numpy_to_pose(np.asarray(viewpoint, dtype=float))
    r.timeout = Duration(sec=int(IK_TIMEOUT), nanosec=int((IK_TIMEOUT % 1) * 1e9))

    future = _client.call_async(req)  # answered by ros2_node's spin thread
    deadline = time.monotonic() + IK_TIMEOUT + 5.0
    while not future.done():
        if time.monotonic() > deadline:
            print("[IK] /compute_ik call timed out; treating pose as unreachable")
            ok = False
            break
        time.sleep(0.002)
    else:
        res = future.result()
        ok = res is not None and res.error_code.val == MoveItErrorCodes.SUCCESS
    stats["calls"] += 1
    stats["rejected"] += 0 if ok else 1
    return ok
