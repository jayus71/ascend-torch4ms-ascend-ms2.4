"""双卡最小训练步测试：验证 mc10d 在并行训练中的核心行为。

运行前提（Ascend/HCCL）：
1. 使用 MindSpore 官方 `msrun` 动态组网启动（不依赖 rank table）。
2. 默认走设备 0/1；此机实测配置 `ASCEND_RT_VISIBLE_DEVICES=5,6` 会触发 rtGetDeviceCount 失败。
3. 本测试优先关注 `mc10d` 集合通信行为，不要求启动方式和 PyTorch 完全一致。
4. 当前版本未使用 `torchrun` 启动多卡训练，而是使用 `msrun`。
   - 这属于 torch4ms 当前阶段的已知特性，建议在正式发布文档中作为注意事项说明。
   - 后续版本计划评估/测试对 `torchrun` 启动路径的拦截适配，目标是尽可能无缝覆盖 PyTorch 风格训练脚本。

复现实验关键快照（2026-04-21）：
1. 环境状态：
   - MindSpore 2.7.x + CANN 8.1.RC 路线可完成 `msrun --worker_num=2` 双卡初始化。
   - 不依赖手写 rank table；使用 `msrun` 动态组网即可完成 `comm.init()` 与 `hccl_world_group` 建组。
   - `ASCEND_RT_VISIBLE_DEVICES` 需谨慎设置；本机将其设为 `5,6` 会导致设备探测失败。
2. mc10d 本次关键改动（用于对照排障）：
   - 集合通信从 `mindspore.communication.*` 顶层接口切换到
     `mindspore.communication.comm_func.*`（`broadcast/all_reduce/barrier`）。
   - 适配 `comm_func.all_reduce` 返回值 `(tensor, handle)`，在 mc10d 内部只取 tensor 参与后续计算。
3. 本测试最小训练步校验逻辑：
   - `broadcast` 统一参数初值；
   - `all_reduce(avg)` 同步梯度；
   - 更新后两卡参数一致且数值为 `0.85` 视为通过。
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MC10D_FILE = REPO_ROOT / "src" / "torch4ms" / "ops" / "mc10d.py"


WORKER = r"""
import importlib.util, os, sys, types
import numpy as np
import mindspore as ms
import mindspore.communication as comm

rank = int(os.environ.get("RANK_ID", os.environ.get("RANK", "0")))
world = int(os.environ.get("RANK_SIZE", os.environ.get("WORLD_SIZE", "1")))
device_id = int(os.environ.get("DEVICE_ID", "0"))
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=device_id)
comm.init()

fake_registry = types.SimpleNamespace(register_torch_dispatch_op=lambda *a, **k: None)
fake_ops = types.ModuleType("torch4ms.ops"); fake_ops.ops_registry = fake_registry
fake_pkg = types.ModuleType("torch4ms"); fake_pkg.ops = fake_ops
bak_pkg, bak_ops = sys.modules.get("torch4ms"), sys.modules.get("torch4ms.ops")
sys.modules["torch4ms"], sys.modules["torch4ms.ops"] = fake_pkg, fake_ops
try:
    spec = importlib.util.spec_from_file_location("mc10d_ut", os.environ["MC10D_FILE"])
    mc10d = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc10d)
finally:
    if bak_pkg is None: sys.modules.pop("torch4ms", None)
    else: sys.modules["torch4ms"] = bak_pkg
    if bak_ops is None: sys.modules.pop("torch4ms.ops", None)
    else: sys.modules["torch4ms.ops"] = bak_ops

# 模拟一个最小“训练步”：广播初值 -> all_reduce(avg) 同步梯度 -> 参数更新
w = ms.Tensor(np.array([1.0 if rank == 0 else -99.0], np.float32))
w = mc10d._c10d_broadcast(w, 0, "hccl_world_group")           # 两卡统一初值为 1.0
g_local = ms.Tensor(np.array([rank + 1.0], np.float32))       # rank0=1, rank1=2
g_sync = mc10d._c10d_all_reduce(g_local, "avg", "hccl_world_group")  # 期望 1.5
w_new = w - 0.1 * g_sync                                       # 两卡都应为 0.85

val = float(np.array(w_new.asnumpy()).reshape(-1)[0])
assert abs(val - 0.85) < 1e-4, f"rank={rank}, updated weight={val}, expected=0.85"
mc10d.barrier()
print(f"[rank {rank}] mc10d mini-train-step PASS")
"""


@pytest.mark.npu
@pytest.mark.multicard
def test_mc10d_hccl_minimal_train_step():
    if not MC10D_FILE.exists():
        pytest.fail(f"mc10d.py not found: {MC10D_FILE}")

    env = os.environ.copy()
    env["MC10D_FILE"] = str(MC10D_FILE)

    msrun_bin = Path(sys.executable).parent / "msrun"
    if not msrun_bin.exists():
        pytest.skip(f"未找到 msrun: {msrun_bin}")

    with tempfile.NamedTemporaryFile("w", suffix="_mc10d_worker.py", delete=False) as f:
        worker = f.name
        f.write(WORKER)

    try:
        cmd = [
            str(msrun_bin),
            "--worker_num=2",
            "--local_worker_num=2",
            "--master_addr=127.0.0.1",
            "--master_port=8141",
            "--join=True",
            "--cluster_time_out=180",
            worker,
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=420)
        merged = (p.stdout or "") + "\n" + (p.stderr or "")
        print(merged)

        if p.returncode == 0:
            return

        # Prefer surfacing worker-side Python errors instead of masking them as env skip.
        if "traceback" in merged.lower() and any(
            e in merged for e in ("AttributeError", "TypeError", "AssertionError", "ImportError", "ModuleNotFoundError")
        ):
            pytest.fail("worker 出现 Python 异常，请查看日志定位 mc10d 代码问题。")

        if any(
            k in merged.lower()
            for k in (
                "version does not match",
                "rtgetdevicecount",
                "rank_table_file",
                "ranktable",
                "hccl test fail",
                "acl init",
                "aicpu",
            )
        ):
            pytest.skip("HCCL/Ascend 运行时未就绪，先修复环境后重试。")
        pytest.fail("mc10d 双卡最小训练步失败，请查看 rank 日志。")
    finally:
        Path(worker).unlink(missing_ok=True)
