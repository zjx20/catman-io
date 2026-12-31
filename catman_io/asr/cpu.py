"""为语音推理选择线程数，同时考虑进程亲和性和容器 CPU 配额。"""

from __future__ import annotations

import os
from pathlib import Path


def _quota_cpus(root: Path, membership: Path) -> int | None:
    """兼容 cgroup v2 和 v1，检查当前组和可见父组，取最紧的配额。"""
    v1_mounts = (root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu")
    # Docker 常把当前组直接挂在控制器根目录。宿主机或共享命名空间还需检查子目录。
    v1, v2 = set(v1_mounts), {root}
    try:
        lines = membership.read_text(errors="surrogateescape").splitlines()
    except OSError:
        lines = []
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, group = fields
        if controllers and "cpu" not in controllers.split(","):
            continue
        relative = Path(group.lstrip("/"))
        if ".." in relative.parts:
            continue
        ancestors = (relative, *relative.parents)
        if controllers:
            v1.update(base / part for base in v1_mounts for part in ancestors)
        else:
            v2.update(root / part for part in ancestors)

    limits = []
    for folder in v1 | v2:
        try:
            if folder in v2:
                quota, period = map(int, (folder / "cpu.max").read_text().split())
            else:
                quota = int((folder / "cpu.cfs_quota_us").read_text())
                period = int((folder / "cpu.cfs_period_us").read_text())
        except (OSError, ValueError):
            continue  # 无配额（v2 的 max）、控制器不可见或格式无效
        if quota > 0 and period > 0:
            limits.append((quota + period - 1) // period)  # 1.5 个 CPU 需两个线程才能用足
    return min(limits, default=None)


def resolve_threads(value: str, *, env: str = "ASR_THREADS") -> int:
    """显式线程数原样保留。auto 在启动时按可用逻辑 CPU 数选择，至少一个。"""
    value = value.strip().lower()
    if value != "auto":
        threads = int(value) if value.isdecimal() else 0
        if threads < 1:
            raise ValueError(f"--threads / {env} must be 'auto' or a positive integer")
        return threads
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    quota = _quota_cpus(Path("/sys/fs/cgroup"), Path("/proc/self/cgroup"))
    return max(1, min(count, quota) if quota is not None else count)
