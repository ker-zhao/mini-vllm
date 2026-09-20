"""Scheduling policies for request ordering."""

from enum import StrEnum


class SchedulingPolicy(StrEnum):
    """调度策略枚举"""

    FCFS = "fcfs"  # First-Come-First-Served
    PRIORITY = "priority"  # Priority-based scheduling
