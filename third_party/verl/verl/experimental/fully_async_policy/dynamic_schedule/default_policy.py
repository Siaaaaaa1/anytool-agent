# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ray

from .base import DynamicScheduleContext, DynamicSchedulePolicyBase, register_policy

DEFAULT_SWITCH_THRESHOLD_S = 10.0
SWITCH_OVERHEAD_WINDOW_SIZE = 3

DEACTIVATE_RATIO_INCREASE_MIN = 0.02
DEACTIVATE_RATIO_INCREASE_MAX = 0.1
DEACTIVATE_RATIO_DECREASE_STEP = 0.02

INITIAL_PER_SAMPLE_TIME_S = 1000.0

@register_policy("default")
class DefaultDynamicSchedulePolicy(DynamicSchedulePolicyBase):

    def __init__(self, deactivate_ratio: float = 0.3, only_hybrid: bool = False):
        self.deactivate_ratio = deactivate_ratio
        self.only_hybrid = only_hybrid
        self._recent_switch_overheads: list[float] = []

        self._last_per_sample_time: float = INITIAL_PER_SAMPLE_TIME_S
        if only_hybrid:
            print("[DefaultDynamicSchedulePolicy] only_hybrid=True: forcing deactivate_ratio=1.0")
            self.deactivate_ratio = 1.0

    def should_deactivate(self, global_steps: int, is_hybrid_active: bool, ctx: DynamicScheduleContext) -> bool:
        return is_hybrid_active

    def deactivate_wait_samples(self, ctx: DynamicScheduleContext) -> int:
        return int(ctx.step_required_samples * self.deactivate_ratio)

    def _switch_cost(self) -> float:
        if self._recent_switch_overheads:
            recent = self._recent_switch_overheads[-SWITCH_OVERHEAD_WINDOW_SIZE:]
            return sum(recent) / len(recent)
        return DEFAULT_SWITCH_THRESHOLD_S

    def update_after_step(self, global_steps: int, ctx: DynamicScheduleContext) -> None:
        if global_steps <= 0 or self.only_hybrid:
            return

        switch_overhead = ctx.last_activate_duration_s + ctx.last_deactivate_duration_s
        if switch_overhead > 0:
            self._recent_switch_overheads.append(switch_overhead)

        total_wait = sum(ctx.step_wait_times)
        total_wait_samples = sum(ctx.step_wait_samples)

        if total_wait_samples > 0:

            cycle_samples = ctx.step_required_samples
            raw_increase = total_wait_samples / cycle_samples if cycle_samples > 0 else DEACTIVATE_RATIO_INCREASE_MAX
            ratio_delta = min(DEACTIVATE_RATIO_INCREASE_MAX, max(DEACTIVATE_RATIO_INCREASE_MIN, raw_increase))
            self.deactivate_ratio = min(1.0, self.deactivate_ratio + ratio_delta)
        else:
            ratio_delta = -DEACTIVATE_RATIO_DECREASE_STEP
            self.deactivate_ratio += ratio_delta

        print(
            f"[DefaultDynamicSchedulePolicy] step={global_steps} "
            f"deactivate_ratio={self.deactivate_ratio:.3f} (delta={ratio_delta:+.3f}) "
            f"(wait={total_wait:.1f}s, wait_samples={total_wait_samples}, "
            f"switch_samples={len(self._recent_switch_overheads)}/{SWITCH_OVERHEAD_WINDOW_SIZE}, "
            f"generated={ctx.total_generated_samples}, expected={ctx.expected_samples}, "
            f"activate_dur={ctx.last_activate_duration_s:.2f}s, deactivate_dur={ctx.last_deactivate_duration_s:.2f}s)"
        )
        print(
            f"[DefaultDynamicSchedulePolicy] step={global_steps} "
            f"switch_overheads_history(tail10)={self._recent_switch_overheads[-10:]}"
        )

    def _deactivate_gap(self, ctx: DynamicScheduleContext) -> float:

        deactivate_threshold = self.deactivate_ratio * ctx.step_required_samples
        surplus = ctx.total_generated_samples - ctx.expected_samples
        return deactivate_threshold - surplus

    def _estimate_per_sample_time(self, ctx: DynamicScheduleContext) -> float:

        total_wait = sum(ctx.step_wait_times)
        total_wait_samples = sum(ctx.step_wait_samples)
        if total_wait > 0 and total_wait_samples > 0:
            self._last_per_sample_time = total_wait / total_wait_samples
        return self._last_per_sample_time

    def _has_positive_net_benefit(self, global_steps: int, ctx: DynamicScheduleContext) -> bool:

        switch_cost = self._switch_cost()
        per_sample_time = self._estimate_per_sample_time(ctx)

        gap = max(0.0, self._deactivate_gap(ctx))
        expected_benefit_s = gap * per_sample_time
        net_benefit = expected_benefit_s - switch_cost

        print(
            f"[DefaultDynamicSchedulePolicy] step={global_steps} cost/benefit check: "
            f"gap={gap}, per_sample_time={per_sample_time:.2f}s, "
            f"expected_benefit={expected_benefit_s:.2f}s, switch_cost={switch_cost:.2f}s, "
            f"net_benefit={net_benefit:.2f}s -> {'activate' if net_benefit > 0 else 'skip'}"
        )
        return net_benefit > 0

    def should_activate_after_step(
        self, global_steps: int, is_hybrid_active: bool, ctx: DynamicScheduleContext
    ) -> bool:
        if self.only_hybrid:
            return True

        print(
            f"[should_activate_after_step] ctx.total_generated_samples:{ctx.total_generated_samples},"
            f" ctx.expected_samples:{ctx.expected_samples},"
            f" self.deactivate_ratio:{self.deactivate_ratio},"
            f" ctx.buffer_samples:{ctx.buffer_samples}"
        )
        print(f"DynamicScheduleContext:{ctx}")

        has_gap = self._deactivate_gap(ctx) > 0
        if not has_gap:
            return False

        return self._has_positive_net_benefit(global_steps, ctx)

    def request_rebalance(self, global_steps: int, ctx: DynamicScheduleContext) -> None:

        if not hasattr(self, "_rollouter") or self._rollouter is None:
            print("[DefaultDynamicSchedulePolicy] request_rebalance skipped: no rollouter reference available")
            return

        try:
            result = ray.get(self._rollouter.rebalance_requests.remote())
            print(
                f"[DefaultDynamicSchedulePolicy] request_rebalance done at step {global_steps}: "
                f"cleared {result.get('cleared_entries', 0)} sticky entries, "
                f"server loads: {result.get('server_loads', {})}"
            )
        except Exception as e:
            print(f"[DefaultDynamicSchedulePolicy] request_rebalance failed at step {global_steps}: {e}")
