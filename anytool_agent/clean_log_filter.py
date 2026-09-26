"""
anytool_agent/clean_log_filter.py
Log cleaning and filtering utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
import sys
import threading
import queue
import time
from datetime import datetime

class CleanTrainingMonitor:



    def __init__(self):
        self.output_queue = queue.Queue()
        self.stats = {
            'total_steps': 0,
            'completed_trajectories': 0,
            'success_count': 0,
            'format_penalties': 0,
            'repetition_penalties': 0,
            'empty_observations': 0,
            'token_overflows': 0,
            'running_time': 0,
            'recent_avg_reward': 0.0
        }
        self.start_time = time.time()

    def is_noise_line(self, line):



        noise_patterns = [
            r'\[DEBUG-WORKER\]',
            r'Rollout progress.*tokens/s',
            r'INFO.*env_worker\.execute successfully',
            r'INFO.*Retrieving result for Task',
            r'INFO.*Task.*COMPLETED',
            r'Epoch train\.\d+\.\d+:.*Collecting rollouts',
            r'INFO.*STARTED for Task',
            r'INFO.*Retrieving result for Task',
            r'INFO.*COMPLETED',
        ]

        for pattern in noise_patterns:
            if re.search(pattern, line):
                return True
        return False

    def is_key_info_line(self, line):



        key_patterns = [
            r'Trajectory Completed',
            r'Step Statistics',
            r'Total Steps:',
            r'Format Penalty',
            r'Repetition Penalty',
            r'API Reward Steps',
            r'Success Rate',
            r'Avg Recent Reward',
            r'Running Time',
            r'Token Overflow',
            r'Ghost Penalty',
            r'Token-Level Detail',
            r'Idx.*Token_Text.*StepID.*API_Rew',
            r'Post-Adv',
            r'Pre-Adv',
            r'Out_Adv',
        ]

        for pattern in key_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                return True
        return False

    def extract_trajectory_info(self, line):



        match = re.search(r'Thread-(\d+).*Trajectory Completed\. Score: ([\d.-]+), Steps: (\d+)', line)
        if match:
            thread_id, score, steps = match.groups()
            score = float(score)
            steps = int(steps)
            self.stats['completed_trajectories'] += 1
            if score > 0.5:
                self.stats['success_count'] += 1
            return thread_id, score, steps
        return None, None, None

    def extract_format_penalty(self, line):



        if '[Format Penalty]' in line:
            self.stats['format_penalties'] += 1
            return True
        return False

    def extract_repetition_penalty(self, line):



        if '[Repetition Penalty]' in line:
            self.stats['repetition_penalties'] += 1
            return True
        return False

    def extract_token_overflow(self, line):



        if 'Token Overflow' in line:
            self.stats['token_overflows'] += 1
            return True
        return False

    def extract_empty_observation(self, line):



        if 'empty observation' in line:
            self.stats['empty_observations'] += 1
            return True
        return False

    def filter_and_forward(self, input_stream, output_stream):



        recent_rewards = []

        for line in input_stream:
            self.stats['running_time'] = int(time.time() - self.start_time)

            thread_id, score, steps = self.extract_trajectory_info(line)
            if thread_id is not None:
                recent_rewards.append(score)
                if len(recent_rewards) > 10:
                    recent_rewards.pop(0)
                self.stats['recent_avg_reward'] = sum(recent_rewards) / len(recent_rewards) if recent_rewards else 0.0

            self.extract_format_penalty(line)
            self.extract_repetition_penalty(line)
            self.extract_token_overflow(line)
            self.extract_empty_observation(line)

            if self.is_key_info_line(line) or not self.is_noise_line(line):
                if not re.search(r'DEBUG.*execute', line):
                    if self.is_key_info_line(line) or not re.search(r'DEBUG.*execute', line):
                        output_stream.write(line)
                        output_stream.flush()

    def print_periodic_summary(self):



        while True:
            time.sleep(30)

            success_rate = (self.stats['success_count'] / self.stats['completed_trajectories'] * 100
                           if self.stats['completed_trajectories'] > 0 else 0)

            print(f"\n PERIODIC SUMMARY (Running: {self.stats['running_time']}s)")
            print(f" Completed: {self.stats['completed_trajectories']} | Success: {success_rate:.1f}%")
            print(f" Avg Recent Reward: {self.stats['recent_avg_reward']:.3f}")
            print(f" Issues - Fmt:{self.stats['format_penalties']}, Rep:{self.stats['repetition_penalties']}, Emp:{self.stats['empty_observations']}, TknOver:{self.stats['token_overflows']}")
            print("-" * 80)

def main():



    monitor = CleanTrainingMonitor()

    summary_thread = threading.Thread(target=monitor.print_periodic_summary, daemon=True)
    summary_thread.start()

    monitor.filter_and_forward(sys.stdin, sys.stdout)

if __name__ == "__main__":
    main()