"""
anytool_agent/advanced_training_monitor.py
Module: advanced_training_monitor.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

#!/usr/bin/env python



import time
import threading
import json
import os
import sys
from datetime import datetime
from collections import defaultdict, deque
import subprocess
import signal
import psutil
import re

current_file_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_file_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)
elif sys.path[0] != project_root:
    if project_root in sys.path:
        sys.path.remove(project_root)
    sys.path.insert(0, project_root)

from anytool_agent.utils.smart_logger import SmartLogger
from anytool_agent.utils.log_analyzer import DetailedLogAnalyzer


class AdvancedTrainingMonitor:




    def __init__(self, experiment_name, log_dir="./logs", report_interval=60):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.report_interval = report_interval
        self.running = False

        self.exp_log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.exp_log_dir, exist_ok=True)
        os.makedirs(os.path.join(self.exp_log_dir, "metrics"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_log_dir, "trajectories"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_log_dir, "charts"), exist_ok=True)
        os.makedirs(os.path.join(self.exp_log_dir, "reports"), exist_ok=True)

        self.total_steps = 0
        self.format_penalty_steps = 0
        self.repetition_penalty_steps = 0
        self.api_reward_steps = 0
        self.empty_observation_steps = 0
        self.trajectory_completions = 0
        self.successful_trajectories = 0
        self.total_rewards = deque(maxlen=100)

        self.trajectory_details = {}

        self.start_time = time.time()

        self.monitor_thread = None

        self.current_trajectory_data = {}
        self.in_trajectory_summary = False

    def start_monitoring(self, training_cmd):



        print(f" Starting Advanced Training Monitor for: {self.experiment_name}")
        print(f" Log directory: {self.exp_log_dir}")

        self.running = True

        # self.monitor_thread = threading.Thread(target=self._periodic_reporting, daemon=True)
        # self.monitor_thread.start()

        try:
            process = subprocess.Popen(training_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
            print(f" Training process started with PID: {process.pid}")

            for line in process.stdout:
                print(line, end='')
                self._parse_output_line(line)

                if not self.running:
                    break

            process.wait()

        except KeyboardInterrupt:
            print("\n Received interrupt signal")
            if 'process' in locals() and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
        finally:
            self.stop_monitoring()

    def _parse_output_line(self, line):




        if "Trajectory Completed" in line:
            self.trajectory_completions += 1
            match = re.search(r'Thread-(\d+).*Trajectory Completed\. Score: ([\d.-]+), Steps: (\d+)', line)
            if match:
                thread_id, score, steps = match.groups()
                score = float(score)
                steps = int(steps)
                self.total_rewards.append(score)
                if score > 0.5:
                    self.successful_trajectories += 1

                self.trajectory_details[thread_id] = {
                    'score': score,
                    'steps': steps,
                    'completed_at': time.time()
                }
                self._generate_trajectory_detail_report(thread_id)

        if "TRAJECTORY DETAILED SUMMARY" in line:
            if self.current_trajectory_data:
                self._record_trajectory_data()

            self.in_trajectory_summary = True
            self.current_trajectory_data = {}

        if "Trajectory Completed" in line:
            self.trajectory_completions += 1
            match = re.search(r'Thread-(\d+).*Trajectory Completed\. Score: ([\d.-]+), Steps: (\d+)', line)
            if match:
                thread_id, score, steps = match.groups()
                score = float(score)
                steps = int(steps)
                self.total_rewards.append(score)
                if score > 0.5:
                    self.successful_trajectories += 1

                self.trajectory_details[thread_id] = {
                    'score': score,
                    'steps': steps,
                    'completed_at': time.time()
                }
                self._generate_trajectory_detail_report(thread_id)

        if self.in_trajectory_summary:
            if " Total Steps:" in line:
                steps_match = re.search(r'Total Steps: (\d+)', line)
                if steps_match:
                    self.current_trajectory_data['total_steps'] = int(steps_match.group(1))

            elif " API Reward Rate:" in line:
                rate_match = re.search(r'API Reward Rate: ([\d.]+)%', line)
                if rate_match:
                    self.current_trajectory_data['api_rate'] = float(rate_match.group(1))

            elif " Format Penalty Rate:" in line:
                rate_match = re.search(r'Format Penalty Rate: ([\d.]+)%', line)
                if rate_match:
                    self.current_trajectory_data['format_rate'] = float(rate_match.group(1))

            elif " Repetition Penalty Rate:" in line:
                rate_match = re.search(r'Repetition Penalty Rate: ([\d.]+)%', line)
                if rate_match:
                    self.current_trajectory_data['repetition_rate'] = float(rate_match.group(1))

        if "============================================================" in line and self.in_trajectory_summary:
            self._record_trajectory_data()
            self.in_trajectory_summary = False
            self.current_trajectory_data = {}

        elif " STEP STATISTICS REPORT" in line or "STEP STATISTICS REPORT" in line:
            pass

    def _record_trajectory_data(self):



        if not self.current_trajectory_data:
            return

        total_steps = self.current_trajectory_data.get('total_steps', 0)
        if total_steps > 0:
            api_rate = self.current_trajectory_data.get('api_rate', 0.0)
            format_rate = self.current_trajectory_data.get('format_rate', 0.0)
            repetition_rate = self.current_trajectory_data.get('repetition_rate', 0.0)

            api_steps = int(total_steps * api_rate / 100)
            format_steps = int(total_steps * format_rate / 100)
            repetition_steps = int(total_steps * repetition_rate / 100)

            self.total_steps += total_steps
            self.api_reward_steps += api_steps
            self.format_penalty_steps += format_steps
            self.repetition_penalty_steps += repetition_steps

    def _generate_trajectory_detail_report(self, thread_id):



        if thread_id in self.trajectory_details:
            details = self.trajectory_details[thread_id]
            # [COMMENTED OUT - TOO VERBOSE] print(f"\n TRAJECTORY {thread_id} COMPLETED REPORT")
            # [COMMENTED OUT - TOO VERBOSE] print("="*50)
            # [COMMENTED OUT - TOO VERBOSE] print(f" Score: {details['score']:.3f}")
            # [COMMENTED OUT - TOO VERBOSE] print(f" Steps: {details['steps']}")
            # [COMMENTED OUT - TOO VERBOSE] print(f" Success: {'Yes' if details['score'] > 0.5 else 'No'}")
            #
            # [COMMENTED OUT - TOO VERBOSE] print(f" Final Reward Breakdown will be shown in upcoming detailed logs...")
            # [COMMENTED OUT - TOO VERBOSE] print("="*50)

    def _periodic_reporting(self):



        while self.running:
            time.sleep(self.report_interval)
            if not self.running:
                break

        # Commenting out periodic statistics printing to reduce verbosity
        # self._generate_periodic_report()

    def _generate_periodic_report(self):



        timestamp = datetime.now().strftime("%H:%M:%S")

        print("="*60)
        print(f" STEP STATISTICS REPORT - {timestamp}")
        print("="*60)

        elapsed_time = time.time() - self.start_time
        hours, remainder = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(remainder, 60)
        time_str = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"

        print(f" Total Steps: {self.total_steps:,}")
        if self.total_steps > 0:
            print(f" Format Penalty Steps: {self.format_penalty_steps} ({self.format_penalty_steps/self.total_steps*100:.1f}%)")
            print(f" Repetition Penalty Steps: {self.repetition_penalty_steps} ({self.repetition_penalty_steps/self.total_steps*100:.1f}%)")
            print(f" API Reward Steps: {self.api_reward_steps} ({self.api_reward_steps/self.total_steps*100:.1f}%)")
            total_issues = self.format_penalty_steps + self.repetition_penalty_steps
            print(f"️  Total Issues: {total_issues} ({total_issues/self.total_steps*100:.1f}%)")
            print(f" Empty Observations: {self.empty_observation_steps}")
        else:
            print(f" Format Penalty Steps: {self.format_penalty_steps} (0.0%)")
            print(f" Repetition Penalty Steps: {self.repetition_penalty_steps} (0.0%)")
            print(f" API Reward Steps: {self.api_reward_steps} (0.0%)")
            total_issues = self.format_penalty_steps + self.repetition_penalty_steps
            print(f"️  Total Issues: {total_issues} (0.0%)")
            print(f" Empty Observations: {self.empty_observation_steps}")

        if self.trajectory_completions > 0:
            success_rate = self.successful_trajectories / self.trajectory_completions
            print(f" Success Rate: {success_rate:.1%} ({self.successful_trajectories}/{self.trajectory_completions})")
        else:
            print(f" Success Rate: 0.0% ({self.successful_trajectories}/{self.trajectory_completions})")

        if len(self.total_rewards) > 0:
            avg_recent_reward = sum(self.total_rewards) / len(self.total_rewards)
            print(f" Avg Recent Reward: {avg_recent_reward:.3f}")
        else:
            print(f" Avg Recent Reward: 0.000")

        print(f"⏱️  Running Time: {time_str}")

        print("")
        print("="*60)

    def stop_monitoring(self):



        print("\n Stopping Advanced Training Monitor...")
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        print(" Monitor stopped.")


def main():



    if len(sys.argv) < 3:
        print("Usage: python advanced_training_monitor.py <experiment_name> <training_command>")
        print("Example: python advanced_training_monitor.py exp1 'python -m anytool_agent.main_ppo ...'")
        sys.exit(1)

    experiment_name = sys.argv[1]
    training_cmd = ' '.join(sys.argv[2:])

    monitor = AdvancedTrainingMonitor(experiment_name)
    monitor.start_monitoring(training_cmd)


if __name__ == "__main__":
    main()