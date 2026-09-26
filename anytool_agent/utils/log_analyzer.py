"""
anytool_agent/utils/log_analyzer.py
Module: log_analyzer.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

#!/usr/bin/env python




import re
import json
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from collections import defaultdict, Counter
import numpy as np
import seaborn as sns
from tqdm import tqdm
import sys
import os
from typing import Dict, List, Tuple, Optional


class DetailedLogAnalyzer:




    def __init__(self, log_file_path: str):
        self.log_file_path = log_file_path
        self.lines = []
        self.results = {
            'step_info': [],
            'format_penalty_info': [],
            'empty_observation_info': [],
            'degeneration_info': [],
            'trajectory_completion_info': [],
            'timing_info': [],
            'reward_info': []
        }
        self.patterns = {
            'step_start': r'\[(\d{2}:\d{2}:\d{2})\].*\[MainLoop\] Step (\d+) \(Epoch ([^)]+)\): Started',
            'format_penalty': r'\[(\d{2}:\d{2}:\d{2})\].*\[RewardCalc\] \[Format Penalty\] found (\d+) python code blocks \(expected exactly 1\)',
            'empty_observation': r'\[(\d{2}:\d{2}:\d{2})\].*\[WARNING\] Environment returned empty observation for step\. Reward: ([\d.-]+)',
            'degeneration': r'\[(\d{2}:\d{2}:\d{2})\].*\[RewardCalc\] \[Step Degeneration\] Step \d+: (.*)',
            'trajectory_completed': r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)\].*\[AgentFlow\] Thread-\d+ Trajectory Completed\. Score: ([\d.]+), Steps: (\d+)',
            'epoch_stats': r'\[(\d{2}:\d{2}:\d{2})\].*\[MainLoop\] Step \d+: Epoch Stats.*',
        }

    def load_log(self):

        print(f"Loading log file: {self.log_file_path}")
        with open(self.log_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            self.lines = f.readlines()
        print(f"Loaded {len(self.lines)} lines")

    def parse_log(self):

        print("Parsing log file...")
        for i, line in enumerate(tqdm(self.lines, desc="Processing lines")):
            # Step start
            step_match = re.search(self.patterns['step_start'], line)
            if step_match:
                self.results['step_info'].append({
                    'line_num': i,
                    'timestamp': step_match.group(1),
                    'step': int(step_match.group(2)),
                    'epoch': float(step_match.group(3).split()[0])
                })

            # Format penalty
            fmt_match = re.search(self.patterns['format_penalty'], line)
            if fmt_match:
                self.results['format_penalty_info'].append({
                    'line_num': i,
                    'timestamp': fmt_match.group(1),
                    'code_blocks': int(fmt_match.group(2))
                })

            # Empty observation
            empty_match = re.search(self.patterns['empty_observation'], line)
            if empty_match:
                self.results['empty_observation_info'].append({
                    'line_num': i,
                    'timestamp': empty_match.group(1),
                    'reward': float(empty_match.group(2))
                })

            # Degeneration
            degen_match = re.search(self.patterns['degeneration'], line)
            if degen_match:
                self.results['degeneration_info'].append({
                    'line_num': i,
                    'timestamp': degen_match.group(1),
                    'reason': degen_match.group(2)
                })

            # Trajectory completion
            traj_match = re.search(self.patterns['trajectory_completed'], line)
            if traj_match:
                self.results['trajectory_completion_info'].append({
                    'line_num': i,
                    'datetime': traj_match.group(1),
                    'score': float(traj_match.group(2)),
                    'steps': int(traj_match.group(3))
                })

        print(f"Parsed {len(self.results['step_info'])} steps")
        print(f"Parsed {len(self.results['format_penalty_info'])} format penalties")
        print(f"Parsed {len(self.results['empty_observation_info'])} empty observations")
        print(f"Parsed {len(self.results['degeneration_info'])} degenerations")
        print(f"Parsed {len(self.results['trajectory_completion_info'])} trajectory completions")

    def generate_detailed_report(self):

        report = []
        report.append("="*80)
        report.append("DETAILED AGENTEVOLVER TRAINING LOG ANALYSIS REPORT")
        report.append("="*80)
        report.append("")

        report.append("1. BASIC STATISTICS")
        report.append("-"*30)
        report.append(f"Total Lines Processed: {len(self.lines):,}")
        report.append(f"Steps Detected: {len(self.results['step_info'])}")
        report.append(f"Format Penalty Issues: {len(self.results['format_penalty_info'])}")
        report.append(f"Empty Observations: {len(self.results['empty_observation_info'])}")
        report.append(f"Degeneration Events: {len(self.results['degeneration_info'])}")
        report.append(f"Trajectory Completions: {len(self.results['trajectory_completion_info'])}")
        report.append("")

        if self.results['format_penalty_info']:
            report.append("2. FORMAT PENALTY ANALYSIS")
            report.append("-"*30)
            fp_df = pd.DataFrame(self.results['format_penalty_info'])
            report.append(f"Average code blocks per penalty: {fp_df['code_blocks'].mean():.2f}")
            report.append(f"Most common code block counts:")
            for count, freq in Counter(fp_df['code_blocks']).most_common(5):
                report.append(f"  - {count} blocks: {freq} times")
            report.append("")

        if self.results['empty_observation_info']:
            report.append("3. EMPTY OBSERVATION ANALYSIS")
            report.append("-"*30)
            eo_df = pd.DataFrame(self.results['empty_observation_info'])
            report.append(f"Average reward for empty observations: {eo_df['reward'].mean():.3f}")
            report.append(f"Reward range: [{eo_df['reward'].min():.3f}, {eo_df['reward'].max():.3f}]")
            report.append("")

        if self.results['degeneration_info']:
            report.append("4. DEGENERATION ANALYSIS")
            report.append("-"*30)
            degen_counts = Counter([d['reason'] for d in self.results['degeneration_info']])
            report.append("Top degeneration reasons:")
            for reason, count in degen_counts.most_common(10):
                report.append(f"  - {reason}: {count} times")
            report.append("")

        if self.results['trajectory_completion_info']:
            report.append("5. TRAJECTORY PERFORMANCE ANALYSIS")
            report.append("-"*30)
            traj_df = pd.DataFrame(self.results['trajectory_completion_info'])
            report.append(f"Score Statistics:")
            report.append(f"  - Mean Score: {traj_df['score'].mean():.3f}")
            report.append(f"  - Median Score: {traj_df['score'].median():.3f}")
            report.append(f"  - Std Deviation: {traj_df['score'].std():.3f}")
            report.append(f"  - Min Score: {traj_df['score'].min():.3f}")
            report.append(f"  - Max Score: {traj_df['score'].max():.3f}")
            report.append("")
            report.append(f"Steps Statistics:")
            report.append(f"  - Mean Steps: {traj_df['steps'].mean():.1f}")
            report.append(f"  - Median Steps: {traj_df['steps'].median():.1f}")
            report.append(f"  - Min Steps: {traj_df['steps'].min()}")
            report.append(f"  - Max Steps: {traj_df['steps'].max()}")
            report.append("")

        if self.results['step_info']:
            report.append("6. STEP TIMELINE")
            report.append("-"*30)
            for step_info in self.results['step_info'][:10]:
                report.append(f"  Step {step_info['step']} (Epoch {step_info['epoch']}): {step_info['timestamp']}")
            if len(self.results['step_info']) > 10:
                report.append("  ...")
                for step_info in self.results['step_info'][-5:]:
                    report.append(f"  Step {step_info['step']} (Epoch {step_info['epoch']}): {step_info['timestamp']}")
            report.append("")

        total_issues = (
            len(self.results['format_penalty_info']) +
            len(self.results['empty_observation_info']) +
            len(self.results['degeneration_info'])
        )
        report.append("7. SUMMARY & RECOMMENDATIONS")
        report.append("-"*30)
        report.append(f"Total Issues Detected: {total_issues}")
        if len(self.results['trajectory_completion_info']) > 0:
            traj_df = pd.DataFrame(self.results['trajectory_completion_info'])
            avg_score = traj_df['score'].mean()
            report.append(f"Average Trajectory Score: {avg_score:.3f}")

            if avg_score < 0.3:
                report.append("Recommendation: Performance is poor (< 0.3), consider reviewing reward calculation and policy training")
            elif avg_score < 0.6:
                report.append("Recommendation: Performance is moderate (0.3-0.6), some improvements needed")
            else:
                report.append("Recommendation: Performance is good (> 0.6), training is effective")

        report.append("")
        report.append("="*80)
        report.append("ANALYSIS COMPLETE")
        report.append("="*80)

        return "\n".join(report)

    def save_report(self, output_path: str):

        report = self.generate_detailed_report()
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"Detailed report saved to: {output_path}")

    def plot_analysis(self, output_dir: str):

        os.makedirs(output_dir, exist_ok=True)

        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('AnyToolAgent Training Analysis Dashboard', fontsize=16)

        # 1. Trajectory scores distribution
        if self.results['trajectory_completion_info']:
            traj_df = pd.DataFrame(self.results['trajectory_completion_info'])
            axes[0, 0].hist(traj_df['score'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 0].set_title('Distribution of Trajectory Scores')
            axes[0, 0].set_xlabel('Score')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].grid(True, alpha=0.3)

        # 2. Steps per trajectory
        if self.results['trajectory_completion_info']:
            traj_df = pd.DataFrame(self.results['trajectory_completion_info'])
            axes[0, 1].hist(traj_df['steps'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            axes[0, 1].set_title('Distribution of Steps per Trajectory')
            axes[0, 1].set_xlabel('Steps')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].grid(True, alpha=0.3)

        # 3. Format penalty counts over time (simplified timeline)
        if self.results['format_penalty_info']:
            fp_df = pd.DataFrame(self.results['format_penalty_info'])
            # Group by first digit of timestamp to create time buckets
            fp_df['time_bucket'] = [t[:2] for t in fp_df['timestamp']]  # hour
            bucket_counts = fp_df.groupby('time_bucket').size()
            axes[1, 0].plot(bucket_counts.index, bucket_counts.values, marker='o', color='red')
            axes[1, 0].set_title('Format Penalty Counts Over Time')
            axes[1, 0].set_xlabel('Time Bucket (Hour)')
            axes[1, 0].set_ylabel('Count')
            axes[1, 0].grid(True, alpha=0.3)

        # 4. Empty observation rewards
        if self.results['empty_observation_info']:
            eo_df = pd.DataFrame(self.results['empty_observation_info'])
            axes[1, 1].scatter(range(len(eo_df)), eo_df['reward'], alpha=0.6, color='orange')
            axes[1, 1].set_title('Empty Observation Rewards')
            axes[1, 1].set_xlabel('Observation Index')
            axes[1, 1].set_ylabel('Reward')
            axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'training_analysis_dashboard.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Analysis plots saved to: {output_dir}")


def analyze_log_file(log_path: str, output_dir: str = None):

    if not os.path.exists(log_path):
        print(f"Error: Log file does not exist: {log_path}")
        return

    if output_dir is None:
        output_dir = os.path.splitext(log_path)[0] + "_analysis"

    analyzer = DetailedLogAnalyzer(log_path)
    analyzer.load_log()
    analyzer.parse_log()

    analyzer.save_report(os.path.join(output_dir, "detailed_analysis_report.txt"))

    analyzer.plot_analysis(output_dir)

    print("\nKEY STATISTICS:")
    print(f"- Total Trajectories: {len(analyzer.results['trajectory_completion_info'])}")
    if analyzer.results['trajectory_completion_info']:
        traj_df = pd.DataFrame(analyzer.results['trajectory_completion_info'])
        print(f"- Average Score: {traj_df['score'].mean():.3f}")
        print(f"- Average Steps: {traj_df['steps'].mean():.1f}")
    print(f"- Format Penalties: {len(analyzer.results['format_penalty_info'])}")
    print(f"- Empty Observations: {len(analyzer.results['empty_observation_info'])}")
    print(f"- Degeneration Events: {len(analyzer.results['degeneration_info'])}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python log_analyzer.py <log_file_path> [output_directory]")
        sys.exit(1)

    log_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    analyze_log_file(log_path, output_dir)