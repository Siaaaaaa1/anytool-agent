"""
anytool_agent/utils/smart_logger.py
Module: smart_logger.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# anytool_agent/utils/smart_logger.py
import os
import json
import uuid
import re
from datetime import datetime
import threading
import fcntl
import numpy as np
import torch
from loguru import logger

_global_instance: "SmartLogger | None" = None


class SmartLogger:





    def __init__(self, log_dir="./log"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        uid_prefix = str(uuid.uuid4())[:4]
        date_str = datetime.now().strftime("%m%d")
        base_name = os.path.join(self.log_dir, f"log_{uid_prefix}_{date_str}")
        
        self.step_log_file = f"{base_name}_steps.jsonl"
        self.report_log_file = f"{base_name}_reports.json"
        
        self._init_file()
        
        self.history_response_lengths = []
        self.initial_response_length = None
        self.history_pg_loss = []
        
        self._thread_lock = threading.Lock()

        global _global_instance
        _global_instance = self

        logger.info(f" SmartLogger initialized.\nSteps Tracking: {self.step_log_file}\nReports Tracking: {self.report_log_file}")

    @staticmethod
    def get_instance() -> "SmartLogger | None":

        return _global_instance

    def log_pipeline_event(self, event_type: str, data: dict) -> None:





        report = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": "pipeline_event",
            "event": event_type,
            **data,
        }
        self._safe_write(step_data=None, analysis_report=report)

    def log_pipeline_step(self, data: dict) -> None:




        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": "pipeline_step",
            **data,
        }
        self._safe_write(step_data=record, analysis_report=None)

    def _init_file(self):

        if not os.path.exists(self.report_log_file):
            with open(self.report_log_file, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    def _safe_write(self, step_data, analysis_report=None):




        with self._thread_lock:
            try:
                if step_data:
                    with open(self.step_log_file, "a", encoding="utf-8") as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        try:
                            f.write(json.dumps(step_data, ensure_ascii=False) + "\n")
                        finally:
                            fcntl.flock(f, fcntl.LOCK_UN)
                
                if analysis_report:
                    with open(self.report_log_file, "r+", encoding="utf-8") as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        try:
                            content = json.load(f)
                            # Prepend analysis reports
                            content.insert(0, analysis_report)
                            f.seek(0)
                            json.dump(content, f, ensure_ascii=False, indent=2)
                            f.truncate()
                        finally:
                            fcntl.flock(f, fcntl.LOCK_UN)
            except Exception as e:
                logger.error(f"[SmartLogger] Critical error during safe write: {e}")

    def clean_multimodal_tokens(self, text: str) -> str:

        if not isinstance(text, str):
            text = str(text)
        text = re.sub(r'<image>|<patch_\d+>', '', text)
        text = text.replace('\n', '\\n')
        return text

    def process_trajectories(self, trajectories, is_agent=True):



        processed_list = []
        if not trajectories:
            return processed_list

        for traj in trajectories:
            parsed_traj = {"task_id": getattr(traj, "task_id", "unknown"), "steps": []}
            
            if is_agent and hasattr(traj, "steps"):
                for step_idx, step in enumerate(traj.steps):
                    action_text = self.clean_multimodal_tokens(getattr(step, 'action', ''))
                    obs_text = self.clean_multimodal_tokens(getattr(step, 'observation', ''))
                    
                    parsed_traj["steps"].append({
                        "step_order": step_idx,
                        "Agent": action_text,
                        "Environment": obs_text,
                        "Reward": getattr(step, 'reward', 0.0),
                        "Is_Terminal": getattr(step, 'done', False)
                    })
            else:
                raw_text = getattr(traj, "text", str(traj))
                parsed_traj["steps"].append({"content": self.clean_multimodal_tokens(raw_text)})
                
            processed_list.append(parsed_traj)
            
        return processed_list

    def _check_grpo_alignment(self, batch):



        if not batch or "response_mask" not in batch.batch:
            return "No batch or mask provided."
            
        try:
            mask = batch.batch["response_mask"].bool()
            rewards = batch.batch.get("token_level_rewards", None)
            advantages = batch.batch.get("advantages", None)
            
            issues = []
            if rewards is not None:
                invalid_rewards = rewards[~mask]
                if (invalid_rewards != 0).any():
                    issues.append("CRITICAL: Found non-zero rewards on padding/masked tokens.")
            if advantages is not None:
                invalid_advs = advantages[~mask]
                if (invalid_advs != 0).any():
                    issues.append("CRITICAL: Found non-zero advantages on padding/masked tokens.")
                    
            return "Alignment Passed" if not issues else " | ".join(issues)
        except Exception as e:
            return f"Alignment check failed: {str(e)}"

    def _extract_grpo_stats(self, batch):



        stats = {"success_rate": 0.0, "total_trajectories": 0, "alignment_check": "N/A"}
        if not batch:
            return stats
            
        try:
            stats["alignment_check"] = self._check_grpo_alignment(batch)
            
            rewards = batch.batch.get("outcome_reward_tensor", batch.batch.get("token_level_rewards", None))
            if rewards is not None:
                traj_scores = rewards.sum(dim=-1).cpu().numpy()
                stats["total_trajectories"] = len(traj_scores)
                success_count = (traj_scores > 0).sum()
                stats["success_rate"] = float(success_count) / len(traj_scores) if len(traj_scores) > 0 else 0.0
                
        except Exception as e:
            logger.warning(f"[SmartLogger] Failed to extract GRPO stats: {e}")
            
        return stats

    def run_diagnostics(self, step, metrics):




        report = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        resp_len = metrics.get("response_length/mean", 0.0)
        entropy = metrics.get("actor/entropy_loss", 1.0)
        grad_norm = metrics.get("actor/grad_norm", 0.0)
        pg_loss = metrics.get("actor/pg_loss", 0.0)
        ppo_kl = metrics.get("actor/ppo_kl", 0.0)
        
        if resp_len > 0:
            if self.initial_response_length is None:
                self.initial_response_length = resp_len
            self.history_response_lengths.append(resp_len)
            if len(self.history_response_lengths) > 5:
                self.history_response_lengths.pop(0)
                
        self.history_pg_loss.append(pg_loss)
        if len(self.history_pg_loss) > 5:
            self.history_pg_loss.pop(0)

        if len(self.history_response_lengths) == 5:
            avg_last_5 = np.mean(self.history_response_lengths)
            if resp_len < avg_last_5 * 0.6 or (self.initial_response_length and resp_len < self.initial_response_length * 0.5):
                report.append(f"[CRITICAL] Response length collapsed to {resp_len:.1f}. Potential Reward Hacking detected: Agent might be 'shutting up' to avoid penalties.")

        if entropy < 0.05:
            report.append(f"[WARNING] Mode Collapse Risk: actor/entropy_loss ({entropy:.4f}) is dangerously low. Model is losing output diversity.")

        if grad_norm > 30.0:
            report.append(f"[CRITICAL] Policy Collapse Risk: actor/grad_norm ({grad_norm:.2f}) exploded (> 30).")
        if len(self.history_pg_loss) == 5:
            loss_variance = np.var(self.history_pg_loss)
            if loss_variance > 10.0:
                report.append(f"[WARNING] Unstable Policy: High pg_loss variance ({loss_variance:.2f}) over last 5 steps.")

        if ppo_kl > 0.15:
            report.append(f"[CRITICAL] Divergence Risk: actor/ppo_kl ({ppo_kl:.4f}) exceeded 0.15. Model is deviating severely from reference policy; gibberish generation likely.")

        if not report:
            return None
            
        return {
            "timestamp": timestamp,
            "step": step,
            "risks_detected": report
        }

    def log_step(self, step, metrics, batch=None, trajectories=None, is_agent=True):



        core_metrics = {k: v for k, v in metrics.items() if k in [
            "actor/pg_loss", "actor/entropy_loss", "actor/ppo_kl", 
            "actor/grad_norm", "critic/score/mean", "response_length/mean"
        ]}
        
        clean_trajectories = self.process_trajectories(trajectories, is_agent=is_agent)
        
        grpo_stats = self._extract_grpo_stats(batch)
        
        step_data = {
            "step": step,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": core_metrics,
            "grpo_stats": grpo_stats,
            "trajectories": clean_trajectories
        }
        
        analysis_report = self.run_diagnostics(step, metrics)
        
        self._safe_write(step_data=step_data, analysis_report=analysis_report)