"""
anytool_agent/preprocess/generators.py
Module: generators.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# anytool_agent/preprocess/generators.py

import json
import os
import re
import ast
import sys
from tqdm import tqdm

# The adapter directory is not an AppWorld data root. Honor APPWORLD_PATH
# (see .env.example) only when APPWORLD_ROOT is unset, and never overwrite a
# root the user already pointed at the downloaded AppWorld data.
if not os.environ.get("APPWORLD_ROOT") and os.environ.get("APPWORLD_PATH"):
    os.environ["APPWORLD_ROOT"] = os.environ["APPWORLD_PATH"]
# ------------------------------------

from appworld import AppWorld, load_task_ids
from anytool_agent.client.llm_client import DashScopeClient
from anytool_agent.preprocess.prompts import APP_SELECTION_SYSTEM_PROMPT, APP_SELECTION_USER_TEMPLATE

def extract_json_from_str(text: str):






    text = text.strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        result = ast.literal_eval(text)
        if isinstance(result, (dict, list)):
            return result
    except (ValueError, SyntaxError):
        pass

    pattern = r"(\{.*\}|\[.*\])"
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        clean_str = match.group(1)
        try:
            return json.loads(clean_str)
        except json.JSONDecodeError:
            pass
        try:
            result = ast.literal_eval(clean_str)
            if isinstance(result, (dict, list)):
                return result
        except (ValueError, SyntaxError):
            pass
            
    raise ValueError(f"Unable to parse data: {text[:100]}...")


class ToolManualGenerator:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def _classify_action_type(self, api_name: str) -> str:
        api_name_lower = api_name.lower()
        info_keywords = [
            "get", "list", "show", "search", "find", "read", "check", 
            "count", "is_", "peek", "status", "help", "view"
        ]
        if any(api_name_lower.startswith(k) for k in info_keywords):
            return "Informational Action"
        return "Executive Action"

    def generate(self, filename="appworld_tool_manual.json"):
        print(f"\n[ToolManualGenerator] Generating tool manual...")
        output_path = os.path.join(self.output_dir, filename)
        
        try:
            task_ids = load_task_ids("train")
            if not task_ids:
                raise ValueError("No task IDs were loaded")
            world = AppWorld(task_id=task_ids[0])
        except Exception as e:
            print(f" Failed to initialize AppWorld: {e}")
            return

        manual_data = {}

        try:
            raw_apps_output = world.execute("print(apis.api_docs.show_app_descriptions())")
            apps_list = extract_json_from_str(raw_apps_output)

            for app in tqdm(apps_list, desc="Parsing application documentation"):
                if isinstance(app, dict):
                    app_name = app.get('name')
                    app_desc = app.get('description', '')
                else:
                    print(f"️ Unable to parse app data structure: {app}")
                    continue

                if not app_name:
                    continue

                manual_data[app_name] = {
                    "description": app_desc,
                    "apis": {}
                }

                api_list_cmd = f"print(apis.api_docs.show_api_descriptions(app_name='{app_name}'))"
                raw_apis_output = world.execute(api_list_cmd)
                
                try:
                    api_descriptions = extract_json_from_str(raw_apis_output)
                except ValueError:
                    print(f"️ Skipping {app_name}: API list parsing failed")
                    continue

                for api_item in api_descriptions:
                    if isinstance(api_item, dict):
                        api_name_token = api_item.get('name')
                    elif isinstance(api_item, str):
                        api_name_token = api_item.split(" : ")[0]
                    else:
                        continue

                    if not api_name_token:
                        continue
                    
                    api_doc_cmd = f"print(apis.api_docs.show_api_doc(app_name='{app_name}', api_name='{api_name_token}'))"
                    raw_doc_output = world.execute(api_doc_cmd)
                    
                    try:
                        api_doc = extract_json_from_str(raw_doc_output)
                    except ValueError:
                        print(f"️ Skipping {app_name}.{api_name_token}: documentation parsing failed (Raw: {raw_doc_output[:50]}...)")
                        continue

                    action_type = self._classify_action_type(api_name_token)

                    manual_data[app_name]["apis"][api_name_token] = {
                        "call_name": f"apis.{app_name}.{api_name_token}",
                        "action_type": action_type,
                        "description": api_doc.get("description", ""),
                        "parameters": api_doc.get("parameters", []),
                        "returns": api_doc.get("response_schemas", {})
                    }
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(manual_data, f, indent=4, ensure_ascii=False)
            print(f" Tool manual generated: {output_path}")

        except Exception as e:
            print(f" Error generating manual: {e}")
            import traceback
            traceback.print_exc()
        finally:
            world.close()


class TaskAppLabeler:



    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        if not os.environ.get("DASHSCOPE_API_KEY"):
            print("WARNING: DASHSCOPE_API_KEY was not detected; LLM calls will fail.")
        
        try:
            self.client = DashScopeClient(model_name="qwen3.5-plus", temperature=0.0)
        except Exception as e:
            print(f"Client initialization failed: {e}")
            self.client = None

    def _get_apps_context(self):

        task_ids = load_task_ids("train")
        world = AppWorld(task_id=task_ids[0])
        try:
            raw_output = world.execute("print(apis.api_docs.show_app_descriptions())")
            apps_data = extract_json_from_str(raw_output)
            
            apps_list = []
            for app in apps_data:
                if isinstance(app, dict) and 'name' in app:
                    apps_list.append(app['name'])
                elif isinstance(app, str):
                    apps_list.append(app)
            
            return json.dumps(apps_list) 
        finally:
            world.close()

    def run(self, splits, filename_prefix="task_app_labels"):
        print(f"\n[TaskAppLabeler] Starting task labeling (splits: {splits})...")
        if not self.client:
            print(" Cannot run: LLM client is not ready.")
            return

        try:
            apps_context = self._get_apps_context()
        except Exception as e:
            print(f" Failed to retrieve app list: {e}")
            return

        for split in splits:
            try:
                task_ids = load_task_ids(split)
            except Exception as e:
                print(f"️ Skipping split '{split}': could not load (error: {e})。")
                continue
                
            print(f"Processing {split} split, total {len(task_ids)} tasks...")
            split_results = []
            
            for tid in tqdm(task_ids, desc=f"Labeling {split}"):
                try:
                    world = AppWorld(task_id=tid)
                    query = world.task.instruction
                    world.close()

                    messages = [
                        {"role": "system", "content": APP_SELECTION_SYSTEM_PROMPT},
                        {"role": "user", "content": APP_SELECTION_USER_TEMPLATE.format(
                            apps_context=apps_context,
                            query=query
                        )}
                    ]

                    response = self.client.chat_with_retry(messages)
                    cleaned_resp = response.replace("```json", "").replace("```", "").strip()
                    
                    try:
                        needed_apps = extract_json_from_str(cleaned_resp)
                        if not isinstance(needed_apps, list):
                            needed_apps = [str(needed_apps)]
                    except Exception:
                        needed_apps = ["PARSE_ERROR", cleaned_resp]

                    split_results.append({
                        "TaskID": tid,
                        "Query": query,
                        "NeededApps": needed_apps
                    })

                except Exception as e:
                    split_results.append({"TaskID": tid, "Error": str(e)})

            output_filename = f"{filename_prefix}_{split}.json"
            output_path = os.path.join(self.output_dir, output_filename)
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(split_results, f, indent=4, ensure_ascii=False)
            
            print(f" {split}  split labeling complete; results saved to: {output_path}")

        print("\n All requested datasets have been processed.")