"""
anytool_agent/client/env_client.py
HTTP client for communicating with the environment service.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# env_client.py
from typing import Dict, List, Any

import requests
from loguru import logger


class EnvClient:



    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        self.timeout = 300.0

    def _make_request(
        self,
        endpoint: str,
        env_type: str = "default",
        task_id: str = None,
        instance_id: str = None,
        messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,
        **kwargs,
    ) -> Dict:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        
        data = {
            "env_type": env_type,
            "task_id": task_id,
            "instance_id": instance_id,
            "messages": messages or {},
            "params": params or {},
            **kwargs,
        }

        # 3. Build request headers
        from urllib.parse import urlparse
        parsed = urlparse(self.base_url)
        host_header = parsed.netloc or "localhost:8080"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "AnyToolAgent-Client/1.0",
            "Host": host_header,
        }

        try:
            response = requests.post(
                url, 
                json=data, 
                headers=headers,
                timeout=self.timeout
            )
            
            if response.status_code != 200:
                logger.error(f"Server error {response.status_code} for {url}")
                logger.error(f"Response body: {response.text}")
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP Error: {str(e)} | URL: {url}")
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {str(e)} | URL: {url}")
            raise

    def get_env_profile(
        self, env_type: str, split: str = "train", params: dict | None = None
    ) -> List[str]:











        payload: dict = {"env_type": env_type}
        if params:
            payload["params"] = params
            
        response = self._make_request(
            endpoint="/get_env_profile", env_type=env_type, params={"split": split}
        )
        logger.debug(f"get_env_profile split: {split}")
        return response["data"]

    def get_tools_info(
        self, instance_id: str, messages: Dict = {}, params: Dict = {}
    ) -> float:











        response = self._make_request(
            endpoint="get_info",
            instance_id=instance_id,
            messages=messages,
            params=params,
        )
        return response["data"]

    def create_instance(
        self, env_type: str, task_id: str, instance_id: str = None, params: Dict = None
    ) -> dict:












        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._make_request(
                    endpoint="create",
                    env_type=env_type,
                    task_id=task_id,
                    instance_id=instance_id,
                    params=params,
                )
                return response["data"]
            except requests.exceptions.HTTPError as e:
                if "500 Server Error" in str(e) and env_type == "appworld":
                    if attempt < max_retries - 1:
                        logger.warning(f"AppWorld create_instance failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                        import time
                        time.sleep(2**(attempt))
                    else:
                        logger.error(f"All {max_retries} attempts to create AppWorld instance failed.")
                        raise
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"create_instance failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                    import time
                    time.sleep(2**(attempt))
                else:
                    logger.error(f"All {max_retries} attempts to create instance failed.")
                    raise

    def step(self, instance_id: str, action: Dict = {}, params: Dict = {}) -> dict:











        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._make_request(
                    endpoint="step", instance_id=instance_id, messages=action, params=params
                )
                return response["data"]
            except requests.exceptions.HTTPError as e:
                if "500 Server Error" in str(e):
                    if attempt < max_retries - 1:
                        logger.warning(f"AppWorld step failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                        import time
                        time.sleep(2**(attempt))
                    else:
                        logger.error(f"All {max_retries} attempts to step in AppWorld failed.")
                        raise
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"step failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                    import time
                    time.sleep(2**(attempt))
                else:
                    logger.error(f"All {max_retries} attempts to step failed.")
                    raise

    def evaluate(
        self, instance_id: str, messages: Dict = {}, params: Dict = {}
    ) -> float:











        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._make_request(
                    endpoint="evaluate",
                    instance_id=instance_id,
                    messages=messages,
                    params=params,
                )
                return response["data"]
            except requests.exceptions.HTTPError as e:
                if "500 Server Error" in str(e):
                    if attempt < max_retries - 1:
                        logger.warning(f"AppWorld evaluate failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                        import time
                        time.sleep(2**(attempt))
                    else:
                        logger.error(f"All {max_retries} attempts to evaluate AppWorld failed.")
                        raise
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"evaluate failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                    import time
                    time.sleep(2**(attempt))
                else:
                    logger.error(f"All {max_retries} attempts to evaluate failed.")
                    raise

    def compute_db_diff(self, instance_id: str) -> dict:
        """Compute structured DB diff for a running environment instance.

        Returns:
            dict with keys: db_changes, answer, task_completed, task_id, instance_id.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._make_request(
                    endpoint="compute_db_diff",
                    instance_id=instance_id,
                )
                return response["data"]
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"compute_db_diff failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                    import time
                    time.sleep(2**(attempt))
                else:
                    logger.error(f"All {max_retries} attempts to compute_db_diff failed.")
                    raise

    def release_instance(self, instance_id: str) -> bool:









        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self._make_request(endpoint="release", instance_id=instance_id)
                return response["success"]
            except requests.exceptions.HTTPError as e:
                if "500 Server Error" in str(e):
                    if attempt < max_retries - 1:
                        logger.warning(f"AppWorld release_instance failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                        import time
                        time.sleep(2**(attempt))
                    else:
                        logger.error(f"All {max_retries} attempts to release AppWorld instance failed.")
                        return False
                else:
                    raise
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"release_instance failed (attempt {attempt + 1}), retrying in {2**(attempt)} seconds...")
                    import time
                    time.sleep(2**(attempt))
                else:
                    logger.error(f"All {max_retries} attempts to release instance failed.")
                    return False


def main():








    client = EnvClient()

    env_type = "appworld"
    task_ids = client.get_env_profile(env_type)
    print(f"Available tasks: {task_ids}")

    task_id = task_ids[0]
    init_response = client.create_instance(env_type, task_id)
    print("init state", init_response)
    
    instance_id = init_response["info"]["instance_id"]
    query = init_response["state"]
    print(f"Created instance {instance_id} with query: {query}")

    action = {"role": "assistant", "content": "print('hello appworld!!')"}
    result = client.step(instance_id, action)
    print(f"Step result: {result}")

    score = client.evaluate(instance_id)
    print(f"Evaluation score: {score}")

    success = client.release_instance(instance_id)
    print(f"Instance released: {success}")


if __name__ == "__main__":
    main()