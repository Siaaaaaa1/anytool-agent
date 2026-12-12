# -*- coding: utf-8 -*-

import argparse
import asyncio
from dataclasses import dataclass
import importlib
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

from typing import Any, Dict, List, Optional
import ray
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from .registry import Registry

BASE_DIR = Path(__file__).resolve().parent.parent

def ensure_env(name: str, rel_path: str) -> None:

    os.environ[name] = str(BASE_DIR / rel_path)

SERVER_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

ROOT_DIR = os.path.dirname(SERVER_DIR)

if SERVER_DIR not in sys.path:
    sys.path.insert(0, SERVER_DIR)

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".."),
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def import_and_register_env(env_name, env_file=None):

    try:
        if env_file is None:
            env_file = f"{env_name}_env"

        env_module_path = os.path.join(
            SERVER_DIR,
            "env_service/environments",
            env_name,
            f"{env_file}.py",
        )

        if not os.path.exists(env_module_path):
            raise FileNotFoundError(
                f"Environment file not found: {env_module_path}",
            )

        spec = importlib.util.spec_from_file_location(
            f"{env_name}_env",
            env_module_path,
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        envir_class = getattr(module, f"{env_name.capitalize()}Env")

        Registry.register(env_name)(envir_class)

        print(f"Successfully imported and registered {envir_class.__name__}")
        return envir_class
    except Exception as e:
        print(f"Error importing environment {env_name}: {e}")
        import traceback

        traceback.print_exc()
        return None

def ensure_env_registered(env_type: str) -> None:

    if env_type in Registry.list():
        return
    loaded = import_and_register_env(env_type)
    if loaded is None:
        raise RuntimeError(
            f"Environment {env_type!r} is not registered and failed to import "
            f"(see traceback above). Registered: {Registry.list()}",
        )
    print(f"[env_service] Lazy-registered environment: {env_type}")

class ServiceRequest(BaseModel):

    env_type: Optional[str] = "appworld"
    task_id: Optional[str] = None
    instance_id: Optional[str] = None
    messages: Dict[str, Any] = {}
    params: Dict[str, Any] = {}

class EnvService:

    def __init__(self):

        if not ray.is_initialized():
            worker_env = {
                key: os.environ[key] for key in ("APPWORLD_ROOT", "PYTHONPATH") if os.environ.get(key)
            }
            ray.init(address="local", include_dashboard=False, runtime_env={"env_vars": worker_env})
        self.env_actors = {}
        self.remote_env = {}
        self.last_access_time = {}
        self.cleanup_interval = 300
        self.max_idle_time = 3600

    async def cleanup_inactive_instances(self):

        current_time = datetime.now()
        instances_to_release = []
        for instance_id, last_access in self.last_access_time.items():
            if (current_time - last_access) > timedelta(
                seconds=self.max_idle_time,
            ):
                instances_to_release.append(instance_id)

        for instance_id in instances_to_release:
            await self.release_instance(instance_id)
            print(f"Released inactive instance: {instance_id}")

    def update_access_time(self, instance_id):

        self.last_access_time[instance_id] = datetime.now()

    def get_remote_env_cls(self, env_type: str):

        if env_type in self.remote_env:
            return self.remote_env[env_type]

        @ray.remote
        class RemoteEnv:

            def __init__(self, task_id, instance_id, params):

                server_dir = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", ".."),
                )
                if server_dir not in sys.path:
                    sys.path.insert(0, server_dir)

                try:
                    module = importlib.import_module(
                        f"env_service.environments.{env_type}."
                        f"{env_type}_env",
                    )
                    envir_class = getattr(
                        module,
                        f"{env_type.capitalize()}Env",
                    )
                    self.env = envir_class(task_id, instance_id, params)
                except ImportError as e:
                    print(f"Error importing {env_type}_env: {e}")
                    raise

            def get_init_state(self, params):

                return self.env.get_init_state(params)

            def step(self, action, params):

                return self.env.step(action, params)

            def evaluate(self, messages, params):

                return self.env.evaluate(messages, params)

            def get_info(self, messages, params):

                return self.env.get_info(messages, params)

            def fetch_db_data(self, app_tables):

                return self.env.fetch_db_data(app_tables)

            def compute_db_diff(self):

                return self.env.compute_db_diff()

            def close(self):

                return self.env.close()

        self.remote_env[env_type] = RemoteEnv
        return RemoteEnv

    async def get_env_profile(
        self,
        env_type: str,
        split: str = "train",
        params: Dict = None,
    ) -> List[str]:

        ensure_env_registered(env_type)
        env_cls = Registry.get(env_type)
        return env_cls.get_query_list(split)

    async def get_info(
        self,
        instance_id: str,
        messages: Dict = None,
        params: Dict = None,
    ) -> float:

        self.update_access_time(instance_id)
        try:
            if instance_id not in self.env_actors:
                raise ValueError(f"Instance {instance_id} not found!")
            result = await asyncio.wait_for(self.env_actors[instance_id].get_info.remote(
                messages,
                params,
            ), timeout=30.0)
            return result
        except asyncio.TimeoutError:
            print(f"Timeout in get_info operation for instance {instance_id}")
            stuck_actor = self.env_actors.pop(instance_id, None)
            if stuck_actor is not None:
                try:
                    ray.kill(stuck_actor, no_restart=True)
                except Exception:
                    pass
            self.last_access_time.pop(instance_id, None)
            raise Exception(f"Timeout in get_info operation for instance {instance_id}")
        except Exception as e:
            print(f"Error in get_info: {str(e)}")
            raise

    async def create_instance(
        self,
        env_type: str,
        task_id: str,
        instance_id: Optional[str] = None,
        params: Dict = None,
    ) -> str:

        try:
            if instance_id is None:
                instance_id = f"exp_{int(time.time())}_{uuid.uuid4().hex[:8]}"

            env_remote_cls = self.get_remote_env_cls(env_type)

            print(
                f"Creating instance with env_type: {env_type}, "
                f"task_id: {task_id}, "
                f"instance_id: {instance_id}",
            )

            env_actor = env_remote_cls.remote(task_id, instance_id, params)

            self.env_actors[instance_id] = env_actor
            try:
                init_state = await env_actor.get_init_state.remote(params)
            except Exception:
                ray.kill(env_actor)
                del self.env_actors[instance_id]
                raise

            self.update_access_time(instance_id)

            return init_state

        except Exception as e:
            print(f"Error in create_instance: {str(e)}")
            print(f"Current working directory: {os.getcwd()}")
            print(f"PYTHONPATH: {os.environ.get('PYTHONPATH', '')}")
            print(f"sys.path: {sys.path}")
            import traceback

            traceback.print_exc()
            raise

    async def step(
        self,
        instance_id: str,
        action: Dict,
        params: Dict = None,
    ) -> dict:

        self.update_access_time(instance_id)
        try:
            if instance_id not in self.env_actors:
                raise ValueError(f"Instance {instance_id} not found!")
            data = await asyncio.wait_for(self.env_actors[instance_id].step.remote(
                action,
                params,
            ), timeout=600.0)
            return data

        except asyncio.TimeoutError:
            print(f"Timeout in step operation for instance {instance_id}")
            stuck_actor = self.env_actors.pop(instance_id, None)
            if stuck_actor is not None:
                try:
                    ray.kill(stuck_actor, no_restart=True)
                except Exception:
                    pass
            self.last_access_time.pop(instance_id, None)
            raise Exception(f"Timeout in step operation for instance {instance_id}")
        except Exception as e:
            print(f"Error in step: {str(e)}")
            raise

    async def evaluate(
        self,
        instance_id: str,
        messages: Dict = None,
        params: Dict = None,
    ) -> float:

        self.update_access_time(instance_id)

        try:
            if instance_id not in self.env_actors:
                raise ValueError(f"Instance {instance_id} not found!")
            result = await asyncio.wait_for(self.env_actors[instance_id].evaluate.remote(
                messages,
                params,
            ), timeout=120.0)
            return result
        except asyncio.TimeoutError:
            print(f"Timeout in evaluate operation for instance {instance_id}")
            stuck_actor = self.env_actors.pop(instance_id, None)
            if stuck_actor is not None:
                try:
                    ray.kill(stuck_actor, no_restart=True)
                except Exception:
                    pass
            self.last_access_time.pop(instance_id, None)
            raise Exception(f"Timeout in evaluate operation for instance {instance_id}")
        except Exception as e:
            print(f"Error in evaluate: {str(e)}")
            raise

    async def compute_db_diff(
        self,
        instance_id: str,
    ) -> dict:

        self.update_access_time(instance_id)
        try:
            if instance_id not in self.env_actors:
                raise ValueError(f"Instance {instance_id} not found!")
            result = await asyncio.wait_for(
                self.env_actors[instance_id].compute_db_diff.remote(),
                timeout=120.0,
            )
            return result
        except asyncio.TimeoutError:
            print(f"Timeout in compute_db_diff for instance {instance_id}")
            stuck_actor = self.env_actors.pop(instance_id, None)
            if stuck_actor is not None:
                try:
                    ray.kill(stuck_actor, no_restart=True)
                except Exception:
                    pass
            self.last_access_time.pop(instance_id, None)
            raise Exception(f"Timeout in compute_db_diff for instance {instance_id}")
        except Exception as e:
            print(f"Error in compute_db_diff: {str(e)}")
            raise

    async def fetch_db_data(
        self,
        sandbox_id: str,
        app_tables: Dict[str, list],
        env_type: str = "appworld",
    ) -> dict:

        import time as _time
        instance_id = f"_fetch_db_{sandbox_id}_{int(_time.time()*1000)}"
        try:
            env_remote_cls = self.get_remote_env_cls(env_type)
            env_actor = env_remote_cls.remote(sandbox_id, instance_id, {})

            await asyncio.wait_for(env_actor.get_init_state.remote({}), timeout=120.0)

            result = await asyncio.wait_for(
                env_actor.fetch_db_data.remote(app_tables),
                timeout=120.0,
            )
            return result or {}
        except Exception as e:
            print(f"[fetch_db_data] Error for sandbox={sandbox_id}: {e}")
            return {}
        finally:
            try:
                await env_actor.close.remote()
                ray.kill(env_actor, no_restart=True)
            except Exception:
                pass

    async def release_instance(self, instance_id: str) -> bool:

        if instance_id not in self.env_actors:
            return False
        env_actor = self.env_actors[instance_id]
        try:
            await env_actor.close.remote()
        except Exception:
            pass
        try:
            ray.kill(env_actor)
        except Exception:
            pass
        del self.env_actors[instance_id]
        self.last_access_time.pop(instance_id, None)
        return True

@asynccontextmanager
async def lifespan(app: FastAPI):

    cleanup_task = asyncio.create_task(cleanup_loop())

    yield

    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass

async def cleanup_loop():

    while True:
        await asyncio.sleep(env_service.cleanup_interval)
        await env_service.cleanup_inactive_instances()

app = FastAPI(lifespan=lifespan)
env_service = EnvService()

@app.get(
    "/healthz",
    summary="Check the health of the API",
)
async def healthz():

    return Response(content="OK", status_code=200)

@app.post("/get_env_profile")
async def handle_env_profile(request: ServiceRequest):

    try:
        if request.env_type is None:
            raise ValueError("env_type is required")

        split = request.params.get("split", "train")

        task_ids = await env_service.get_env_profile(
            env_type=request.env_type,
            split=split,
            params=request.params,
        )
        return {"success": True, "data": task_ids}
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/create")
async def handle_create(request: ServiceRequest):

    try:
        if not request.env_type:
            raise ValueError("env_type is required")
        if not request.task_id:
            raise ValueError("task_id is required")

        instance_id = request.instance_id

        init_state = await env_service.create_instance(
            env_type=request.env_type,
            task_id=request.task_id,
            instance_id=instance_id,
            params=request.params,
        )
        return {"success": True, "data": init_state}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/step")
async def handle_step(request: ServiceRequest):

    try:
        if not request.instance_id:
            raise ValueError("instance_id is required")

        result = await env_service.step(
            instance_id=request.instance_id,
            action=request.messages,
            params=request.params,
        )
        return {"success": True, "data": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/evaluate")
async def handle_evaluate(request: ServiceRequest):

    try:
        if not request.instance_id:
            raise ValueError("instance_id is required")

        score = await env_service.evaluate(
            instance_id=request.instance_id,
            messages=request.messages,
            params=request.params,
        )
        return {"success": True, "data": score}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/compute_db_diff")
async def handle_compute_db_diff(request: ServiceRequest):

    try:
        if not request.instance_id:
            raise ValueError("instance_id is required")
        result = await env_service.compute_db_diff(
            instance_id=request.instance_id,
        )
        return {"success": True, "data": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/get_info")
async def handle_get_info(request: ServiceRequest):

    try:
        if not request.instance_id:
            raise ValueError("instance_id is required")

        env_info = await env_service.get_info(
            instance_id=request.instance_id,
            messages=request.messages,
            params=request.params,
        )
        return {"success": True, "data": env_info}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/fetch_db_data")
async def handle_fetch_db_data(request: Request):

    try:
        body = await request.json()
        sandbox_id = body.get("sandbox_id", "")
        app_tables = body.get("app_tables", {})
        if not sandbox_id or not app_tables or not any(app_tables.values()):
            return {"success": False, "data": {}}

        data = await env_service.fetch_db_data(sandbox_id, app_tables)
        return {"success": bool(data), "data": data}
    except Exception as e:
        import traceback
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

@app.post("/release")
async def handle_release(request: ServiceRequest):

    try:
        if not request.instance_id:
            raise ValueError("instance_id is required")

        success = await env_service.release_instance(request.instance_id)
        return {"success": success, "data": None}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        import traceback

        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        raise HTTPException(status_code=500, detail=tb) from e

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the environment service")
    parser.add_argument(
        "--env",
        type=str,
        default="appworld",
        help="Environment to use",
    )
    parser.add_argument(
        "--env_file_name",
        type=str,
        default=None,
        help="Detailed Environment name, default to the env name",
    )

    parser.add_argument(
        "--portal",
        type=str,
        default="0.0.0.0",
        help="IP address to bind the server to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on",
    )
    parser.add_argument(
        "--debug",
        type=bool,
        default=False,
        help="debug mode or not",
    )
    args = parser.parse_args()

    env_class = import_and_register_env(args.env, args.env_file_name)
    if env_class is None:
        print(f"Failed to import and register environment {args.env}")
        sys.exit(1)

    print(f"Starting server on {args.portal}:{args.port}")

    if args.debug:
        uvicorn.run(app, host=args.portal, port=args.port)
    else:
        uvicorn.run(app, host=args.portal, port=args.port,log_level="error" )
