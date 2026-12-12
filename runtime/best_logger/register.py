from loguru import logger
from functools import partial
import shutil
import time
import atexit
import os

def singleton(cls):
    _instance = {}
    def _singleton(*args, **kwargs):
        if cls not in _instance:
            _instance[cls] = cls(*args, **kwargs)
        return _instance[cls]
    return _singleton

class LoggerConfig(object):
    registered_mods = []
    register_kwargs = {}
    handler_cnt = -1

def change_base_log_path(base_log_path):
    LoggerConfig.register_kwargs['auto_clean_mods'] = []
    LoggerConfig.register_kwargs['base_log_path'] = base_log_path
    register_logger(**LoggerConfig.register_kwargs)
    return

def install_lock_file():

    base_log_path = LoggerConfig.register_kwargs['base_log_path']
    if not os.path.exists(base_log_path):
        os.makedirs(base_log_path, exist_ok=True)
    lock_file_path = os.path.join(base_log_path, ".logger_lock")
    if os.path.exists(lock_file_path):
        with open(lock_file_path, "r") as f:
            pid = f.read().strip()
        if pid and int(pid) != os.getpid():

            try:
                os.kill(int(pid), 0)
            except OSError:

                os.remove(lock_file_path)
                print('removing outdated lock')
            else:
                this_pid = os.getpid()
                if base_log_path.endswith("/"):
                    base_log_path = base_log_path[:-1]
                base_log_path = base_log_path + f"_{this_pid}"
                print(f"Logger is already running with PID {pid}. Using a new directory: {base_log_path} for `base_log_path`.")

        if pid and int(pid) == os.getpid():
            print('updating logger running inside same process')
    with open(lock_file_path, "w+") as f:
        f.write(str(os.getpid()))
    return base_log_path

def uninstall_lock_file():
    if 'base_log_path' in LoggerConfig.register_kwargs:
        lock_file_path = os.path.join(LoggerConfig.register_kwargs['base_log_path'], ".logger_lock")
        if os.path.exists(lock_file_path):
            os.remove(lock_file_path)
    return

atexit.register(uninstall_lock_file)

def register_logger(mods=[], non_console_mods=[], base_log_path="logs", auto_clean_mods=[], debug=False):

    import sys

    registered_before = True if LoggerConfig.registered_mods else False
    LoggerConfig.register_kwargs['auto_clean_mods'] = []
    LoggerConfig.register_kwargs = {
        "mods": mods,
        "non_console_mods": non_console_mods,
        "base_log_path": base_log_path,
        "auto_clean_mods": auto_clean_mods,
        "debug": debug,
    }
    base_log_path = install_lock_file()
    def is_not_non_console_mod(record):
        extra_keys = list(record["extra"].keys())
        if not extra_keys:

            return True
        if extra_keys[0].endswith("_json"):

            return False
        if extra_keys[0] not in non_console_mods:

            return True
        return False

    logger.remove()

    logger.add(sys.stderr, colorize=True, enqueue=False, filter=is_not_non_console_mod)

    best_logger_web_service_url = os.environ.get("BEST_LOGGER_WEB_SERVICE_URL", None)
    if not registered_before:
        logger.warning(f"\n********************************\n"
                    f"Run following command (in another console) to serve logs with web viewer:\n\t`beast_logger_install`"
                    f"\n********************************\n"
        )
    if best_logger_web_service_url:
        if not best_logger_web_service_url.startswith("http"):
            raise ValueError("BEST_LOGGER_WEB_SERVICE_URL must start with http or https")
        if not best_logger_web_service_url.endswith("/"):
            best_logger_web_service_url += "/"
        abs_path = os.path.abspath(base_log_path)
        logger.warning(
            f"\n********************************\n"
            f"Log will be served at:\n\t{best_logger_web_service_url}?path={abs_path}"
            f"\n********************************\n"
        )
        time.sleep(2)
    else:
        abs_path = os.path.abspath(base_log_path)
        logger.warning(
            f"\n********************************\n"
            f"Note: If you run `beast_logger_install` in another console, you can open and view logs at url:\n\thttp://localhost:8181/?path={abs_path}"
            f"\n********************************\n"
        )
        time.sleep(2)

    regular_log_path = os.path.join(base_log_path, "regular", "regular.log")
    logger.add(regular_log_path, rotation="50 MB", enqueue=True, filter=is_not_non_console_mod)
    for mod in (mods + non_console_mods):
        def debug(record, mod):
            return record["extra"].get(mod) == True

        if mod in auto_clean_mods:

            if os.path.exists(os.path.join(base_log_path, mod)):

                shutil.rmtree(os.path.join(base_log_path, mod))

        log_path = os.path.join(base_log_path, mod, f"{mod}.log")
        logger.add(log_path, rotation="50 MB", enqueue=True, filter=partial(debug, mod=mod))

        json_log_path = os.path.join(base_log_path, mod, f"{mod}.json.log")
        logger.add(json_log_path, rotation="50 MB", enqueue=True, filter=partial(debug, mod=mod+"_json"))
        LoggerConfig.registered_mods += [mod]
        LoggerConfig.registered_mods += [mod+"_json"]
    LoggerConfig.handler_cnt = len(logger._core.handlers)
    return
