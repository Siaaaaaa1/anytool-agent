# Modified for this distribution: reduced documentation and English text.
# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from verl.utils.import_utils import load_class_from_fqn

class CheckpointCallback:

    def __init__(self, config=None):

        self.config = config

    def on_save(self, trainer, global_step: int, checkpoint_dir: str, async_save: bool = False, **kwargs) -> None:
        pass

def build_checkpoint_callback(config) -> CheckpointCallback:

    fqn = config.trainer.get("checkpoint_callback_class", None)
    if not fqn:
        return CheckpointCallback(config=config)
    callback_cls = load_class_from_fqn(fqn, "CheckpointCallback")
    return callback_cls(config=config)
