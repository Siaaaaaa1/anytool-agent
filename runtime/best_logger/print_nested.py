import rich, json, time
from rich.table import Table
from rich.text import Text
from rich.panel import Panel
from loguru import logger
from io import StringIO
from rich.console import Console
from functools import partial
from best_logger.register import register_logger, LoggerConfig
from best_logger.print_basic import print_dict, print_dictofdict, rich2text, _log_final_exe, _log_final_exe_nested
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Any, Union

class SeqItem(BaseModel):

    text: List[str] = Field([], description="List of text items")
    title: List[str] = Field([], description="List of title items")
    count: List[Union[str, int]] = Field([], description="List of counts corresponding to the text items")
    color: List[str] = Field([], description="List of colors corresponding to the text items")

class NestedJsonItem(BaseModel):
    content: Union[SeqItem, List[str]] = Field({}, description="Content of the data item, can be nested")
    model_config = ConfigDict(extra="allow")

def print_nested(
        nested_items: Dict[str, NestedJsonItem],
        main_content: str = "",
        header: str = "", mod: str = "",
        narrow: bool = False, attach: None = None
    ) -> None:

    nested_items = {k: v.model_dump() for k, v in nested_items.items()}
    color = "#337711"
    _log_final_exe_nested(nested_items, mod=mod, buf=main_content, color=color, header=header, attach=attach)
    return
