import logging
import sys

import colorama

from .generic import replace_prefix

ROOT_TAG = 'manga-translator'

class Formatter(logging.Formatter):
    def formatMessage(self, record: logging.LogRecord) -> str:
        if record.levelno >= logging.ERROR:
            self._style._fmt = f'{colorama.Fore.RED}%(levelname)s:{colorama.Fore.RESET} [%(name)s] %(message)s'
        elif record.levelno >= logging.WARN:
            self._style._fmt = f'{colorama.Fore.YELLOW}%(levelname)s:{colorama.Fore.RESET} [%(name)s] %(message)s'
        elif record.levelno == logging.DEBUG:
            self._style._fmt = '[%(name)s] %(message)s'
        else:
            self._style._fmt = '[%(name)s] %(message)s'
        result = super().formatMessage(record)
        # ✅ 每次格式化后强制刷新输出
        sys.stdout.flush()
        return result

class Filter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Try to filter out logs from imported modules
        if not (record.name.startswith(ROOT_TAG) or record.name.startswith('desktop-ui')):
            return False
        # Shorten the name
        record.name = replace_prefix(record.name, ROOT_TAG + '.', '')
        record.name = replace_prefix(record.name, 'desktop-ui.', '')
        return super().filter(record)

root = logging.getLogger(ROOT_TAG)
_initialized = False

def init_logging():
    global _initialized
    if _initialized:
        return
    _initialized = True
    
    # Leave the host's handlers intact (GUI, test capture, or a parent application).
    if not logging.root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(Formatter())
        handler.addFilter(Filter())
        logging.root.addHandler(handler)
    root.setLevel(logging.INFO)


def set_log_level(level):
    root.setLevel(level)
    # Do not change the host application's root level or its handlers.

def get_logger(name: str):
    return root.getChild(name)

file_handlers = {}

def add_file_logger(path: str):
    if path in file_handlers:
        return
    file_handlers[path] = logging.FileHandler(path, encoding='utf8')
    logging.root.addHandler(file_handlers[path])

def remove_file_logger(path: str):
    if path in file_handlers:
        logging.root.removeHandler(file_handlers[path])
        file_handlers[path].close()
        del file_handlers[path]
