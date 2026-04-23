import sys
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
from test.gemma import config
from test.gemma import model as gemma
print("test.gemma import OK")
