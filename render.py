import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, 'skills', 'style-flash', 'scripts')
sys.path.insert(0, SCRIPTS)
runpy.run_path(os.path.join(SCRIPTS, 'render.py'), run_name='__main__')
