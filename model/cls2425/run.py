"""Run one script of the earlier pipeline (tracking modules) unchanged under the ssac_env settings. python run.py <script path> [args...]"""
import sys, runpy
import ssac_env  # noqa: F401
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
