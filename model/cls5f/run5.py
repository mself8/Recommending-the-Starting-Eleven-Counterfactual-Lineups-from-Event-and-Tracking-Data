"""Run one script in the 5-fold environment. python run5.py <script path> [args...]"""
import sys
import env5
env5.run_script(sys.argv[1], sys.argv[2:])
