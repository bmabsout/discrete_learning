"""Runs a program and prints the processor time it took, compiling and loading included: python timed.py program.py ..."""
import runpy
import sys
import time

sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
print(f'processor {time.process_time():.0f} s in all')
