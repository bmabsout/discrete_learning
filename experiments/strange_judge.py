"""predict_rule.py on the tasks of strange.py, with the same line of arguments: python strange_predict.py learn --task strange ..."""
import argparse
import sys

import strange  # its rule and regions take the place of those of known_structure.py
import judge_rule as predict_rule

i = sys.argv.index('--task') + 1
task, sys.argv[i], parse = sys.argv[i], 'border', argparse.ArgumentParser.parse_args


def with_task(self, *x):
    a = parse(self, *x)
    a.task = task
    return a


argparse.ArgumentParser.parse_args = with_task
source = open(predict_rule.__file__).read().split("if __name__ == '__main__':\n")[1]
exec(compile('if True:\n' + source, predict_rule.__file__, 'exec'), predict_rule.__dict__)
