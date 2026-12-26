"""The registered list: python registered.py > registered.txt. 7 tasks x data 146-149 (seed = data) x 6 methods. D: judge_rule.py (primary),
C: predict_rule.py (reported only). Steps of the others from their processor time beside D on the same tuning cells, fixed before any fresh run."""
for data in (146, 147, 148, 149):
    for task in ('one', 'border', 'three', 'aba', 'detail', 'strange', 'random'):
        c = f'learn --task {task} --data {data} --seed {data} --examples 2000 --gates 1024 --pick 8'
        print(f'timed.py strange_judge.py {c} --each 160 --runs 4 --gates-asked 64 --sure 3 --steps 2000')
        print(f'timed.py strange_predict.py {c} --each 40 --rivals 4 --same 1 --steps 2330')
        for m, steps in (('fixed', 3860), ('told --price .1', 4490), ('zones --price .1', 3310), ('learned --price .3', 3490)):
            print(f'timed.py strange.py known {c} --method {m} --steps {steps}')
