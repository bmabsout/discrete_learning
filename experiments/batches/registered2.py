"""The second registered list: python registered2.py > registered2.txt. 7 tasks x data 186-193 (seed = data) x 4 methods at about 2000 curves.
C: predict_rule.py, frozen, with the arguments it had on 146-149. zones and D: as on 146-149. told: true regions given, C's own learner (strange_blocks.py)."""
for data in range(186, 194):
    for task in ('one', 'border', 'three', 'aba', 'detail', 'strange', 'random'):
        c = f'learn --task {task} --data {data} --seed {data} --examples 2000 --gates 1024 --pick 8'
        print(f'timed.py strange_predict.py {c} --each 40 --rivals 4 --same 1 --steps 2330')
        print(f'timed.py strange.py known {c} --method zones --price .1 --steps 3310')
        print(f'timed.py strange_judge.py {c} --each 160 --runs 4 --gates-asked 64 --sure 3 --steps 2000')
        print(f'timed.py strange_blocks.py {c} --method told --each 40 --rivals 4 --same 1 --steps 2680')
