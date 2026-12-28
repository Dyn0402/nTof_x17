import runpy,rsolve
n='0515_071218591'; g=runpy.run_path(f'clicks/{n}.py')
print('without disc, without column'); rsolve.run(n,g['pts'],[],g['c0'],g['look'],circ=[c for c in g['circ'] if 'joint' in c[6]],vert=g['vert'],sf=.005)
