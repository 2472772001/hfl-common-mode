# data for the theory-validation figure: stationary E||grad f||^2 of HFedAvg / MTGC / table form on the quadratic of
# check_theorem.py, (a) scaling the inter-edge spread, (b) scaling the intra-edge spread. Saves fig_quadratic.json.
import json
from quad_lib import avg
out = {'s_out': [0.5, 1, 2, 4, 8], 's_in': [0.25, 0.5, 1, 2], 'a': {}, 'b': {}}
for m in ('hfedavg', 'mtgc', 'table'):
    out['a'][m] = [float(avg(m, s_out=v)) for v in out['s_out']]
    out['b'][m] = [float(avg(m, s_in=v)) for v in out['s_in']]
    print(m, ['%.4g' % v for v in out['a'][m]], ['%.4g' % v for v in out['b'][m]], flush=True)
json.dump(out, open('fig_quadratic.json', 'w'), indent=1)
