import json, io, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.join(here, '..', '..')

rev = sys.argv[1] if len(sys.argv) > 1 else 'a15ec8d4ea763b23cf362d56f54dcc5dccba2a4d'
out = os.path.join(here, 'nb_old_%s.py' % rev[:8])

raw = subprocess.check_output(['git', '--no-pager', '-C', repo, 'show',
                               '%s:Double_Encoder_Unet.ipynb' % rev])
nb = json.loads(raw.decode('utf-8'))
with io.open(out, 'w', encoding='utf-8') as f:
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        f.write('# ===== CELL %d (%s) =====\n' % (i, c['cell_type']))
        f.write(s)
        f.write('\n')
print('wrote', out, 'cells', len(nb['cells']))
