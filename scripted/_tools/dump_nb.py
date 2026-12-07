import json, io, os, sys

nb_path = os.path.join(os.path.dirname(__file__), '..', '..', 'Double_Encoder_Unet.ipynb')
nb = json.load(io.open(nb_path, encoding='utf-8'))
out_dir = os.path.join(os.path.dirname(__file__), 'nb_cells')
os.makedirs(out_dir, exist_ok=True)

keys = ['PixelShuffle_ICNR', 'ResBlockNoNorm', 'EdgeResBlock', 'SqueezeExcitation',
        'def GN', 'GN =', 'class GN', 'GN=']

with io.open(os.path.join(out_dir, 'all_cells.py'), 'w', encoding='utf-8') as f:
    for i, c in enumerate(nb['cells']):
        s = ''.join(c['source'])
        f.write('# ===== CELL %d (%s) =====\n' % (i, c['cell_type']))
        f.write(s)
        f.write('\n')
        for k in keys:
            if k in s:
                print('CELL', i, c['cell_type'], 'contains', repr(k))
                print(s[:2500])
                print('-' * 60)
                break

print('wrote', os.path.join(out_dir, 'all_cells.py'))
