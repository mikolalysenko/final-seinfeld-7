"""Install the four postal creatures and the three duplicate Bizarro slots."""
from pathlib import Path

from fs7 import battlemodel, config, templates
from fs7.disc import Disc
from creatures import RECIPES

BATTLE = config.MOD / 'models/battle'
BOSSES = ('bizarro-newman', 'bizarro-newman-2', 'bizarro-newman-3', 'safer-newman')


def install():
    disc = Disc.open(config.base_bin(1))
    try:
        for recipe in BOSSES:
            kit = RECIPES[recipe]()
            name = kit.target.name
            path = BATTLE / name / (name + '.glb')
            info = kit.write(path, {'recipe': 'mod/graphics/source/kit/newman_bosses.py',
                                    'subject': recipe, 'source': 'Authored postal creature on the native battle rig'})
            print(name, info['triangles'], 'triangles')
            if recipe == 'safer-newman':
                continue
            copy = 'ENEMY' + str(int(name[5:]) + 3)
            if battlemodel.load(disc, name).sections != battlemodel.load(disc, copy).sections:
                raise ValueError(f'{copy} differs from {name}; fit it on its own rig')
            doc, blob = templates._read_glb(path)
            doc['extras']['fs7']['model'] = copy
            dest = BATTLE / copy
            dest.mkdir(exist_ok=True)
            templates._write_glb(dest / (copy + '.glb'), doc, blob)
            print(copy, 'matches', name)
    finally:
        disc.close()


if __name__ == '__main__':
    install()
