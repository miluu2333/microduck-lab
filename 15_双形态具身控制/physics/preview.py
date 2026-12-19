"""Save the two camera views for each form. Run only on a renderer-capable host."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import duck_env
from locomotion import Locomotion
from PIL import Image

if __name__ == '__main__':
    for form in ('walk','roll'):
        b = Locomotion(form)
        try:
            for _ in range(65):
                b.step(.15,0.,0.,0.,-.24)
            for view in ('head','follow'):
                img = b.render(view=view)
                Image.fromarray(img).save(HERE / f'{form}-{view}.png')
        finally:
            b.close()
