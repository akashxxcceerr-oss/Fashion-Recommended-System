import os
from PIL import Image

folder = 'images_small'
for f in os.listdir(folder):
    p = os.path.join(folder, f)
    img = Image.open(p).convert('RGB')
    img.thumbnail((300, 300))
    img.save(p, quality=85, optimize=True)
print("done")