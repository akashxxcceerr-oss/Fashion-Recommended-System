import pickle, shutil, os
import numpy as np

feature_list = np.array(pickle.load(open('embedding.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

N = 2000  # raise or lower to keep images_small under ~100 MB
np.random.seed(42)
idx = np.random.choice(len(filenames), N, replace=False)

os.makedirs('images_small', exist_ok=True)
new_files, keep = [], []
for i in idx:
    src = filenames[i]
    if not os.path.exists(src):
        continue
    dst = os.path.join('images_small', os.path.basename(src))
    shutil.copy(src, dst)
    new_files.append('images_small/' + os.path.basename(src))  # forward slashes
    keep.append(i)

pickle.dump(feature_list[keep], open('embedding_small.pkl', 'wb'))
pickle.dump(new_files, open('filenames_small.pkl', 'wb'))
print(len(new_files), "images saved")