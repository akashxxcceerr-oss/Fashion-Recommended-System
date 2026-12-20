import pickle
import tensorflow
import numpy as np
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import preprocess_input,ResNet50
from sklearn.neighbors import NearestNeighbors
import cv2

feature_list = np.array(pickle.load(open('embedding.pkl', 'rb')))
filenames = pickle.load(open('filenames.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = tensorflow.keras.Sequential([
    model,
    GlobalMaxPooling2D(),
])

img = image.load_img('samples/white-casual-shoes-for-men.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
expanded_img_array = tensorflow.expand_dims(img_array, axis=0)
preprocessed_img = preprocess_input(expanded_img_array)
result = model.predict(preprocessed_img).flatten()
normalized_result = result / norm(result)

neighbors = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
neighbors.fit(feature_list)

neighbors_distances, neighbors_indices = neighbors.kneighbors([normalized_result])


print("Nearest Neighbors Indices:", neighbors_indices)


for filename in neighbors_indices[0]:
    img = cv2.imread(filenames[filename])
    cv2.imwrite(f'output_{filename}.jpg', img)
