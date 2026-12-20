from sklearn import neighbors

import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import preprocess_input,ResNet50
from sklearn.neighbors import NearestNeighbors

feature_list = np.array(pickle.load(open('embedding_small.pkl', 'rb')))
filenames = pickle.load(open('filenames_small.pkl', 'rb'))

model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model.trainable = False

model = tensorflow.keras.Sequential([
    model,
    GlobalMaxPooling2D(),
])

st.title("Fashion Recommendation System")

def save_uploaded_file(uploaded_file):
    try:
        with open(os.path.join("upload", uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
        return 1
    except:
        return 0

def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = tensorflow.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)
    return normalized_result

def recommend(features, feature_list):
    neighbors = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean")
    neighbors.fit(feature_list)
    neighbors_distances, neighbors_indices = neighbors.kneighbors([features])
    return neighbors_indices



       

# File uploader for user to upload an image

uploaded_file = st.file_uploader("Choose an image...")
if uploaded_file is not None:
    if save_uploaded_file(uploaded_file):
        # Display the uploaded image
        display_image = Image.open(uploaded_file)
        st.image(display_image)

        # Extract features from the uploaded image
        features = feature_extraction(os.path.join("upload", uploaded_file.name), model)
        # st.text(features)

        # Get recommendations based on the extracted features
        recommended_indices = recommend(features, feature_list)

        # Display recommended images

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.image(Image.open(filenames[recommended_indices[0][0]]))
        with col2:
            st.image(Image.open(filenames[recommended_indices[0][1]]))
        with col3:
            st.image(Image.open(filenames[recommended_indices[0][2]]))
        with col4:
            st.image(Image.open(filenames[recommended_indices[0][3]]))
        with col5:
            st.image(Image.open(filenames[recommended_indices[0][4]]))
    else:
        st.header("Some error occurred while uploading the file.")
