import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. SETUP DATA GENERATORS
# This automatically loads images from your folders
base_dir = './data/'  # <--- CHANGE THIS PATH

# Rescale pixel values from 0-255 to 0-1 (Standard for AI)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# Load Training Data (80%)
train_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(150, 150), # Resize all images to 150x150
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Load Validation Data (20%)
val_generator = datagen.flow_from_directory(
    base_dir,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 2. BUILD THE MODEL (CNN)
model = models.Sequential([
    # First Convolution (Detects edges/colors)
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    layers.MaxPooling2D((2, 2)), # Reduces size
    
    # Second Convolution
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Third Convolution
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Flatten results into a 1D vector
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    
    # Output Layer (4 neurons for: cloudy, desert, green_area, water)
    layers.Dense(4, activation='softmax') 
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 3. TRAIN THE MODEL
print("Starting training... this might take 5-10 minutes on a laptop.")
history = model.fit(
    train_generator,
    epochs=10,  # Run through the data 10 times
    validation_data=val_generator
)

# 4. SAVE THE BRAIN
model.save('aravalli_protector_model.h5')
print("Model saved! You can now use this to detect degradation.")