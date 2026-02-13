import os
import cv2
import numpy as np
import tensorflow as tf
import argparse
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Drone command mapping based on your gestures
gesture_mapping = {
    0: "cross - Landing",
    1: "fist - Move Forward", 
    2: "none - No Command",
    3: "palm - Hover",
    4: "thumbsdown - Move Down",
    5: "thumbsup - Move Up"
}

print("="*50)
print("DRONE GESTURE CONTROL - CNN TRAINING")
print("="*50)
print("\nGesture Commands:")
for idx, command in gesture_mapping.items():
    print(f"  {idx}: {command}")
print("="*50)

def load_dataset_from_folders(base_path):
    """
    Load images from folder structure where each gesture has its own folder
    Expected structure:
    base_path/
        _cross/
        _fist/
        _none/
        _palm/
        _thumbsdown/
        _thumbsup/
    """
    images = []
    labels = []
    
    # Mapping folder names to label indices
    folder_to_label = {
        "_cross": 0,
        "_fist": 1,
        "_none": 2,
        "_palm": 3,
        "_thumbsdown": 4,
        "_thumbsup": 5
    }
    
    print("\nLoading dataset...")
    for folder_name, label in folder_to_label.items():
        folder_path = os.path.join(base_path, folder_name)
        
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_name} not found at {folder_path}")
            continue
            
        image_count = 0
        for file in os.listdir(folder_path):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                img_path = os.path.join(folder_path, file)
                try:
                    # Read and preprocess image
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"Warning: Could not read {img_path}")
                        continue
                    
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Resize to 128x128 and normalize
                    img = cv2.resize(img, (128, 128))
                    img = img.astype('float32') / 255.0
                    
                    images.append(img)
                    labels.append(label)
                    image_count += 1
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        print(f"  {folder_name}: Loaded {image_count} images")
    
    if len(images) == 0:
        raise ValueError("No images were loaded! Please check your dataset path.")
    
    print(f"\nTotal images loaded: {len(images)}")
    return np.array(images), np.array(labels)

def build_improved_cnn(input_shape, num_classes):
    """
    Build an improved CNN model with batch normalization and better architecture
    """
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Fully Connected Layers
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    # Default dataset path is the script directory; allow override via CLI
    script_dir = os.path.abspath(os.path.dirname(__file__))
    parser = argparse.ArgumentParser(description='Train drone gesture CNN')
    parser.add_argument('--dataset', '-d', default=script_dir, help='Path to dataset root folder')
    parser.add_argument('--best_model', default='best_drone_gesture_model.h5', help='Filename to save best model')
    parser.add_argument('--final_model', default='drone_gesture_model_final.h5', help='Filename to save final model')
    args = parser.parse_args()

    dataset_path = args.dataset
    print(f"\nDataset Path: {dataset_path}")
    
    # Load dataset
    try:
        images, labels = load_dataset_from_folders(dataset_path)
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        print("\nPlease update the 'dataset_path' variable in the code to match your folder location.")
        return
    
    # Convert labels to categorical (one-hot encoding)
    num_classes = len(gesture_mapping)
    labels_categorical = tf.keras.utils.to_categorical(labels, num_classes=num_classes)
    
    # Print class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(labels, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  {gesture_mapping[label]}: {count} images")
    
    # Split data into train and test (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels_categorical, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nTraining set: {len(X_train)} images")
    print(f"Testing set: {len(X_test)} images")
    
    # Data Augmentation for better generalization
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Build model
    print("\nBuilding CNN model...")
    model = build_improved_cnn((128, 128, 3), num_classes)
    model.summary()
    
    # Callbacks for training
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=30,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            args.best_model,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train model
    print("\nTraining model...")
    print("This may take several minutes...")
    
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        epochs=100,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Save final model
    model.save(args.final_model)
    print(f"\nModel saved as '{args.final_model}'")
    print(f"Best model saved as '{args.best_model}'")
    
    # Display training history
    print("\nTraining History:")
    print(f"  Final Training Accuracy: {history.history['accuracy'][-1]*100:.2f}%")
    print(f"  Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
    
    return model, history

if __name__ == "__main__":
    model, history = main()