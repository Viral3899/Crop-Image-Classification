# Crop-Image-Classification

An advanced deep learning project for classifying 30 different types of agricultural crops using state-of-the-art computer vision techniques.

## Model Enhancements

### Base Model: EfficientNetB4
- **Previous Model**: InceptionV3 (2015, 24M parameters)
- **Current Model**: EfficientNetB4 (2019, 19M parameters)
- **Benefits**:
  - Better accuracy with fewer parameters
  - More efficient training and inference
  - Superior feature extraction capabilities
  - Optimized for transfer learning

### Architecture Improvements

1. **Enhanced Head Architecture**:
   - GlobalAveragePooling2D (better than Flatten)
   - Two dense layers (1024 → 512) with BatchNormalization
   - Dropout layers (0.5 and 0.4) for regularization
   - L2 regularization (0.01) to prevent overfitting

2. **Advanced Optimizer**:
   - Replaced SGD with **Adam optimizer**
   - Better convergence and adaptive learning rates
   - Optimal hyperparameters (beta_1=0.9, beta_2=0.999)

3. **Label Smoothing**:
   - CategoricalCrossentropy with label_smoothing=0.1
   - Prevents overconfidence and improves generalization

4. **Multi-Metric Evaluation**:
   - Primary metric: Accuracy
   - Additional metric: Top-5 Accuracy

### Training Enhancements

1. **Advanced Callbacks**:
   - **EarlyStopping**: Stops training when validation loss plateaus (patience=5)
   - **ReduceLROnPlateau**: Reduces learning rate when stuck (factor=0.5, patience=3)
   - **ModelCheckpoint**: Saves best model based on validation accuracy
   - **TensorBoard**: Real-time training visualization

2. **Improved Data Augmentation**:
   - Rotation (40°)
   - Horizontal flip
   - Width/height shifts (20%)
   - Shear and zoom transformations (20%)
   - **Brightness variation** (0.8-1.2) - NEW
   - Fill mode optimization

3. **Optimized Hyperparameters**:
   - Input size: 380×380 (optimal for EfficientNetB4)
   - Learning rate: 0.001 (optimized for Adam)
   - Epochs: 30 (with early stopping)
   - Batch size: 16

## Dataset
- **Source**: Agricultural-crops dataset
- **Classes**: 30 different crop types
- **Split**: 80% training / 20% validation
- **Image Size**: 380×380×3

## Project Structure
```
Crop-Image-Classification/
├── src/Crop_Image_Classification/
│   ├── components/          # Core ML components
│   ├── pipeline/            # Training and prediction pipelines
│   ├── config/              # Configuration management
│   ├── entity/              # Data entities
│   └── utils/               # Utility functions
├── config/config.yaml       # Project configuration
├── params.yaml              # Model hyperparameters
├── main.py                  # Training pipeline
├── app.py                   # Flask web application
└── requirements.txt         # Dependencies
```

## Expected Performance Improvements
- **Previous Accuracy**: 81.97%
- **Expected Accuracy**: 88-92% (with EfficientNetB4 and enhancements)
- **Training Time**: Potentially faster due to fewer parameters
- **Model Size**: Smaller and more efficient

## Usage

### Training
```bash
python main.py
```

### Web Application
```bash
python app.py
```
Access the web interface at `http://localhost:7000`

## Key Features
- Transfer learning with pre-trained ImageNet weights
- Advanced regularization techniques
- Automated learning rate scheduling
- Real-time training monitoring with TensorBoard
- Flask-based web interface for easy predictions

## Technical Stack
- **Framework**: TensorFlow 2.10
- **Model**: EfficientNetB4
- **Web Framework**: Flask
- **ML Pipeline**: DVC
- **Visualization**: TensorBoard, Matplotlib, Seaborn