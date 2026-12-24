# Tomato Leaf Disease Classification Using CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Knocller/tomato-leaf-disease-classification/blob/main/Tomato_Leaf_Disease_Classification_CNN.ipynb)

## Project Overview

This project uses Convolutional Neural Networks (CNNs) and Computer Vision to classify tomato leaf images into different disease categories and healthy leaves.

The model was trained using the PlantVillage Tomato Leaf Dataset to explore how deep learning can assist in identifying plant diseases through image classification.

The project covers exploratory data analysis, image preprocessing, data augmentation, CNN development, model training, performance evaluation, and visualization.

## Problem Statement

Tomato plants are affected by various diseases that can reduce agricultural productivity and crop quality.

Identifying these diseases through visual inspection can be challenging because several conditions share similar visual characteristics.

This project explores the application of deep learning to automatically classify tomato leaf images into different categories.

## Project Objectives

- Analyze the distribution of tomato leaf images.
- Explore visual differences between disease categories.
- Prepare and preprocess image data.
- Apply data augmentation to improve generalization.
- Develop a CNN-based image classification model.
- Evaluate model performance using multiple classification metrics.
- Analyze prediction confidence and classification errors.
- Visualize results through a consolidated performance dashboard.

## Dataset

- **Dataset:** PlantVillage Tomato Leaf Dataset
- **Source:** [Kaggle](https://www.kaggle.com/datasets/charuchaudhry/plantvillage-tomato-leaf-dataset)
- **Total Images:** 14,529
- **Number of Classes:** 10
- **Image Dimensions After Preprocessing:** 128 × 128 pixels
- **Image Channels:** RGB
- **Classification Type:** Multiclass Image Classification

### Classification Categories

1. Bacterial Spot
2. Early Blight
3. Late Blight
4. Leaf Mold
5. Septoria Leaf Spot
6. Two-Spotted Spider Mite
7. Target Spot
8. Tomato Yellow Leaf Curl Virus
9. Tomato Mosaic Virus
10. Healthy

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | CNN development and training |
| NumPy | Numerical computation |
| Pandas | Data analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data splitting and model evaluation |
| Pillow | Image processing |
| KaggleHub | Dataset downloading |
| Google Colab | Development and training environment |

## Project Workflow

1. Dataset downloading and exploration
2. Dataset folder verification
3. Sample image visualization
4. Class distribution analysis
5. Healthy and affected leaf comparison
6. Image brightness analysis
7. Training, validation, and testing data preparation
8. Image resizing and normalization
9. Data augmentation
10. CNN architecture development
11. Model training and validation
12. Performance evaluation
13. Confusion matrix analysis
14. Prediction confidence analysis
15. Model saving and loading
16. Final performance dashboard

## Data Preparation

The dataset was divided using stratified sampling to preserve the distribution of disease categories across the different subsets.

| Dataset | Percentage |
|---------|------------|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

### Image Preprocessing

- Resized images to 128 × 128 pixels.
- Converted images to RGB format.
- Normalized pixel values between 0 and 1.
- Encoded disease categories into numerical labels.
- Created TensorFlow data pipelines.
- Applied batching and prefetching.

## Data Augmentation

Data augmentation was applied to the training dataset to introduce image variations and help reduce overfitting.

The following techniques were implemented:

- Random horizontal flipping
- Random vertical flipping
- Random rotation
- Random zoom

## CNN Model Architecture

A custom Convolutional Neural Network was developed using TensorFlow and Keras.

| Layer | Configuration |
|-------|---------------|
| Input Layer | 128 × 128 × 3 |
| Convolutional Layer 1 | 32 filters, 3 × 3, ReLU |
| Max Pooling | 2 × 2 |
| Convolutional Layer 2 | 64 filters, 3 × 3, ReLU |
| Max Pooling | 2 × 2 |
| Convolutional Layer 3 | 128 filters, 3 × 3, ReLU |
| Max Pooling | 2 × 2 |
| Flatten | Feature vector conversion |
| Dense Layer | 128 neurons, ReLU |
| Dropout | 40% |
| Output Layer | 10 neurons, Softmax |

## Model Training Configuration

| Parameter | Configuration |
|-----------|---------------|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 20 |
| Early Stopping | Enabled |
| Early Stopping Patience | 4 epochs |
| Monitoring Metric | Validation Loss |
| Restore Best Weights | Enabled |
| Dropout Rate | 0.4 |

## Model Performance

The following results are based on the saved evaluation outputs in the notebook.

| Evaluation Metric | Result |
|-------------------|--------|
| **Test Accuracy** | **89.36%** |
| Test Loss | 0.3175 |
| Macro Precision | 85% |
| Macro Recall | 88% |
| Macro F1-Score | 86% |
| Weighted Precision | 90% |
| Weighted Recall | 89% |
| Weighted F1-Score | 89% |
| Test Images | 2,180 |

## Disease-Wise Model Performance

| Category | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Bacterial Spot | 93% | 90% | 92% |
| Early Blight | 73% | 71% | 72% |
| Late Blight | 94% | 85% | 89% |
| Leaf Mold | 92% | 82% | 87% |
| Septoria Leaf Spot | 78% | 92% | 84% |
| Two-Spotted Spider Mite | 90% | 76% | 82% |
| Target Spot | 78% | 86% | 82% |
| Tomato Yellow Leaf Curl Virus | 99% | 96% | 97% |
| Tomato Mosaic Virus | 67% | 98% | 79% |
| Healthy | 91% | 100% | 95% |

## Evaluation Metrics

The model was evaluated using multiple performance metrics to understand its overall and class-specific classification capabilities.

- Accuracy
- Precision
- Recall
- F1-Score
- Macro Average
- Weighted Average
- Confusion Matrix
- Classification Report
- Prediction Confidence

## Key Findings

- The CNN achieved **89.36% test accuracy** across 2,180 test images.
- Tomato Yellow Leaf Curl Virus achieved the highest F1-score of 97%.
- Healthy leaves achieved 100% recall on the test dataset.
- Early Blight was the most challenging category, with an F1-score of 72%.
- Tomato Mosaic Virus achieved high recall but lower precision, indicating a tendency toward false-positive predictions for this category.
- Performance varied across disease categories, highlighting opportunities for further model improvement.
- The macro F1-score of 86% provides additional insight into performance across all ten categories.

## Data Visualization

The notebook includes multiple visualizations to support dataset exploration and model evaluation.

- Sample tomato leaf images
- Disease category distribution
- Healthy vs. affected leaf distribution
- Image augmentation examples
- Image brightness distribution
- Training and validation accuracy curves
- Training and validation loss curves
- Confusion matrix heatmap
- Actual vs. predicted classifications
- Disease-wise recall analysis
- Prediction confidence distribution
- Correct vs. incorrect predictions
- Three-dimensional performance visualization
- Final model performance dashboard

## Model Saving and Loading

The trained CNN model and corresponding class labels are saved through Google Drive for future use.

| File | Description |
|------|-------------|
| Tomato_Leaf_CNN.keras | Trained CNN model |
| Tomato_Leaf_Labels.json | Disease category labels |

The notebook also demonstrates how to reload the saved model and its corresponding labels.

These files are generated when the relevant notebook cells are executed.

## How to Run

1. Click the **Open in Colab** badge at the top of this README.
2. Connect to a Google Colab runtime.
3. Enable GPU acceleration if available.
4. Run the dependency installation cells.
5. Download the dataset using KaggleHub.
6. Execute the data exploration and preprocessing sections.
7. Run the CNN development and training cells.
8. Execute the model evaluation and visualization sections.
9. Connect Google Drive if you want to save the trained model.
10. Review the final performance dashboard.

A GPU runtime is recommended to reduce model training time.

## Skills Demonstrated

- Deep Learning
- Computer Vision
- Convolutional Neural Networks
- Image Classification
- Image Processing
- Exploratory Data Analysis
- Data Preprocessing
- Data Augmentation
- TensorFlow and Keras
- Multiclass Classification
- Model Training
- Overfitting Prevention
- Model Evaluation
- Error Analysis
- Data Visualization
- Model Persistence

## Limitations

- The model was evaluated using PlantVillage images, which may differ from real-world agricultural photographs.
- Changes in lighting, camera quality, backgrounds, and leaf conditions may affect prediction accuracy.
- Some disease categories share similar visual characteristics.
- Class imbalance may influence model performance.
- The model has not been independently validated using external field-image datasets.
- The current model supports only the ten categories included in the training dataset.

## Future Improvements

- Implement transfer learning using MobileNetV2, ResNet50, and EfficientNet.
- Compare multiple CNN architectures.
- Improve performance on underrepresented disease categories.
- Apply hyperparameter optimization.
- Integrate Grad-CAM for visual model explainability.
- Evaluate the model using real-world agricultural images.
- Develop an interactive web application using Streamlit or Gradio.
- Explore mobile deployment using TensorFlow Lite.
- Extend classification to additional plant species and disease categories.

## Repository Contents

| File | Description |
|------|-------------|
| Tomato_Leaf_Disease_Classification_CNN.ipynb | Complete project notebook |
| README.md | Project documentation and results |
| .gitignore | Python file exclusion rules |

## Responsible AI

This project was developed for educational and research purposes.

Automated plant disease classification may produce incorrect predictions. Further validation and consultation with agricultural experts are recommended before using such models for real-world agricultural decisions.

## Conclusion

This project demonstrates the application of deep learning and computer vision to agricultural image classification.

The custom CNN achieved 89.36% test accuracy across ten tomato leaf categories. The project covers the complete development workflow, including dataset exploration, image preprocessing, data augmentation, model training, evaluation, and model persistence.

The results highlight the potential of convolutional neural networks for plant disease identification while demonstrating the importance of class-specific evaluation and real-world validation.

## Author

**Rohan Dube**

Computer Science Undergraduate | Data Science, AI & Analytics

[GitHub Profile](https://github.com/Knocller)

---

Developed as a Deep Learning and Computer Vision project exploring image classification and AI-assisted agricultural analysis.
