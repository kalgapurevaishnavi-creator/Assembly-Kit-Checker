
# Assembly Kit Checker
## Surface and Logic Defect Detection

### 1. Project Objective
To identify surface and logical defects in manufacturing products using Deep Learning and Anomaly Detection.

### 2. Dataset
MVTec LOCO AD Dataset

Categories:
- Breakfast Box
- Juice Bottle
- Pushpins
- Screw Bag
- Splicing Connectors

### 3. Technologies
- Python
- TensorFlow / Keras
- PyTorch
- Anomalib
- PatchCore
- OpenCV
- NumPy
- Pandas

### 4. Methodology
1. Dataset preparation and preprocessing.
2. Image resizing and normalization.
3. Convolutional Autoencoder training.
4. Reconstruction error based anomaly detection.
5. Model comparison across five categories.
6. PatchCore experimentation.

### 5. Preliminary Model Results

| Category | Model | Test Accuracy |
|---|---|---:|
| Breakfast Box | Autoencoder | 41.09% |
| Juice Bottle | Autoencoder | 35.00% |
| Pushpins | Autoencoder | 70.32% |
| Screw Bag | Autoencoder | 36.95% |
| Splicing Connectors | Autoencoder | 38.46% |

Note: These are preliminary results, not final independently validated performance metrics.

### 6. Limitations
- Autoencoder defect detection requires further improvement.
- Pixel-level defect localization needs improvement.
- PatchCore testing was not completed.

### 7. Conclusion
The project explores deep learning-based anomaly detection
for manufacturing quality inspection. Five product categories
were evaluated using Autoencoders. Pushpins showed the
highest preliminary accuracy among the five categories.

Further optimization and independent validation are required
before real-world deployment.
