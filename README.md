# Solar Panel Defect Classification

An image classification project built using PyTorch and EfficientNet-B0 to identify different conditions and defects in solar panels.

## Project Overview

This project uses deep learning and transfer learning to classify solar panel images into six categories.

The model is trained using a pretrained EfficientNet-B0 architecture and deployed as an interactive web application using Streamlit.

## Classes

The model identifies six categories:

1. Bird-drop
2. Clean
3. Dusty
4. Electrical-damage
5. Physical-Damage
6. Snow-Covered

## Model Performance

| Metric | Result |
|---|---:|
| Architecture | EfficientNet-B0 |
| Training Accuracy | 94.92% |
| Test Accuracy | 86.44% |
| Test Loss | 0.5709 |

## Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B0
- Streamlit
- Scikit-learn
- Matplotlib

## Project Structure

```text
solar-panel-classifier/
│
├── app.py
├── efficientnet_b0.pth
├── requirements.txt
├── solar_panel_classification.ipynb
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/22f3000241/solar-panel-classifier.git
```

### 2. Navigate to the project directory

```bash
cd solar-panel-classifier
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Usage

1. Launch the Streamlit application.
2. Upload a solar panel image.
3. Click the Predict button.
4. View the predicted class and confidence score.

## Model Development

The model development and training process is documented in:

`solar_panel_classification.ipynb`

The notebook includes dataset loading, preprocessing, transfer learning, model training, evaluation, and confusion matrix analysis.

## Future Improvements

- Improve classification performance on visually similar defect classes.
- Fine-tune the pretrained EfficientNet-B0 model.
- Expand the dataset with more diverse solar panel images.
- Explore model deployment and real-time image classification.

## Author

**Ashish Augustine**

