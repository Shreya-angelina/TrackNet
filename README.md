# TrackNet | AI-Generated Image Detection

TrackNet is a deep learning project that classifies images as **AI-generated or real photographs** using transfer learning with ResNet18.

### Tech Stack
Python · PyTorch · Torchvision · ResNet18

### Approach
- Combined CIFAKE and Yonsei datasets for training.
- Applied image preprocessing and data augmentation.
- Fine-tuned pretrained ResNet18 layers.
- Evaluated performance on test and external datasets.

### Results

| Evaluation | Accuracy |
|---|---:|
| Training | 86.61% |
| CIFAKE Test | 89.00% |
| External Dataset | 47.37% |

### Key Finding
The model achieved 89% test accuracy but struggled with unfamiliar image sources, highlighting the challenge of generalizing AI-image detection across datasets.

### Running the Model

1. Install dependencies:
   `pip install -r requirements.txt`

2. Run prediction:
   `python src/predict.py <image_path>`

Example:
   `python src/predict.py test_image.jpg`
### Limitations
- Limited diversity of image-generation methods.
- Small external evaluation dataset.
- Performance varies across image sources.

### Future Improvements
- Expand dataset diversity.
- Improve cross-dataset generalization.
- Evaluate on larger external datasets.