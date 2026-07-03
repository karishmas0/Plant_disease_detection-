# Plant Disease Classifier

A ResNet18 model fine-tuned to classify plant leaf images into 38 healthy/disease categories across 14 plant species (apple, corn, grape, tomato, potato, etc.), served through a Streamlit web app.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 98.99% |
| Test macro F1 | 0.986 |
| Test weighted F1 | 0.9898 |
| Best val accuracy | 98.86% |
| Epochs trained | 8 |
| Training time | ~17 min |

Trained on 54,305 images (37,997 train / 8,129 val / 8,179 test) with a ResNet18 backbone (ImageNet pretrained), fine-tuning `layer4` and the final classifier head (8.4M of 11.2M params trainable).

## Project structure

```
.
├── app.py                                        # Streamlit inference app
├── requirements.txt
├── class_names.json                              # 38 class labels, index-aligned with the model output
├── metrics.json                                  # Training/eval metrics
└── plant_disease_finetune/
    ├── plant_disease_resnet18_best.pt            # Trained model weights (state_dict)
    ├── plant_disease_finetune.ipynb              # Training notebook
    └── plant_disease_finetune_fulldata (1).ipynb # Full-dataset training run
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, upload a leaf image, and view the predicted disease with confidence scores.

## Notes

- Images are resized to 224x224 and normalized with standard ImageNet mean/std, matching the training preprocessing.
- Inference runs on GPU automatically if CUDA is available, otherwise falls back to CPU.
