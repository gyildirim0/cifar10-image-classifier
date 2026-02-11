# CIFAR-10 CNN Classifier

A simple CIFAR-10 image classifier built with PyTorch.  
Includes training, evaluation, and single-image prediction with saved checkpoints.

## ✨ Summary

- Trains a small CNN on CIFAR-10 dataset
- Saves checkpoints for every 10 epochs (epoch10, epoch20, epoch30)
- Evaluates test accuracy
- Predicts the class of a custom example image (if specified)

The entry point is `main.py`, which downloads CIFAR-10 into `./data` and uses `./models` for checkpoints.

## 📁 Project structure

- Project contains 5 scripts:
```bash
main.py 
utils.py
train.py
test.py
example_test.py
```

## 🛠️ Description
- Configurations while running ```main.py``` specifies which task to do.
- ```utils.py``` contains the network and functions later utilized in the project.
- Inside ```train.py``` there is the training function on the dataset. User can specify the epoch while calling the function. While training, it saves checkpoints for each 10 epochs until the specified.
- ```test.py``` gets the model loaded in main and evaluates the accuracy on the test data.
- ```example_test.py``` used to test custom images. It evaluates the image specified and print its respective class type.

## ✅ Requirements
- Python 3.9+
- PyTorch
- torchvision
- Pillow (PIL)

```bash
pip install torch torchvision pilow 
```

## 🚀 Run

### Train
```bash
python3 main.py --train --epoch N
```
- Specify N to set maximum epochs
### Test Accuracy
```bash
python3 main.py --epoch N
```
- Specify N to choose the model to be evaluated
### Image Test
```bash
python3 main.py --epoch n --image_path "path/to/example_image"
```
- Specify N to choose the model to validate the example image
- Five example images are provided inside ```examples/```

## 📌 Future Improvements
- Adding a validation split and get the best checkpoint with its accuracy
- Generating visuals (graphs etc.) to provide better explanations 