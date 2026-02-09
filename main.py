import torchvision.datasets
import torchvision.transforms as transforms
import torch
from utils import load_model, load_image
from train import train
from test import test
from example_test import test_image
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--train", action="store_true")
parser.add_argument("--epoch", type=int, required=True)
parser.add_argument("--image_path", type=str, required=False)

args = parser.parse_args()

is_training = args.train
epoch = args.epoch
image_path = args.image_path if args.image_path else ""

if __name__ == "__main__":

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Transform for example tests
    transform_resize = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    train_data = torchvision.datasets.CIFAR10(root='./data', train=True, transform=transform, download=True)
    test_data = torchvision.datasets.CIFAR10(root='./data', train=False, transform=transform, download=True)

    if is_training:
        train(train_data, epoch, device)

    if not is_training:

        try:
            model = load_model(epoch, device)
            test(test_data, model, device)
            if image_path:
                print(f"Epoch {epoch}")
                test_image(load_image(image_path, transform_resize), model, device)
        except FileNotFoundError:
            print("Model is not found for the specified epoch. Please try again")
