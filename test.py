import torch


def test(test_data, model, device):
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=32, num_workers=2)

    correct = 0
    total = 0

    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = (correct / total) * 100

    print(f'Accuracy: {accuracy}')
