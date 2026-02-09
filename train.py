import torch
from utils import CNN


def train(train_data, epoch, device):

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True, num_workers=2)

    net = CNN().to(device)

    optimizer = torch.optim.SGD(net.parameters(), lr=1e-2, momentum=0.9)
    loss_function = torch.nn.CrossEntropyLoss()

    for ep in range(epoch):
        print(f'Training epoch {ep}')
        running_loss = 0.0

        for i, data in enumerate(train_loader):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = net(inputs)

            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'Loss: {running_loss / len(train_loader):.4f}')
        if ep % 10 == 9: torch.save(net.state_dict(), f'./models/epoch{ep + 1}.pt')
