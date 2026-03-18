import torch

class NeuralNet1(torch.nn.Module):
    def __init__(self, num_inputs, output):
        super().__init__()

        self.layers = torch.nn.Sequential(
                torch.nn.Linear(num_inputs, 30),
                torch.nn.ReLU(),

                torch.nn.Linear(30, 20),
                torch.nn.ReLU(),

                torch.nn.Linear(20, output),
                )

    def forward(self, x):
        logits = self.layers(x)
        return logits

model = NeuralNet1(50, 2)
print(model)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(num_params)

print(model.layers[0].weight)


torch.manual_seed(123)
X = torch.rand((1,50))

out = model(X)
print(out)
