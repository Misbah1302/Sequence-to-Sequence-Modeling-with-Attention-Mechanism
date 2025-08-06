import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import random
import numpy as np
import matplotlib.pyplot as plt

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Synthetic Dataset
def generate_data(num_samples=10000, seq_length=10, vocab_size=20):
    data = []
    for _ in range(num_samples):
        seq = [random.randint(1, vocab_size - 1) for _ in range(seq_length)]
        data.append((seq, list(reversed(seq))))
    return data

# 2. Encoder
class Encoder(nn.Module):
    def __init__(self, input_dim, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

# 3. Attention
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, hidden, encoder_outputs):
        seq_len = encoder_outputs.size(1)
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        energy = self.attn(torch.cat((hidden, encoder_outputs), dim=2))
        return torch.softmax(energy.squeeze(2), dim=1)

# 4. Decoder
class Decoder(nn.Module):
    def __init__(self, output_dim, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embed_dim)
        self.rnn = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.attention = Attention(hidden_dim)

    def forward(self, input, hidden, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.embedding(input)
        attn_weights = self.attention(hidden.squeeze(0), encoder_outputs)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        rnn_input = torch.cat((embedded, context), dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        prediction = self.fc(torch.cat((output.squeeze(1), context.squeeze(1)), dim=1))
        return prediction, hidden

# 5. Training Setup
def train_model(epochs=5):
    input_dim = output_dim = vocab_size = 20
    embed_dim = 16
    hidden_dim = 32
    seq_length = 10

    encoder = Encoder(input_dim, embed_dim, hidden_dim).to(device)
    decoder = Decoder(output_dim, embed_dim, hidden_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    enc_optimizer = optim.Adam(encoder.parameters())
    dec_optimizer = optim.Adam(decoder.parameters())

    data = generate_data(5000, seq_length, vocab_size)
    losses, accuracies = [], []

    for epoch in range(epochs):
        total_loss, total_correct = 0, 0
        for src, tgt in data[:1000]:  # use a small subset for faster training
            src = torch.tensor(src, dtype=torch.long, device=device).unsqueeze(0)
            tgt = torch.tensor(tgt, dtype=torch.long, device=device).unsqueeze(0)

            enc_optimizer.zero_grad()
            dec_optimizer.zero_grad()

            enc_outputs, hidden = encoder(src)
            input_token = torch.tensor([0], dtype=torch.long, device=device)
            loss = 0
            correct = 0

            for t in range(seq_length):
                output, hidden = decoder(input_token, hidden, enc_outputs)
                loss += criterion(output, tgt[0, t].unsqueeze(0))
                top1 = output.argmax(1)
                correct += int(top1 == tgt[0, t])
                input_token = top1.detach()

            loss.backward()
            enc_optimizer.step()
            dec_optimizer.step()

            total_loss += loss.item()
            total_correct += correct

        avg_loss = total_loss / 1000
        accuracy = total_correct / (1000 * seq_length)
        losses.append(avg_loss)
        accuracies.append(accuracy)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Accuracy={accuracy:.4f}")

    return losses, accuracies

# Run training and plot
losses, accuracies = train_model(epochs=10)

# 6. Plotting
plt.figure()
plt.plot(losses, label="Loss")
plt.plot(accuracies, label="Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Seq2Seq with Attention: Training Loss & Accuracy")
plt.legend()
plt.grid(True)
plt.show()

