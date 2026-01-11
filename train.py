import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from transformer import build_transformer

class BilingualDataset(Dataset):
    def __init__(self, seq_len, dataset_size):
        self.seq_len = seq_len
        self.ds_size = dataset_size
        self.vocab_size = 100 # small vocab for demo

    def __getitem__(self, index):
        # Create random source and target sequences
        src = torch.randint(1, self.vocab_size, (self.seq_len,), dtype=torch.long)
        tgt = torch.randint(1, self.vocab_size, (self.seq_len,), dtype=torch.long)
        return {
            'src': src,
            'tgt': tgt,
            # Simple masks for demonstration
            'src_mask': (src != 0).unsqueeze(0).unsqueeze(0).int(), # (1, 1, seq_len)
            'tgt_mask': (tgt != 0).unsqueeze(0).unsqueeze(0).int() & causal_mask(src.size(0)),
            'label': tgt # Just predicting tgt for demo purpose, normally shifted
        }

    def __len__(self):
        return self.ds_size

def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0

def get_ds(seq_len, dataset_size):
    return BilingualDataset(seq_len, dataset_size)

def get_model(src_vocab_size, tgt_vocab_size, src_seq_len, tgt_seq_len, d_model):
    model = build_transformer(src_vocab_size, tgt_vocab_size, src_seq_len, tgt_seq_len, d_model)
    return model

def train_model():
    # Configuration
    d_model = 512
    batch_size = 8
    seq_len = 20
    dataset_size = 100
    num_epochs = 2 # keep it short for demo

    print("Initializing model...")
    # Using small vocab size for demo
    src_vocab_size = 100
    tgt_vocab_size = 100
    
    model = get_model(src_vocab_size, tgt_vocab_size, seq_len, seq_len, d_model)
    
    ds = get_ds(seq_len, dataset_size)
    train_dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    print("Starting training...")
    model.train()
    
    for epoch in range(num_epochs):
        for batch in train_dataloader:
            src = batch['src']
            tgt = batch['tgt']
            src_mask = batch['src_mask']
            tgt_mask = batch['tgt_mask']
            label = batch['label'] # (batch, seq_len)

            encoder_output = model.encode(src, src_mask) # (batch, seq_len, d_model)
            decoder_output = model.decode(encoder_output, src_mask, tgt, tgt_mask) # (batch, seq_len, d_model)
            proj_output = model.project(decoder_output) # (batch, seq_len, vocab_size)

            # Reshape for loss
            # (batch * seq_len, vocab_size)
            proj_output = proj_output.view(-1, tgt_vocab_size)
            # (batch * seq_len)
            label = label.view(-1)
            
            loss = loss_fn(proj_output, label)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
            
    print("Training finished successfully!")

if __name__ == '__main__':
    train_model()
