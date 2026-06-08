import torch
import string
import torch.nn as nn
from torch.nn import functional as F
import random

# hyperparameters
batch_size = 128
block_size = 64
max_iters = 10000
eval_interval = 300
learning_rate = 3e-4
device = "cuda" if torch.cuda.is_available() else 'mps' if torch.mps.is_available() else 'cpu'
eval_iters = 50
n_embd = 64
n_head = 8
n_layer = 3
dropout = 0.2
max_digits = 8

# torch.manual_seed(1337)
# device = "cpu"
print(f"Device: {device}")
# with open("input.txt", "r", encoding="utf-8") as f:
#     text = f.read()

chars = sorted(list(set("0123456789+=\n")))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[c] for c in l])

# data = torch.tensor(encode(text), dtype=torch.long)
# n = int(0.9*len(data))
# train_data = data[:n]
# val_data = data[n:]

def generate_addition():
    a = random.randint(0, 10**max_digits - 1)
    b = random.randint(0, 10**max_digits - 1)
    c = a + b
    
    c_str = str(c)

    a_str = str(a).zfill(max_digits)    
    b_str = str(b).zfill(max_digits)    
    c_str = c_str.zfill(max_digits + 1) 
    
    return f"{a_str}+{b_str}={c_str}\n"

# def get_batch(split):
#     data = train_data if split == 'train' else val_data
#     ix = torch.randint(len(data) - block_size, (batch_size,))
#     x = torch.stack([data[i:i+block_size] for i in ix])
#     y = torch.stack([data[i+1:i+block_size+1] for i in ix])
#     x,y = x.to(device), y.to(device)
#     return x,y

def get_batch():
    problems = [generate_addition() for _ in range(batch_size)]

    encs = [encode(p) for p in problems]
    seq_len = len(encs[0])
    
    x = torch.zeros(batch_size, seq_len, dtype=torch.long)
    y = torch.full((batch_size, seq_len), -1, dtype=torch.long)
    
    for i, (prob, enc) in enumerate(zip(problems, encs)):
        x[i] = torch.tensor(enc)
        eq = prob.index('=')
        for j in range(eq, len(enc) - 1):
            y[i, j] = enc[j + 1]
    
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch()
        logits, loss = model(X, Y)
        losses[k] = loss.item()
    loss = losses.mean()
    model.train()
    return loss


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        out =  torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
    def forward(self, idx, targets=None):
        B, T = idx.shape
        
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)    
            loss = F.cross_entropy(logits, targets, ignore_index=-1)
            
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

def test_model(n=5):
    model.eval()
    print("====testing=====")
    for _ in range(n):
        a = random.randint(0, 10**max_digits - 1)
        b = random.randint(0, 10**max_digits - 1)
        prompt = f"{str(a).zfill(max_digits)}+{str(b).zfill(max_digits)}="
        enc = torch.tensor([encode(prompt)], dtype=torch.long).to(device)
        out = model.generate(enc, max_new_tokens=10)
        decoded = decode(out[0].tolist())
        answer_rev = decoded.split("=")[1].replace('\n', '').strip()
        try:
            predicted = int(answer_rev[:max_digits + 1])
            correct = predicted == a+b
        except:
            correct = False
            clean = answer_rev.replace('\n','\\n')
            predicted = f"? ({clean})"
        print(f"{a}+{b}={a+b} -> model: {predicted}")
        if correct: print("Correct")
    model.train()
    print("================")  
    
def test_model_one(n=5):
    model.eval()
    print("====testing=====")
    for _ in range(n):
        a = random.randint(0, 10**(max_digits+1) - 1)
        b = random.randint(0, 10**(max_digits+1) - 1)
        prompt = f"{str(a).zfill((max_digits+1))}+{str(b).zfill((max_digits+1))}="
        enc = torch.tensor([encode(prompt)], dtype=torch.long).to(device)
        out = model.generate(enc, max_new_tokens=10)
        decoded = decode(out[0].tolist())
        answer_rev = decoded.split("=")[1].replace('\n', '').strip()
        try:
            predicted = int(answer_rev[:(max_digits+1) + 1])
            correct = predicted == a+b
        except:
            correct = False
            clean = answer_rev.replace('\n','\\n')
            predicted = f"? ({clean})"
        print(f"{a}+{b}={a+b} -> model: {predicted}")
        if correct: print("Correct")
    model.train()
    print("================") 

model = TransformerModel()
# model = torch.compile(model)
m = model.to(device)
optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: loss {losses:.4f}")
        test_model()
    
    xb, yb = get_batch()
    
    logits, loss = model(xb, yb)
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()

# print(decode(model.generate(idx = torch.zeros((1,1), dtype=torch.long, device=device), max_new_tokens=500)[0].tolist()))
test_model()
# test_model_one()