import random

def delete_noise(text:str, p=0.25): # 0.3
    tokens = text.split()
    words= [word for word in tokens if random.random() > p]
    return " ".join(words) if words else text

def span_delete_noise(text:str, span_ratio=0.15):
    tokens=text.split()
    n_spans = max(1,int(len(tokens)*span_ratio))
    for _ in range(n_spans):
        if len(tokens)==0:
            break
        start = random.randint(0,len(tokens)-1)
        span = random.randint(1,3)
        del tokens[start:start+span]
    return " ".join(tokens) if tokens else text