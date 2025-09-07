from __future__ import annotations
from typing import List, Dict

def seed_knowledge_base() -> List[Dict]:
    return [
        {"id":"kb:nn_types","title":"Neural Network Types","source":"mock:wikipedia",
         "content":"Main neural network types include feedforward neural networks (FNN), convolutional neural networks (CNN), recurrent neural networks (RNN), long short-term memory (LSTM), gated recurrent units (GRU), and transformers. Applications vary: CNNs for images, RNN/LSTM/GRU for sequences, transformers for attention-based sequence modeling."},
        {"id":"kb:transformers_overview","title":"Transformers Architecture Overview","source":"mock:papersurvey",
         "content":"Transformers use self-attention layers to model long-range dependencies efficiently. Key components include multi-head attention, positional encoding, and feed-forward layers. They allow parallel token processing, improving training throughput compared to RNNs."},
        {"id":"kb:transformers_tradeoffs","title":"Transformers Trade-offs","source":"mock:blog",
         "content":"Transformers scale well with data and hardware, but quadratic attention costs can be high for long sequences. Efficiency strategies include sparse attention, linear attention, and chunking. Trade-offs: accuracy vs compute/memory; latency vs model size; pretraining costs vs downstream gains."},
        {"id":"kb:rl_recent_papers","title":"Recent Reinforcement Learning Papers (Mock)","source":"mock:arxiv",
         "content":"Recent RL themes include offline RL with conservative Q-learning, model-based RL with world models, and hierarchical RL. Common challenges: sample efficiency, exploration vs exploitation, stability of training, and sim-to-real transfer."},
        {"id":"kb:ml_optimization","title":"ML Optimization Techniques","source":"mock:textbook",
         "content":"Popular ML optimizers include stochastic gradient descent (SGD), momentum, RMSProp, Adam, and AdamW. Adam/AdamW often converge faster, while SGD with momentum can generalize well. Learning rate schedules (step, cosine) and warmup improve stability."},
        {"id":"kb:approach_comparison","title":"Comparison of ML Approaches","source":"mock:notes",
         "content":"When comparing two ML approaches, consider data requirements, compute cost, latency, accuracy, and robustness. For small datasets, tree-based or linear models may be preferable; with large labeled data, deep learning excels."},
    ]
