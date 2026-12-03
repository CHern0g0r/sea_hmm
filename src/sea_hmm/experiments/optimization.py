from math import ceil

import torch


def build_optimizer(model, *, optimizer, learning_rate, weight_decay, scheduler, epochs, steps):
    classes = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop}
    optimizer = classes[optimizer](model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if scheduler == "plateau":
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    elif scheduler == "cosine_warmup":
        total = epochs * steps
        warmup = max(1, ceil(0.05 * total))
        warming = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup, total_iters=warmup)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total - warmup))
        schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [warming, decay], milestones=[warmup])
    elif scheduler == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        schedule = None
    return optimizer, schedule
