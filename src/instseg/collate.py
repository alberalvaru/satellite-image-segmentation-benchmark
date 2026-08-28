# src/instseg/collate.py
def instseg_collate_fn(batch):
    return tuple(zip(*batch))