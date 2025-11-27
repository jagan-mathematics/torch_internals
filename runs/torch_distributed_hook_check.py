import torch
import os
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

def get_dist_info():
    rank = os.environ.get("RANK", -1)
    local_rank = os.environ.get("LOCAL_RANK", -1)
    world_size = os.environ.get("WORLD_SIZE", 1)
    return rank != -1, int(rank), int(local_rank), int(world_size)

def print_0(value):
    rank = os.environ.get("RANK", 0)
    if int(rank) == 0:
        print(value)
    

def setup():
    is_ddp, rank, local_rank, world_size = get_dist_info()
    if is_ddp:
        acc = torch.accelerator.current_accelerator()
        backend = torch.distributed.get_default_backend_for_device(acc)
        device = torch.device(f"{acc}:{local_rank}")
        torch.cuda.set_device(device=device)
        torch.distributed.init_process_group(backend=backend, rank=0, world_size=1)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print_0(f"Lauched Distributed Process Group :: {device}")
    return device, is_ddp, rank, local_rank, world_size


class ToyModel(nn.Module):
    def __init__(self):
        super(ToyModel, self).__init__()
        self.linear = nn.Linear(10, 10)

    def forward(self, x):
        return self.linear(x)
    


if __name__ == "__main__":
    device, is_ddp, rank, local_rank, world_size = setup()
    print_0("completed setup")
    print(f"Device: {device}, is_ddp: {is_ddp}, rank: {rank}, local_rank: {local_rank}, world_size: {world_size}")
    model = ToyModel().to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)
        print_0("Wrapped model with DDP")
    
    input_tensor = torch.randn(20, 10).to(device)
    output = model(input_tensor)
    print_0(f"Model output shape: {output.shape}")

    print_0(model._forward_hooks)
    print_0(model._backward_pre_hooks)
    print_0(model._backward_hooks)
    print_0(model._accum_grad_hooks)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()