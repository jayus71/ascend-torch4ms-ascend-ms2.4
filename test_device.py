import torch
import torch4ms

def main():
    env = torch4ms.default_env()

    vanilla_tensor = torch.tensor([1, 2, 3])
    print(f"vanilla_tensor: {vanilla_tensor}")

    with env:
        torch4ms_tensor1 = torch.tensor([1, 2, 3])
        torch4ms_tensor2 = torch.tensor([1, 2, 3], device='mindspore')

    print(f"torch4ms_tensor: {torch4ms_tensor1}")
    print(f"torch4ms_tensor: {torch4ms_tensor2}")

if __name__ == "__main__":
    main()