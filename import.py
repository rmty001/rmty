import torch

print("PyTorch版本:", torch.__version__)
print("CUDA是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU数量:", torch.cuda.device_count())
    print("当前GPU:", torch.cuda.current_device())
    print("GPU名称:", torch.cuda.get_device_name(0))

    # 创建一个tensor并放到GPU
    x = torch.rand(3, 3).cuda()
    print("Tensor设备:", x.device)

    # 简单计算测试
    y = x * 2
    print("计算结果:", y)

else:
    print("❌ CUDA不可用，请检查环境")