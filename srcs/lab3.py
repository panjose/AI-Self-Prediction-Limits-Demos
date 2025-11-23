import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
from torchvision.models import ResNet18_Weights

IMAGE_PATH = "./golden_retriever.jpg"  
LABELS_PATH = "./imagenet_classes.txt"

def get_imagenet_labels_local(path):
    """从本地文件加载ImageNet标签"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到标签文件: {path}。请检查路径是否正确。")
    with open(path, 'r') as f:
        classes = [s.strip() for s in f.readlines()]
    return classes

def denormalize(tensor, mean, std):
    """逆标准化，用于将图片恢复到可显示的范围"""
    # 确保 mean 和 std 的形状与 tensor 匹配
    mean = mean.view(1, 3, 1, 1).to(tensor.device)
    std = std.view(1, 3, 1, 1).to(tensor.device)
    tensor = tensor * std + mean
    return tensor.clamp(0, 1).squeeze(0).detach().cpu().permute(1, 2, 0).numpy()

def adversarial_attack_experiment_local():
    print("=== 对抗性攻击演示 ===")

    # 0. 检查文件是否存在
    if not os.path.exists(IMAGE_PATH) or not os.path.exists(LABELS_PATH):
         print(f"错误：请确保图片文件 ({IMAGE_PATH}) 和标签文件 ({LABELS_PATH}) 存在。")
         return
         
    # 1. 准备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device)
    model.eval()
    
    # 定义预处理
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    
    # 标准化参数
    mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).to(device)
    
    # 2. 从本地加载图片
    try:
        img_pil = Image.open(IMAGE_PATH).convert('RGB')
    except Exception as e:
        print(f"无法加载或处理图片: {e}")
        return
        
    # 处理图片
    input_tensor = preprocess(img_pil).unsqueeze(0).to(device)
    # 模拟Normalize输入给模型
    normalized_input = (input_tensor - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    normalized_input.requires_grad = True # 关键：我们需要对输入求梯度
    
    # 3. 获取原始预测
    output = model(normalized_input)
    initial_pred_idx = output.max(1, keepdim=True)[1] # 获取最大概率的索引
    
    # 获取标签列表
    classes = get_imagenet_labels_local(LABELS_PATH)
    original_label = classes[initial_pred_idx.item()]
    print(f"原始图片预测: {original_label}")

    # 4. 实施攻击 (FGSM)
    # 计算损失：使用原始预测作为目标标签
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(output, initial_pred_idx[0])
    
    # 反向传播，获取梯度
    model.zero_grad()
    loss.backward()
    
    # 生成扰动：取梯度的符号，乘以一个微小的系数 epsilon
    epsilon = 0.02  # 扰动系数
    data_grad = normalized_input.grad.data
    perturbation = epsilon * data_grad.sign()
    
    # 生成对抗样本 (在标准化后的空间进行攻击)
    perturbed_normalized = normalized_input + perturbation
    
    # 5. 对抗样本预测
    output_adv = model(perturbed_normalized)
    adv_pred_idx = output_adv.max(1, keepdim=True)[1]
    adv_label = classes[adv_pred_idx.item()]
    print(f"对抗样本预测: {adv_label}")
    
    # 6. 可视化结果
    # 将Tensor转回图片用于显示 (逆标准化)
    image_original = denormalize(normalized_input, mean, std)
    image_adv = denormalize(perturbed_normalized, mean, std)
    
    # 计算扰动层
    diff = (image_adv - image_original)
    # 归一化到0-1以便显示扰动
    diff = (diff - diff.min()) / (diff.max() - diff.min()) 

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.title(f"Original: {original_label}")
    plt.imshow(image_original)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Perturbation (Enhanced)")
    plt.imshow(diff)
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title(f"Adversarial: {adv_label}")
    plt.imshow(image_adv)
    plt.axis('off')
    
    print(">> 正在显示对比图...")
    plt.show()

if __name__ == "__main__":
    adversarial_attack_experiment_local()