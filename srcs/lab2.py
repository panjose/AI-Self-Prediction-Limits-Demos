import torch
import torchvision.models as models
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights

# 辅助函数：获取ImageNet的标签
def get_imagenet_labels(path="imagenet_classes.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f.readlines()]
        return classes
    except:
        return ["Unknown"] * 1000

def silent_failure_experiment_fixed():
    print("=== 寂静的失败演示 ===")
    
    # 1. 加载预训练的 ResNet18 模型
    print("正在加载模型...")
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1) 
    model.eval() # 设置为评估模式
    
    # 2. 制造一个完全没有意义的输入（随机高斯噪声）
    random_noise = torch.randn(1, 3, 224, 224) * 20
    
    # 3. 让模型预测
    output = model(random_noise)
    probabilities = F.softmax(output, dim=1)
    
    # 4. 获取概率最大的一项
    confidence, predicted_class_idx = torch.max(probabilities, 1)
    
    # 5. 解析结果
    labels = get_imagenet_labels()
    
    if 0 <= predicted_class_idx.item() < len(labels):
        class_name = labels[predicted_class_idx.item()]
    else:
        class_name = "Unknown Class"
    
    print(f"输入内容：一张完全随机生成的噪点图")
    print(f"模型预测名称: {class_name}")
    print(f"模型置信度: {confidence.item():.4f} (即 {confidence.item()*100:.2f}%)")
    
    if confidence.item() > 0.5:
        print(">> 结论：模型对这张毫无意义的图非常有信心（寂静的失败）。")
    else:
        print(">> 结论：模型有些困惑，但仍然给出了一个分类。")

if __name__ == "__main__":
    silent_failure_experiment_fixed()

