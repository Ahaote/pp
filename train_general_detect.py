from ultralytics import YOLO
import torch

def train_general():
    print("🚀 开始训练多种作物病害检测...")
    
    # 1. 加载模型
    model = YOLO('yolov8n.pt') 

    # 2. 训练
    model.train(
        # 指向你刚才修改好的 yaml 文件
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml',
        
        task='detect',      # 必须是 detect
        epochs=100,         # 1.1万张图，100轮足够跑出 95%
        imgsz=640,          # 数据集已经是640了，这里保持一致
        batch=16,           # 3050显卡建议16，稳一点
        workers=4,          
        
        name='general_crop_baseline',
        project='runs/train-det',
        
        exist_ok=False,
        seed=42,
        verbose=True
    )

if __name__ == "__main__":
    torch.cuda.empty_cache()
    train_general()