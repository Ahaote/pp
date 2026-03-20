from ultralytics import YOLO
import torch

def main():
    print("🚀 开始训练 Star-YOLOv8 (CVPR 2024 Tech)...")
    
    # 1. 构建 StarNet 模型
    model = YOLO('yolov8_star.yaml') 

    # 2. 尝试加载官方 yolov8n.pt (部分 Conv 层可以复用)
    try:
        model.load('yolov8n.pt')
        print("✅ 成功加载 yolov8n.pt 基础权重")
    except:
        print("⚠️ 从头开始训练")

    # 3. 打印模型信息 (重点看 StarNet 的参数量)
    model.info()

    # 4. 开始训练
    model.train(
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml',
        task='detect',
        epochs=100, 
        imgsz=640,
        batch=16,
        workers=4,
        name='star_spd_ema_pv',
        project='runs/train-star',
        exist_ok=False,
        seed=42,
        deterministic=False, # 关闭确定性检查以防报错
        verbose=True
    )

if __name__ == '__main__':
    torch.cuda.empty_cache()
    main()