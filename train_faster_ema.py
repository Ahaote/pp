from ultralytics import YOLO
import torch

def main():
    print("🚀 开始训练 Faster-YOLOv8 + EMA (终极版)...")
    
    # 1. 使用新的 EMA yaml
    model = YOLO('yolov8_faster_ema.yaml') 

    # 2. 加载预训练权重
    # 优先加载你刚才跑出来的 faster_yolo_pv_fixed 的权重（best.pt）
    # 这样收敛更快！如果没有，就加载 yolov8n.pt
    try:
        # 修改为你刚才跑完的 weights 路径，例如:
        model.load('runs/train-faster/faster_yolo_pv_fixed/weights/best.pt')
        print("✅ 成功加载 PConv 预训练权重！")
    except:
        model.load('yolov8n.pt')
        print("⚠️ 未找到 PConv 权重，加载官方 yolov8n.pt")

    # 3. 打印模型信息 (确认 EMA 是否存在)
    model.info()

    # 4. 开始训练
    model.train(
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml',
        task='detect',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,
        name='faster_ema_yolo_pv',
        project='runs/train-final', # 最终版本文件夹
        exist_ok=False,
        seed=42,
        verbose=True
    )

if __name__ == '__main__':
    torch.cuda.empty_cache()
    main()