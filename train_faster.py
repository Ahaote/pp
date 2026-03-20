from ultralytics import YOLO
import torch

def main():
    print("🚀 开始训练 Faster-YOLOv8 (PConv)...")
    
    # 1. 使用 yaml 构建新模型结构
    model = YOLO('yolov8_faster.yaml') 

    # 2. 加载预训练权重 (迁移学习)
    # 这会加载 yolov8n.pt 中匹配的层，不匹配的层(C2f_Faster)会随机初始化
    try:
        model.load('yolov8n.pt')
    except Exception as e:
        print(f"部分权重未加载 (正常现象): {e}")

    # 3. 打印模型信息 (确认参数量 2.2M)
    model.info()

    # 4. 开始训练
    model.train(
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml', # 确保路径对
        task='detect',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,          # 稳妥起见改4，防止CPU负载过高
        name='faster_yolo_pv_fixed', # 改个名字防止冲突
        project='runs/train-faster',
        exist_ok=False,
        seed=42,
        verbose=True
    )

if __name__ == '__main__':  # <--- Windows 必须加这行！
    # 清理显存
    torch.cuda.empty_cache()
    main()