from ultralytics import YOLO
import torch

def main():
    print(" 开始训练终极版 (StarNet + ScConv + EMA)...")
    model = YOLO('yolov8_star_sc.yaml')
    
    # 尝试加载 StarNet 的权重 (因为 Backbone 没变，可以复用！)
    try:
        model.load('runs/train-star/star_spd_ema_pv/weights/best.pt')
        print(" 成功加载 Backbone 权重")
    except:
        model.load('yolov8n.pt')

    model.train(
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml',
        task='detect',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,
        name='star_sc_final',
        project='runs/train-final-v3',
        exist_ok=False,
        seed=42,
        deterministic=False
    )

if __name__ == '__main__':
    main()
