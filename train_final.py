from ultralytics import YOLO
import torch

def main():
    print("🚀 开始训练终极模型 (Faster + EMA + SPD-Conv)...")
    
    # 1. 构建新模型
    model = YOLO('yolov8_final.yaml') 

    # 2. 尝试加载上一轮的权重 (迁移学习)
    # 这能复用大部分 C2f_Faster 和 EMA 的权重，节省时间
    try:
        # 修改为你刚才跑完的 EMA 版本的 best.pt 路径
        # 例如: runs/train-final/faster_ema_yolo_pv/weights/best.pt
        weights_path = 'runs/train-final/faster_ema_yolo_pv/weights/best.pt'
        model.load(weights_path)
        print(f"✅ 成功加载上一轮权重: {weights_path}")
    except Exception as e:
        print(f"⚠️ 加载上一轮权重失败 ({e})，将加载官方 yolov8n.pt")
        try:
            model.load('yolov8n.pt')
        except:
            pass # 如果连官方的都加载不了，就从头训练，也没问题

    # 3. 打印模型信息 (确认 SPDConv 是否存在)
    model.info()

    # 4. 开始训练
    model.train(
        data='D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml',
        task='detect',
        epochs=100,
        imgsz=640,
        batch=16,
        workers=4,
        name='final_spd_yolo_pv',
        project='runs/train-final',
        exist_ok=False,
        seed=42,
        deterministic=False, # 避免 EMA 报错
        verbose=True
    )

if __name__ == '__main__':
    torch.cuda.empty_cache()
    main()