from ultralytics import YOLO
import torch
import os
import time

def get_model_metrics(weights_path, data_yaml_path):
    print(f"🚀 正在评估模型: {weights_path} ...")
    
    # 1. 加载模型
    model = YOLO(weights_path)
    
    # --- A. 获取静态参数 (Params, FLOPs) ---
    # 这一步会打印模型的层数、参数量、梯度、GFLOPs
    print("\n" + "="*30)
    print("📊 模型静态参数 (Static Metrics)")
    print("="*30)
    model.info(detailed=True) 

    # --- B. 获取模型大小 (Model Size) ---
    file_size = os.path.getsize(weights_path) / (1024 * 1024) # 转为 MB
    print(f"\n💾 模型权重文件大小 (Size): {file_size:.2f} MB")

    # --- C. 测量 FPS (推理速度) ---
    print("\n" + "="*30)
    print("🏎️ 正在测试推理速度 (FPS)...")
    print("="*30)
    
    # 运行验证模式，device=0 使用显卡
    # 这里的 batch=1 模拟真实部署时的单张推理速度，最能反映 FPS
    metrics = model.val(data=data_yaml_path, split='test', batch=1, device=0, verbose=False)
    
    # 提取速度数据 (单位: ms)
    # speed 字典包含 {'preprocess': x, 'inference': y, 'postprocess': z}
    speed = metrics.speed
    inference_time_ms = speed['inference']
    preprocess_time_ms = speed['preprocess']
    postprocess_time_ms = speed['postprocess']
    total_time_ms = inference_time_ms + preprocess_time_ms + postprocess_time_ms # 端到端时间
    
    fps_pure = 1000.0 / inference_time_ms  # 纯推理 FPS (很多论文用这个)
    fps_end2end = 1000.0 / total_time_ms   # 端到端 FPS (更真实)
    
    print(f"⏱️ 纯推理时间 (Inference): {inference_time_ms:.2f} ms")
    print(f"⏱️ 端到端时间 (Total): {total_time_ms:.2f} ms")
    print(f"🚀 FPS (纯推理): {fps_pure:.2f}")
    print(f"🚀 FPS (端到端): {fps_end2end:.2f}")

if __name__ == "__main__":
    # 请修改为你训练好的 best.pt 路径
    # 例如: runs/train-det/pv_baseline_n/weights/best.pt
    # 假设你刚才跑的是 'general_crop_baseline'
    
    # 自动寻找最近一次训练的 best.pt (偷懒写法)
    import glob
    try:
        # 找 runs/train-det 下最新的文件夹
        #list_of_dirs = glob.glob('runs/train-det/*')
        list_of_dirs = glob.glob('runs/train-final-v3/*')
        latest_dir = max(list_of_dirs, key=os.path.getctime)
        best_pt = os.path.join(latest_dir, 'weights', 'best.pt')
        print(f"自动定位到最新模型: {best_pt}")
        
        # 你的 data.yaml 路径
        data_yaml = 'D:/TEST/PLANTVILLAGE/PLANTVILLAGE.V6I.YOLOV8/data.yaml'
        
        get_model_metrics(best_pt, data_yaml)
        
    except Exception as e:
        print(f"❌ 自动寻找失败，请手动修改代码里的 best_pt 路径。错误: {e}")