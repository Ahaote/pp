import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import time

# ==========================================
# 1. 迷宫环境定义 (Maze Environment)
# ==========================================
class MazeEnv:
    def __init__(self):
        # 0: 路, 1: 墙 (这是一个 10x10 的示例迷宫，你可以修改它以匹配图片)
        self.map = np.array([
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 1, 0, 1, 1, 1, 0, 1, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 1, 1, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 1, 1, 0] # 终点在右下角(9,9)
        ])
        self.rows, self.cols = self.map.shape
        self.start_pos = (0, 0)
        self.end_pos = (9, 9) # 修改这里以匹配地图终点
        self.current_pos = self.start_pos
        self.actions = ['u', 'r', 'd', 'l'] # 上右下左
        
    def reset(self):
        self.current_pos = self.start_pos
        return np.array(self.current_pos)

    def step(self, action_idx):
        # action_idx: 0:u, 1:r, 2:d, 3:l
        r, c = self.current_pos
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][action_idx]
        nr, nc = r + dr, c + dc

        # 检查是否撞墙或出界
        if 0 <= nr < self.rows and 0 <= nc < self.cols and self.map[nr, nc] == 0:
            self.current_pos = (nr, nc)
            if self.current_pos == self.end_pos:
                return np.array(self.current_pos), 100, True # 到达终点，奖励100
            else:
                return np.array(self.current_pos), -0.1, False # 走一步扣0.1分（鼓励最短路径）
        else:
            return np.array(self.current_pos), -10, False # 撞墙扣10分，位置不变

# ==========================================
# 2. 基础搜索算法 (BFS) 实现
# ==========================================
def bfs_solve(env):
    print("\n[基础算法] 开始 BFS 搜索...")
    start = env.start_pos
    goal = env.end_pos
    queue = deque([(start, [])]) # (当前位置, 路径列表)
    visited = set([start])

    while queue:
        (r, c), path = queue.popleft()
        if (r, c) == goal:
            return path + [(r, c)]

        # 尝试四个方向
        directions = [(-1, 0, 'u'), (0, 1, 'r'), (1, 0, 'd'), (0, -1, 'l')]
        for dr, dc, action in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < env.rows and 0 <= nc < env.cols and \
               env.map[nr, nc] == 0 and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(r, c)]))
    return None

# ==========================================
# 3. Deep Q-Learning (DQN) 实现
# ==========================================
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

def train_dqn(env, episodes=1000):
    print("\n[DQN] 开始 Deep Q-Learning 训练...")
    # 设备检测 (使用你的 RTX 3050)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    input_dim = 2 # 坐标 (r, c)
    output_dim = 4 # 动作数
    model = QNetwork(input_dim, output_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    epsilon = 1.0
    epsilon_decay = 0.999
    epsilon_min = 0.01
    gamma = 0.9 # 折扣因子

    rewards_history = []

    for episode in range(episodes):
        state = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False
        
        while not done:
            # Epsilon-Greedy 策略
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    q_values = model(state)
                    action = torch.argmax(q_values).item()

            next_state_np, reward, done = env.step(action)
            next_state = torch.FloatTensor(next_state_np).to(device)
            total_reward += reward

            # 简单的在线学习 (实际工程常配合 Replay Buffer，这里为简化代码直接训练)
            target = reward
            if not done:
                target = reward + gamma * torch.max(model(next_state)).item()
            
            target_f = model(state)
            target_val = target_f.clone()
            target_val[action] = target
            
            loss = criterion(target_f, target_val)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state
            
            if total_reward < -200: # 如果陷入死循环，强制结束
                break

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_history.append(total_reward)
        
        if episode % 100 == 0:
            print(f"Episode {episode}, Reward: {total_reward:.2f}, Epsilon: {epsilon:.2f}")

    return model, rewards_history

# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    # 1. 初始化环境
    env = MazeEnv()
    
    # 2. 运行基础算法 BFS
    path = bfs_solve(env)
    print(f"[基础算法] BFS 找到的最短路径长度: {len(path) if path else '未找到'}")
    print(f"[基础算法] 路径节点: {path}")

    # 3. 运行 DQN
    dqn_model, history = train_dqn(env, episodes=3000) # 训练500轮
    
    # 绘制 DQN 训练曲线
    plt.plot(history)
    plt.title('DQN Training Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.show()
    
    print("实验结束。")