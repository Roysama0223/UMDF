# 深度学习实验性开发流程

## 核心策略：分支 + 标签 + 实验记录

---

## 一、推荐工作流程

### 1. 创建实验分支
```bash
# 主分支保持稳定版本
git checkout main
# 拉取最新代码
git fetch
git pull origin main

# 每个实验创建独立分支
git checkout -b exp/multi-task-learning
git checkout -b exp/new-loss-function
git checkout -b exp/transformer-encoder
```

### 2. 开发与提交
```bash
# 开发过程中
git add .
git commit -m "exp: 尝试添加多任务学习层"

# 记录实验参数和结果
git commit -m "exp: 调整学习率为0.0001，准确率提升2%"
```

### 3. 保存重要版本（标签）
```bash
# 实验效果好的版本打标签
git tag -a v1.0-baseline -m "基线模型，准确率85%"
git tag -a v1.1-multi-task -m "多任务学习，准确率87%"
git tag -a v1.2-transformer -m "Transformer编码器，准确率89%"

# 推送标签
git push origin v1.0-baseline
```

### 4. 合并成功的实验
```bash
# 实验成功后合并到主分支
git checkout main
git merge exp/multi-task-learning
git push origin main
```

### 5. 保留失败的实验分支
```bash
# 失败的实验分支不删除，推送后保留
git push -u origin exp/failed-approach

# 可以随时回溯查看
git checkout exp/failed-approach
```

---

## 二、分支命名规范

```bash
main                        # 稳定版本
├── exp/multi-task          # 多任务学习实验
├── exp/transformer         # Transformer实验
├── exp/new-loss            # 新损失函数实验
├── refactor/model-arch     # 模型架构重构
└── bugfix/loss-calc        # Bug修复
```

---

## 三、实验记录管理

### 创建实验日志文件
```bash
# 在项目根目录创建
touch experiments.md
```

### 记录格式示例
```markdown
# 实验记录

## v1.0-baseline (2026-03-26)
- **分支**: main
- **模型**: LateFusion
- **参数**: lr=0.001, batch_size=32
- **结果**: 准确率85%, F1=0.83
- **备注**: 基线模型

## v1.1-multi-task (2026-03-27)
- **分支**: exp/multi-task-learning
- **改动**: 添加多任务输出层
- **参数**: lr=0.001, batch_size=32
- **结果**: 二分类准确率92%, 七分类准确率78%
- **备注**: 效果提升明显，已合并

## v1.2-transformer (2026-03-28)
- **分支**: exp/transformer
- **改动**: 用Transformer替换LSTM编码器
- **参数**: lr=0.0001, heads=8
- **结果**: 准确率89%
- **备注**: 训练时间增加，效果提升有限
```

---

## 四、完整操作示例

```bash
# 1. 开始新实验
git checkout main
git pull origin main
git checkout -b exp/multi-task-learning

# 2. 开发实验代码
# ... 修改Train.py, models.py ...

# 3. 提交实验改动
git add Train.py models.py
git commit -m "exp: 添加多任务学习支持"

# 4. 运行实验，记录结果
python Train.py --criterion MSE --epochs 50

# 5. 实验效果好，打标签
git tag -a v1.1-multi-task -m "多任务学习版本，准确率87%"

# 6. 推送分支和标签
git push -u origin exp/multi-task-learning
git push origin v1.1-multi-task

# 7. 合并到主分支
git checkout main
git merge exp/multi-task-learning
git push origin main

# 8. 更新实验记录
# 编辑 experiments.md
```

---

## 五、回溯历史版本

```bash
# 查看所有标签
git tag -l

# 查看特定标签的详细信息
git show v1.0-baseline

# 切换到特定版本
git checkout v1.0-baseline

# 查看实验分支
git branch -a

# 切换到实验分支
git checkout exp/transformer

# 对比两个版本
git diff v1.0-baseline v1.1-multi-task
```

---

## 六、推荐目录结构

```
MultiModalSA-master/
├── main.py
├── Train.py
├── Test.py
├── models.py
├── experiments.md          # 实验记录
├── configs/                # 实验配置
│   ├── baseline.yaml
│   ├── multi-task.yaml
│   └── transformer.yaml
├── checkpoints/            # 模型检查点
│   ├── v1.0-baseline/
│   ├── v1.1-multi-task/
│   └── v1.2-transformer/
└── results/                # 实验结果
    ├── v1.0-baseline/
    ├── v1.1-multi-task/
    └── v1.2-transformer/
```

---

## 七、关键建议

| 场景 | 操作 |
|------|------|
| 开始新实验 | 创建 `exp/xxx` 分支 |
| 实验有效果 | 打标签 `vX.X-描述` |
| 实验成功 | 合并到 `main` 分支 |
| 实验失败 | 保留分支，不合并 |
| 重要版本 | 打标签并推送 |
| 需要回溯 | `git checkout 标签名` |

---

**核心原则：每个实验一个分支，重要版本打标签，详细记录实验过程和结果！**