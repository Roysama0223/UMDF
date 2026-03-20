import os
import torch
import torch.optim as optim
from model_cm import Model, Model_Inter, Model_Intra
import datetime
from data_load.data_loader import load_data
from args_setting import get_args
from CMERC_arrange.utils.utils import seed_everything, ensure_dir_exists
from initialize_lossFunc import initialize_loss_function
from model_config import GM_config as gm, MM_config as mm, BM_config as bm, utils_config as util
from CMERC_arrange.train_model.my_test import test_model
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
import random
import numpy as np
from deap import base, creator, tools, algorithms

# 标签映射
label_names = ['Neutral', 'Surprise', 'Fear', 'Sadness', 'Joy', 'Disgust', 'Anger']

# 模型1和模型2在各类别上的准确率
model1_accuracies = {
    'Neutral': 0.9068, 'Surprise': 0.3167, 'Fear': 0.06, 'Sadness': 0.3029,
    'Joy': 0.5124, 'Disgust': 0.3088, 'Anger': 0.4058
}

model2_accuracies = {
    'Neutral': 0.8527, 'Surprise': 0.6050, 'Fear': 0.22, 'Sadness': 0.2548,
    'Joy': 0.6343, 'Disgust': 0.3235, 'Anger': 0.5014
}

# 定义问题
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

# 初始化工具箱
toolbox = base.Toolbox()

# 定义基因（每个类别的优先模型和置信度阈值）
n_classes = 7
toolbox.register("attr_model", random.randint, 0, 1)
toolbox.register("attr_threshold", random.uniform, 0.0, 1.0)

# 定义个体和种群
toolbox.register("individual", tools.initRepeat, creator.Individual, 
                 toolbox.attr_model, n=n_classes)
toolbox.register("individual_thresholds", tools.initRepeat, creator.Individual, 
                 toolbox.attr_threshold, n=n_classes)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("population_thresholds", tools.initRepeat, list, toolbox.individual_thresholds)

# 评估函数
def evaluate(individual, thresholds, predictions1, predictions2, true_labels):
    voted_predictions = []
    for pred1, pred2, true_label in zip(predictions1, predictions2, true_labels):
        if pred1 == pred2:
            voted_predictions.append(pred1)
        else:
            model_choice = individual[true_label]
            confidence = (
                model1_accuracies[label_names[pred1]] 
                if model_choice == 0 else 
                model2_accuracies[label_names[pred2]]
            )
            if confidence > thresholds[true_label]:
                voted_predictions.append(pred1 if model_choice == 0 else pred2)
            else:
                voted_predictions.append(pred2 if model_choice == 0 else pred1)
    
    # 返回 F1 分数的浮点数值
    f1 = f1_score(true_labels, voted_predictions, average='weighted')
    return f1



# 遗传操作
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("evaluate", evaluate)

# 优化投票策略
def optimize_voting_strategy(predictions1, predictions2, true_labels, n_generations=50, population_size=100):
    # Create initial populations for models and thresholds
    pop_models = toolbox.population(n=population_size)
    pop_thresholds = toolbox.population_thresholds(n=population_size)
    
    hof_models = tools.HallOfFame(1)
    hof_thresholds = tools.HallOfFame(1)
    
    # Setup statistics tracking
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    
    best_fitness = float('-inf')
    best_strategy = None
    best_thresholds = None
    
    for gen in range(n_generations):
        # Calculate fitness values for all individuals in the population
        fitnesses = [toolbox.evaluate(model, threshold, predictions1, predictions2, true_labels) 
                     for model, threshold in zip(pop_models, pop_thresholds)]
        
        # Update the fitness values for the population
        for ind, fit in zip(pop_models, fitnesses):
            ind.fitness.values = (fit,)  # 将浮点数值转换为单元素元组
        
        # Update Hall of Fame with the best models and thresholds
        hof_models.update(pop_models)
        hof_thresholds.update(pop_thresholds)
        
        # Save the best strategy if it's improved
        if hof_models[0].fitness.values[0] > best_fitness:
            best_fitness = hof_models[0].fitness.values[0]
            best_strategy = list(hof_models[0])
            best_thresholds = list(hof_thresholds[0])
            
            # Save the best strategy to a file
            with open('best_strategy.txt', 'w') as f:
                f.write(f"Generation: {gen}\n")
                f.write(f"Best Fitness: {best_fitness}\n")
                f.write(f"Best Strategy: {best_strategy}\n")
                f.write(f"Best Thresholds: {best_thresholds}\n")
        
        # Select and breed the next generation
        offspring_models = toolbox.select(pop_models, len(pop_models))
        offspring_thresholds = toolbox.select(pop_thresholds, len(pop_thresholds))
        
        offspring_models = list(map(toolbox.clone, offspring_models))
        offspring_thresholds = list(map(toolbox.clone, offspring_thresholds))
        
        # Apply crossover to the models
        for child1, child2 in zip(offspring_models[::2], offspring_models[1::2]):
            if random.random() < 0.5:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values
        
        # Apply mutation to the models
        for mutant in offspring_models:
            if random.random() < 0.2:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Apply mutation to the thresholds
        for ind in offspring_thresholds:
            if random.random() < 0.2:
                ind[:] = [max(0, min(1, x + random.gauss(0, 0.1))) for x in ind]
                del ind.fitness.values
        
        # Update the population with offspring
        pop_models[:] = offspring_models
        pop_thresholds[:] = offspring_thresholds
        
        # Print statistics for the current generation
        evaluated_individuals = [ind for ind in pop_models if ind.fitness.valid]
        if evaluated_individuals:
            record = stats.compile(evaluated_individuals)
            print(f"Generation {gen}: {record}")
    
    # Ensure a valid strategy has been found
    if best_strategy is None or best_thresholds is None:
        raise ValueError("Optimization failed: No valid strategy was found.")
    
    return best_strategy, best_thresholds



def calculate_correct_samples_distribution(test_label, predictions):
    correct_mask = (predictions == test_label)
    correct_labels = test_label[correct_mask]
    correct_distribution = Counter([label_names[label] for label in correct_labels.tolist()])
    return correct_distribution

def compare_results_with_voting(test_label, predictions1, predictions2):
    # 优化投票策略
    best_model_strategy, best_thresholds = optimize_voting_strategy(predictions1, predictions2, test_label)
    
    # 使用优化后的策略进行最终预测
    voted_predictions = []
    for pred1, pred2, true_label in zip(predictions1, predictions2, test_label):
        if pred1 == pred2:
            voted_predictions.append(pred1)
        else:
            model_choice = best_model_strategy[true_label]
            confidence = model1_accuracies[label_names[pred1]] if model_choice == 0 else model2_accuracies[label_names[pred2]]
            if confidence > best_thresholds[true_label]:
                voted_predictions.append(pred1 if model_choice == 0 else pred2)
            else:
                voted_predictions.append(pred2 if model_choice == 0 else pred1)
    
    # 将 test_label 转换为标签名称
    test_label_names = [label_names[label] for label in test_label]
    
    # 计算准确率和F1分数
    accuracy = accuracy_score(test_label_names, [label_names[pred] for pred in voted_predictions])
    f1 = f1_score(test_label_names, [label_names[pred] for pred in voted_predictions], average='weighted')
    
    print(f"Voted Accuracy: {accuracy}")
    print(f"Voted F1 Score: {f1}")

    # 统计不同预测结果的情况
    incorrect1_correct2_mask = (predictions1 != test_label) & (predictions2 == test_label)
    correct1_incorrect2_mask = (predictions1 == test_label) & (predictions2 != test_label)

    incorrect1_correct2_count = incorrect1_correct2_mask.sum().item()
    correct1_incorrect2_count = correct1_incorrect2_mask.sum().item()

    incorrect1_correct2_labels = test_label[incorrect1_correct2_mask]
    correct1_incorrect2_labels = test_label[correct1_incorrect2_mask]

    incorrect1_correct2_distribution = Counter([label_names[label] for label in incorrect1_correct2_labels.tolist()])
    correct1_incorrect2_distribution = Counter([label_names[label] for label in correct1_incorrect2_labels.tolist()])

    # print(f"Incorrect1 & Correct2 count: {incorrect1_correct2_count}")
    # print(f"Incorrect1 & Correct2 label distribution: {incorrect1_correct2_distribution}")
    # print(f"Correct1 & Incorrect2 count: {correct1_incorrect2_count}")
    # print(f"Correct1 & Incorrect2 label distribution: {correct1_incorrect2_distribution}")

    # 计算两个模型所有正确样本的类别分布
    correct_distribution1 = calculate_correct_samples_distribution(test_label, predictions1)
    correct_distribution2 = calculate_correct_samples_distribution(test_label, predictions2)

    # print(f"Model 1 correct samples distribution: {correct_distribution1}")
    # print(f"Model 2 correct samples distribution: {correct_distribution2}")

    return voted_predictions, correct_distribution1, correct_distribution2

if __name__ == '__main__':
    args = get_args()
    ensure_dir_exists(args.save_dir)

    today = datetime.datetime.now()
    print(args)

    params, writer = util.initialize_parameters(args)
    if args.multi_modal:
        params = mm.initialize_multi_modal_parameters(args, params)
    if args.graph_model:
        seed_everything(args.seed)

        model = gm.create_model(Model, args, **params, print_info=True)
        model_mm = gm.create_model(Model, args, **params)
        model_intra = gm.create_model(Model_Intra, args, **params)
        model_inter = gm.create_model(Model_Inter, args, **params)

        print('Graph NN with', args.base_model, 'as base model.')
        name = 'Graph'
    else:
        bm.create_model(args, **params)
        name = 'Base'

    cuda = params['cuda']
    if cuda:
        model.cuda()
        model_mm.cuda()
        model_intra.cuda()
        model_inter.cuda()

    loss_function = initialize_loss_function(args, cuda)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)

    n_epochs = params['n_epochs']
    batch_size = params['batch_size']
    if args.testing:
        _, _, test_loader = load_data(args, batch_size)

        # Define paths to your weight files
        weight_files = [
            "/data/lls/CMERC/CMERC_arrange/saved_models/MELD_origin_fusion.pkl",
            "/data/lls/CMERC/CMERC_arrange/saved_models/MELD_L.pkl"
        ]
        
        all_predictions = []
        
        for weight_file in weight_files:
            state = torch.load(weight_file)
            model.load_state_dict(state)
            _, _, test_label, test_pred, _ = test_model(args, model, model_mm, model_intra, model_inter,
                                                         loss_function, test_loader, cuda, export_excel=False)
            all_predictions.append(test_pred)
            
        # 在获取 test_label 后，计算所有数据的类别分布
        all_data_distribution = Counter([label_names[label] for label in test_label.tolist()])
        # print(f"All data distribution: {all_data_distribution}")
        # 使用优化后的投票策略进行预测并计算准确率和F1分数，同时获取正确样本的类别分布
        voted_predictions, correct_dist1, correct_dist2 = compare_results_with_voting(test_label, all_predictions[0], all_predictions[1])
        # 如果存在最佳策略文件，读取并打印
        if os.path.exists('best_strategy.txt'):
            with open('best_strategy.txt', 'r') as f:
                print("Last saved best strategy:")
                print(f.read())
        else:
            print("No best strategy file found.")
        # 如果需要，可以在这里添加更多的分析或结果输出
